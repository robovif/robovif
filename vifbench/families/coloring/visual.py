"""Compiled-camera checks and small evidence helpers; no grading by pixels."""
import itertools
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from .catalog import artwork,regions,PAGE_SIZE,PAGE_Z


def project(model,data,points,width=224,height=224):
    camera=model.camera('render_camera').id
    axes=data.cam_xmat[camera].reshape(3,3)
    delta=np.asarray(points)-data.cam_xpos[camera]
    depth=-delta@axes[:,2]
    f=512/(2*np.tan(np.deg2rad(model.cam_fovy[camera])/2))
    return np.c_[320+f*(delta@axes[:,0])/depth,256-f*(delta@axes[:,1])/depth]*[width/640,height/512]


def room_clearance(model,data):
    import mujoco
    bounds={}
    identities={}
    for label,prefixes in [('painting',('vif_style_frame','vif_backdrop_frame')),('window',('vif_style_window','vif_backdrop_window'))]:
        points=[]
        ids=[]
        for i in range(model.ngeom):
            name=model.geom(i).name or ''
            if not name.startswith(prefixes) or model.geom_rgba[i,3]==0:continue
            ids.append(i)
            size=model.geom_size[i].copy()
            if int(model.geom_type[i])==5:size=np.array([size[0],size[0],size[1]])
            corners=np.array(list(itertools.product((-1,1),repeat=3)))*size
            points.extend(data.geom_xpos[i]+corners@data.geom_xmat[i].reshape(3,3).T)
        if not points:raise ValueError(f'no {label} geometry found for room audit')
        points=np.array(points)
        identities[label]=ids
        bounds[label]={'world_min':points.min(0).tolist(),'world_max':points.max(0).tolist()}
    # Isolate each object: the arm or the window itself must not hide an
    # overlapping part and make admission depend on the current robot pose.
    option=mujoco.MjvOption();option.geomgroup[:]=0;option.geomgroup[1]=1;option.sitegroup[:]=0
    original_groups=model.geom_group.copy()
    try:
        with mujoco.Renderer(model,height=512,width=640) as renderer:
            renderer.enable_segmentation_rendering()
            for label,ids in identities.items():
                model.geom_group[:]=0;model.geom_group[ids]=1
                renderer.update_scene(data,camera='render_camera',scene_option=option)
                segmented=renderer.render()
                mask=np.isin(segmented[:,:,0],ids)&(segmented[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                yy,xx=np.where(mask)
                bounds[label]['visible_pixels_640']=int(mask.sum())
                bounds[label]['screen_min']=None if not len(xx) else (np.array([xx.min(),yy.min()])*[224/640,224/512]).tolist()
                bounds[label]['screen_max']=None if not len(xx) else (np.array([xx.max()+1,yy.max()+1])*[224/640,224/512]).tolist()
    finally:model.geom_group[:]=original_groups
    a,b=bounds['painting'],bounds['window']
    gaps=np.maximum(np.array(a['world_min'])-b['world_max'],np.array(b['world_min'])-a['world_max'])
    overlap=(np.zeros(2) if a['screen_min'] is None or b['screen_min'] is None else
             np.maximum(0,np.minimum(a['screen_max'],b['screen_max'])-np.maximum(a['screen_min'],b['screen_min'])))
    bounds.update(world_separation_m=float(gaps.max()),projected_overlap_pixels=float(np.prod(overlap)))
    bounds['passes']=bool(gaps.max()>0 and np.prod(overlap)==0)
    return bounds


def canonical_room_layout(model,data):
    """Place visual-only south-wall art clear of the glazed window.

    Only rendering scratch data changes. Collider poses, model parameters,
    controller state and the native integration state remain untouched.
    """
    try:frame=model.geom('vif_style_frame').id
    except KeyError:return
    centre=float(data.geom_xpos[frame,0])
    if centre<=.5:return
    ids=[g for g in range(model.ngeom) if (model.geom(g).name or '').startswith('vif_style_frame')]
    if any(model.geom_contype[g] or model.geom_conaffinity[g] for g in ids):
        raise ValueError('room presentation may move only noncolliding decoration')
    data.geom_xpos[ids,0]+=1.05-centre


def page_masks(model,data,scene,width=224,height=224):
    """Nearest label sampling at pixel centres through the paper homography."""
    import cv2
    labels,_=artwork(scene.table['picture']);n=labels.shape[0]
    xy=np.asarray(scene.table['page_xy'])
    uv=np.array([[0,0],[n,0],[n,n],[0,n]],np.float32)
    world=np.c_[xy+(uv/n-.5)*[-PAGE_SIZE,PAGE_SIZE],np.full(4,PAGE_Z)]
    screen=project(model,data,world,width,height).astype(np.float32)
    transform=cv2.getPerspectiveTransform(uv,screen)
    maps={}
    for i,region in enumerate(regions(scene.table['picture']),1):
        # INTER_AREA cannot express perspective pixel support. Rasterize at
        # 4x, area filter, retain fully supported pixels, then erode once.
        scale=np.diag([4.,4.,1.])
        mask=cv2.warpPerspective((labels==i).astype(np.uint8)*255,scale@transform,(width*4,height*4),flags=cv2.INTER_NEAREST)
        support=np.asarray(Image.fromarray(mask).resize((width,height),Image.Resampling.BOX))==255
        maps[region]=binary_erosion(support,iterations=1)
    return maps


def policy_support(segmentation,ids):
    import mujoco
    mask=np.isin(segmentation[:,:,0],tuple(ids)) & (segmentation[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
    supported=np.asarray(Image.fromarray(mask.astype(np.uint8)*255).resize((224,224),Image.Resampling.BOX))==255
    return binary_erosion(supported,iterations=1)


class ClipReadability:
    """Witnesses for actual outbound picks and the unoccluded final page."""
    def __init__(self,env,task):
        from .geometry import slots
        self.task=task
        self.start_positions=slots(env.scene)
        self.targets={r:env.scene.table['slot_shades'].index(s) for r,s in task.mission['assignments'].items()}
        self.best={}
        self.witness_frames={}
        self.runs={r:0 for r in self.targets}
        self.longest={r:0 for r in self.targets}

    def observe(self,env,index,frame):
        pending=[]
        for region,slot in self.targets.items():
            filled=any(e['region']==region and e['shade']==self.task.mission['assignments'][region] for e in env.coloring.events)
            lifted=np.linalg.norm(env.data.xpos[env._obj_body_ids[str(slot)]]-self.start_positions[slot])>.06
            if not filled and lifted and slot in env._held_markers:pending.append((region,slot))
            else:self.runs[region]=0
        if not pending:return
        segmentation=env.segmentation()
        for region,slot in pending:
            ids=[env.model.geom(f'{stem}_{slot}').id for stem in ('barrel','cap','nib','grip_flat')]
            pixels=int(policy_support(segmentation,ids).sum())
            self.runs[region]=self.runs[region]+1 if pixels>=12 else 0
            self.longest[region]=max(self.longest[region],self.runs[region])
            if pixels>self.best.get(region,{}).get('pixels',-1):
                self.best[region]={'frame':int(index),'time':float(env.data.time),'pixels':pixels,'slot':slot}
                self.witness_frames[region]=frame.copy()

    def finish(self,env):
        segmentation=env.segmentation()
        visible_page=policy_support(segmentation,[env.model.geom('paper').id])
        masks=page_masks(env.model,env.data,env.scene)
        final={region:{'support_pixels':int(mask.sum()),'visible_fraction':float((mask&visible_page).sum()/max(1,mask.sum()))}
               for region,mask in masks.items() if region in self.targets}
        picks={r:{**self.best.get(r,{'pixels':0}),'consecutive_frames':self.longest[r]} for r in self.targets}
        passed=all(v['pixels']>=12 and v['consecutive_frames']>=3 for v in picks.values()) and all(
            v['support_pixels']>=120 and v['visible_fraction']>=.90 for v in final.values())
        return {'passes':bool(passed),'pick_witnesses':picks,'final_regions':final,'room':env.room_audit}


def fill_pixel_audit(env,task,*,physics=None,fills=None,time=None,data=None):
    """Compare actual rendering with blank paper at the same physical state."""
    from skimage.color import rgb2lab,deltaE_ciede2000
    import itertools
    picture=env.coloring.picture
    physics=env.integration_state() if physics is None else physics
    time=float(env.data.time) if time is None else time
    fills=env.coloring.visual_snapshot() if fills is None else fills
    data=env.data if data is None else data
    blank=env._render_coloring(env.model,physics,picture,{},time,env._texture_flipped)
    filled=env._render_coloring(env.model,physics,picture,fills,time,env._texture_flipped)
    low=lambda im:np.asarray(Image.fromarray(im).resize((224,224),Image.Resampling.BOX))
    before,after=low(blank),low(filled)
    difference=np.max(np.abs(after.astype(float)-before.astype(float)),axis=2)
    masks=page_masks(env.model,data,env.scene)
    selected={};blank_regions={}
    for region,mask in masks.items():
        changed=float((difference[mask]>=5).mean()) if mask.any() else 0.
        if region in task.mission['assignments']:
            selected[region]={'pixels':int(mask.sum()),'changed_fraction':changed,'rgb_median':np.median(after[mask],axis=0).tolist()}
        else:blank_regions[region]={'pixels':int(mask.sum()),'changed_fraction':changed}
    names=sorted(selected)
    labs=rgb2lab(np.array([selected[r]['rgb_median'] for r in names])/255.)
    pairs=[{'regions':[names[i],names[j]],'delta_e_00':float(deltaE_ciede2000(labs[i],labs[j]))}
           for i,j in itertools.combinations(range(len(names)),2)]
    passed=all(r['changed_fraction']>=.99 for r in selected.values()) and all(r['changed_fraction']==0. for r in blank_regions.values())
    passed=passed and min((r['delta_e_00'] for r in pairs),default=0.)>=9.
    return {'passes':bool(passed),'selected':selected,'blank_regions':blank_regions,'shade_pairs':pairs,
            'minimum_shade_delta_e_00':min((r['delta_e_00'] for r in pairs),default=None)}
