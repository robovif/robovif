"""Cup-result witnesses and room-backdrop checks, from saved states."""
from __future__ import annotations
import copy,itertools,math
import numpy as np
import mujoco
from .env import PourMannerEnv
from .evaluator import evaluate
from vifbench.envs.robot import ROBOT_CAMERA


def _corners(low,high):
    return np.array(list(itertools.product(*zip(low,high))))


def _local_points(model,index):
    kind=int(model.geom_type[index]);size=model.geom_size[index]
    if kind==int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh=int(model.geom_dataid[index]);start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
        local=np.asarray(model.mesh_vert[start:start+count])
    else:
        half=size.copy()
        if kind in (int(mujoco.mjtGeom.mjGEOM_CYLINDER),int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            half=np.array([size[0],size[0],size[1]+(size[0] if kind==int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0)])
        if kind==int(mujoco.mjtGeom.mjGEOM_SPHERE):half=np.repeat(size[0],3)
        local=_corners(-half,half)
    return local


def _bounds(model,data,index):
    world=_local_points(model,index)@data.geom_xmat[index].reshape(3,3).T+data.geom_xpos[index]
    return world.min(axis=0),world.max(axis=0)


def backdrop_check(model,data):
    groups=dict(window=[],painting=[])
    for i in range(model.ngeom):
        if model.geom_group[i] in (0,3,4) or model.geom_rgba[i,3]<=.01:continue
        names=[model.geom(i).name or ''];body=int(model.geom_bodyid[i])
        while body:
            names.append(model.body(body).name or '');body=int(model.body_parentid[body])
        name=' '.join(names)
        if any(n.startswith(('vif_backdrop_window_','vif_style_window')) for n in names):groups['window'].append(i)
        elif (any(n=='vif_style_frame' or n.startswith('vif_style_frame_') for n in names)
              or ('vif_backdrop_' in name and ('wall_art' in name or 'picture_frame' in name))):groups['painting'].append(i)
    if not groups['window']:raise ValueError('backdrop has no window')
    if not groups['painting']:raise ValueError('backdrop has no visible painting')
    cam=model.camera(ROBOT_CAMERA).id;rotation=data.cam_xmat[cam].reshape(3,3).T;origin=data.cam_xpos[cam]
    focal=512/(2*math.tan(math.radians(float(model.cam_fovy[cam]))/2))
    result={}
    for name,ids in groups.items():
        if not ids:result[name]=None;continue
        boxes=[_bounds(model,data,i) for i in ids]
        low=np.min([b[0] for b in boxes],axis=0);high=np.max([b[1] for b in boxes],axis=0)
        # Project each primitive's oriented conservative box before taking
        # the screen union. A union WORLD box invents empty corners between
        # the casing, sill and open sash, falsely rejecting the clear zero
        # offset layout. Keep the full union world bounds for the 3-D check.
        rectangles=[]
        for index in ids:
            points=_local_points(model,index)
            vertices=_corners(points.min(axis=0),points.max(axis=0))
            world=vertices@data.geom_xmat[index].reshape(3,3).T+data.geom_xpos[index]
            eye=(world-origin)@rotation.T;near=-1e-5
            visible=[point for point in eye if point[2]<=near]
            for a,b in itertools.combinations(range(8),2):
                if bin(a^b).count('1')!=1:continue
                pa,pb=eye[a],eye[b]
                if (pa[2]<near)!=(pb[2]<near):visible.append(pa+(pb-pa)*(near-pa[2])/(pb[2]-pa[2]))
            if visible:
                pts=np.asarray(visible);screen=np.c_[320+focal*pts[:,0]/-pts[:,2],256-focal*pts[:,1]/-pts[:,2]]
                rect=[max(0,float(screen[:,0].min())),max(0,float(screen[:,1].min())),
                      min(640,float(screen[:,0].max())),min(512,float(screen[:,1].max()))]
                if rect[2]>rect[0] and rect[3]>rect[1]:rectangles.append(rect)
        rectangle=None
        if rectangles:
            rectangles=np.asarray(rectangles)
            rectangle=[float(rectangles[:,0].min()),float(rectangles[:,1].min()),
                       float(rectangles[:,2].max()),float(rectangles[:,3].max())]
        result[name]=dict(lower=low.tolist(),upper=high.tolist(),rectangle=rectangle,geoms=len(ids))
    three=two=False
    if result['painting']:
        a,b=result['window'],result['painting']
        three=bool(np.all(np.minimum(a['upper'],b['upper'])-np.maximum(a['lower'],b['lower'])>1e-9))
        a,b=a['rectangle'],b['rectangle']
        if a is not None and b is not None:two=min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])
    return dict(**result,overlap_3d=three,overlap_projected=bool(two),pass_=not(three or two))


def result_witnesses(model,states,trace,mission):
    """Segmentation at the delivered camera; measurement at policy resolution.

    A reference moves robot and pot render geoms away, leaving other scene
    occluders. No model or integration state is modified. This measures robot/
    pot occlusion and tea area; it does not claim human recognition accuracy.
    Result admission measures the tea surface, with a minimum cup-identity
    area. Occluding a lower exterior wall does not hide the filled result.
    """
    import cv2
    score=evaluate(trace,mission)
    if not score.success:raise ValueError('readability requires a successful physical rollout')
    if len(states)!=len(trace['frames']):raise ValueError('clip/state/trace clock mismatch')
    # Multisample color averaging can invent invalid packed segmentation IDs.
    # A private model changes only mask rasterization, never RGB or physics.
    model=copy.copy(model)
    model.vis.quality.offsamples=0
    renderer=mujoco.Renderer(model,height=512,width=640)
    option=mujoco.MjvOption();option.geomgroup[0]=0;option.geomgroup[3]=0;option.geomgroup[4]=0;option.sitegroup[:]=0
    viewer=PourMannerEnv();viewer.model=model
    data=mujoco.MjData(model);cache={}
    cup_ids=[model.body(f'cup{i}').id for i in range(len(trace['inventory']))]
    cup_geoms=[np.array([g for g in range(model.ngeom) if model.geom_bodyid[g]==body]) for body in cup_ids]
    identity_geoms=[np.array([g for g in ids if (model.geom(g).name or '').startswith(f'cup{i}_wall')])
                    for i,ids in enumerate(cup_geoms)]
    tea_geoms=[model.geom(f'tea_surface{i}').id for i in range(len(cup_ids))]
    def area(mask):return float(cv2.resize(mask.astype(np.float32),(224,224),interpolation=cv2.INTER_AREA).sum())
    def frame(index):
        if index in cache:return cache[index]
        mujoco.mj_setState(model,data,states[index],mujoco.mjtState.mjSTATE_INTEGRATION);mujoco.mj_forward(model,data)
        renderer.update_scene(data,camera=ROBOT_CAMERA,scene_option=option);viewer._augment_tea_scene(renderer,model,data)
        renderer.enable_segmentation_rendering();actual=renderer.render().copy()
        for j in range(renderer.scene.ngeom):
            g=renderer.scene.geoms[j]
            if g.objtype!=mujoco.mjtObj.mjOBJ_GEOM:continue
            name=model.geom(g.objid).name or '';body=int(model.geom_bodyid[g.objid])
            if name.startswith(('robot0_','gripper0_','fixed_mount0_')) or body==model.body('pot').id:g.pos[:]=[0.,0.,-100.]
        reference=renderer.render().copy();renderer.disable_segmentation_rendering()
        metrics=[]
        for ids,identity,tea in zip(cup_geoms,identity_geoms,tea_geoms):
            own=area(np.isin(actual[:,:,0],ids)&(actual[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)))
            identity_area=area(np.isin(actual[:,:,0],identity)&(actual[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)))
            full=area(np.isin(reference[:,:,0],ids)&(reference[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)))
            tea_area=area((actual[:,:,0]==tea)&(actual[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)))
            tea_full=area((reference[:,:,0]==tea)&(reference[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)))
            metrics.append(dict(cup_pixels=own,reference_pixels=full,visible_fraction=own/full if full else 0.,
                identity_pixels=identity_area,tea_pixels=tea_area,tea_reference_pixels=tea_full,
                tea_visible_fraction=tea_area/tea_full if tea_full else 0.))
        cache[index]=metrics;return metrics
    rows=[]
    try:
        pours=score.details['per_pour'];times=np.array([r['time'] for r in trace['frames']])
        for k,pour in enumerate(pours):
            i=trace['inventory'].index(pour['cup'])
            stop=pours[k+1]['first'] if k+1<len(pours) else float('inf')
            candidates=np.flatnonzero((times>=pour['last'])&(times<stop))
            witnesses=[];best=None
            for index in candidates:
                m=frame(int(index))[i];row=dict(frame=int(index),**m)
                if best is None or m['tea_visible_fraction']>best['tea_visible_fraction']:best=row
                if m['identity_pixels']>=30 and m['tea_visible_fraction']>=.9 and m['tea_pixels']>=30:
                    witnesses.append(row)
                    if len(witnesses)>=3:break
            rows.append(dict(cup=pour['cup'],pass_=bool(witnesses),witnesses=witnesses,best=best))
        end=[]
        for index in range(max(0,len(states)-3),len(states)):
            metrics=frame(index)
            end.append(dict(frame=index,pass_=all(m['identity_pixels']>=30 and m['tea_visible_fraction']>=.9 and m['tea_pixels']>=30 for m in metrics),cups=metrics))
        return dict(pass_=all(r['pass_'] for r in rows) and all(r['pass_'] for r in end),
                    pours=rows,end=end,frames_measured=len(cache),policy_resolution=[224,224],
                    criterion='90 percent of reference tea surface, at least 30 tea pixels and 30 colored-wall identity pixels')
    finally:
        renderer.close()
        # The temporary viewer owns no simulator or renderer.
        viewer.model=None
