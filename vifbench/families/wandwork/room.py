"""Fail-closed compiled room bounds checks in the shared camera, before rendering."""
import itertools
import mujoco
import numpy as np
from vifbench.envs.backdrop import backdrop_descriptor


def check_room(model,data,seed):
    desc=backdrop_descriptor(seed)
    window=[i for i in range(model.ngeom) if model.geom(i).name.startswith('vif_style_window_') or model.geom(i).name=='vif_backdrop_window_sill']
    art=[[i for i in range(model.ngeom) if model.geom(i).name.startswith('vif_style_frame')]]
    assert window and art[0], 'Visible styled window and painting are required'
    camera=model.camera('scene_camera').id;campos=data.cam_xpos[camera];rot=data.cam_xmat[camera].reshape(3,3)
    def bounds(ids):
        assert ids,('Missing compiled painting',seed)
        allpoints=[];screen_points=[]
        for i in ids:
            kind=model.geom_type[i]
            if kind==mujoco.mjtGeom.mjGEOM_MESH:
                mid=model.geom_dataid[i];start=model.mesh_vertadr[mid];n=model.mesh_vertnum[mid]
                vs=model.mesh_vert[start:start+n];lo=vs.min(axis=0);hi=vs.max(axis=0)
            else:
                size=model.geom_size[i]
                if kind in (mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_ELLIPSOID):extent=size
                elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:extent=np.repeat(size[0],3)
                elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:extent=np.array([size[0],size[0],size[1]])
                elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:extent=np.array([size[0],size[0],size[1]+size[0]])
                else:raise ValueError(('Unsupported room primitive',model.geom(i).name,int(kind)))
                lo=-extent;hi=extent
            corners=np.array(list(itertools.product(*zip(lo,hi))))
            world=corners@data.geom_xmat[i].reshape(3,3).T+data.geom_xpos[i]
            allpoints.extend(world)
            local=(world-campos)@rot
            clipped=[v for v in local if v[2]<-.001]
            for k in range(8):
                for bit in (1,2,4):
                    if k&bit:continue
                    a,b=local[k],local[k|bit]
                    if (a[2]<-.001)!=(b[2]<-.001):
                        clipped.append(a+(-.001-a[2])/(b[2]-a[2])*(b-a))
            if clipped:
                clipped=np.asarray(clipped)
                focal=256/np.tan(np.deg2rad(model.cam_fovy[camera]/2))
                screen_points.extend(np.c_[320+focal*clipped[:,0]/-clipped[:,2],256-focal*clipped[:,1]/-clipped[:,2]])
        p=np.asarray(allpoints);lo=p.min(axis=0);hi=p.max(axis=0)
        if screen_points:
            pix=np.asarray(screen_points)
            rect=np.r_[np.maximum(pix.min(axis=0),[0,0]),np.minimum(pix.max(axis=0),[640,512])]
            if np.any(rect[2:]<=rect[:2]):rect=np.zeros(4)
        else:rect=np.zeros(4)
        return lo,hi,rect
    wl,wh,wr=bounds(window);rows=[]
    for ids in art:
        al,ah,ar=bounds(ids)
        volume_overlap=np.minimum(wh,ah)-np.maximum(wl,al)
        rect_overlap=np.minimum(wr[2:],ar[2:])-np.maximum(wr[:2],ar[:2])
        visible=np.all(wr[2:]>wr[:2]) and np.all(ar[2:]>ar[:2])
        box_intersects=bool(np.all(volume_overlap>=0));projected_intersects=bool(visible and np.all(rect_overlap>=0))
        row=dict(window_box=[wl.tolist(),wh.tolist()],painting_box=[al.tolist(),ah.tolist()],
                 window_rectangle_640=wr.tolist(),painting_rectangle_640=ar.tolist(),
                 both_visible=bool(visible),box_intersects=box_intersects,projected_intersects=projected_intersects)
        assert not box_intersects and not projected_intersects,('room overlap',seed,row)
        rows.append(row)
    return dict(seed=seed,style_revision=desc['style_revision'],n_paintings=len(art),pairs=rows,passed=True,
                metric='Compiled 3D boxes and near-plane-clipped projected primitive boxes; off-screen objects remain subject to the 3D separation check')


def separate_visible_art(root):
    """Older cozy style overrides backdrop placement; relocate its visible frame.

    Place it on the same wall as the actual glazed window, in the opposite bay.
    Keep the shared style and camera unchanged. Compiled bounds still fail closed.
    """
    from vifbench.envs.robot import _quat_from_matrix
    world=root.find('worldbody');win=world.find("body[@name='vif_style_window']")
    assert win is not None
    c=np.fromstring(win.get('pos'),sep=' ');axis=int(np.argmax(abs(c[:2])))
    normal=np.zeros(3);normal[axis]=-np.sign(c[axis]);tangent=np.array([normal[1],-normal[0],0.])
    target=c.copy();along=float(c@tangent);target-=tangent*along
    target+=tangent*(-.94 if along>=0 else .94)+normal*.035;target[2]=.56
    rotation=np.column_stack([tangent,normal,[0,0,1]])
    frame=world.find("geom[@name='vif_style_frame']")
    if frame is None:raise ValueError('cozy room requires its painting')
    origin=np.fromstring(frame.get('pos'),sep=' ')
    for geom in world.findall('geom'):
        if not geom.get('name','').startswith('vif_style_frame'):continue
        old=np.fromstring(geom.get('pos'),sep=' ');offset=old-origin
        geom.set('pos',' '.join(map(str,target+rotation@offset)))
        # Sun cylinder was turned to face the original inward +y normal.
        oldrot=np.array([[1,0,0],[0,0,-1],[0,1,0]]) if geom.get('name')=='vif_style_frame_sun' else np.eye(3)
        geom.set('quat',' '.join(map(str,_quat_from_matrix(rotation@oldrot))))
