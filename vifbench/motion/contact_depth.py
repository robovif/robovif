"""Read-only conservative depth observations for rigid MuJoCo contacts.

Contact-manifold distance and shape overlap are distinct observations. In a
measured box/box fixture the former understated the latter. Raw GJK also
produced false negative gaps for separated box/box and cylinder/mesh pairs.
Independent support-plane bounds avoid trusting those distances. No witness
or dynamics state is changed by these observations.
"""
from __future__ import annotations

from typing import NamedTuple
import numpy as np


def _det3_single(r):
    return (
        r[0, 0] * (r[1, 1] * r[2, 2] - r[1, 2] * r[2, 1])
        - r[0, 1] * (r[1, 0] * r[2, 2] - r[1, 2] * r[2, 0])
        + r[0, 2] * (r[1, 0] * r[2, 1] - r[1, 1] * r[2, 0])
    )


def _det3_batch(r):
    return (
        r[:, 0, 0] * (r[:, 1, 1] * r[:, 2, 2] - r[:, 1, 2] * r[:, 2, 1])
        - r[:, 0, 1] * (r[:, 1, 0] * r[:, 2, 2] - r[:, 1, 2] * r[:, 2, 0])
        + r[:, 0, 2] * (r[:, 1, 0] * r[:, 2, 1] - r[:, 1, 1] * r[:, 2, 0])
    )


def _cross3(a, b):
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


_EYE3 = np.eye(3, dtype=np.float64)
_EYE3.flags.writeable = False


def _proper_rotation(rotation):
    """Reject nonfinite arithmetic as well as non-rigid cached transforms."""
    rotation=np.asarray(rotation,float)
    if rotation.shape!=(3,3) or not np.isfinite(rotation).all():return False
    try:
        with np.errstate(over='ignore',invalid='ignore'):
            gram=rotation.T@rotation
            determinant=float(_det3_single(rotation))
            if not np.isfinite(determinant) or (0.5e-8 < abs(determinant - 1.0) <= 2e-8):
                determinant=float(np.linalg.det(rotation))
    except np.linalg.LinAlgError:return False
    return bool(np.isfinite(gram).all() and np.isfinite(determinant)
        and np.max(np.abs(gram-_EYE3))<=1e-8 and abs(determinant-1)<=1e-8)


def box_gap_lower_bound(position_a,rotation_a,size_a,position_b,rotation_b,size_b):
    """Lower bound on signed convex separation of two solid oriented boxes.

    Outside, a positive SAT gap underbounds Euclidean surface distance.
    Inside the Minkowski difference, the nearest facet plane gives the
    minimum translation to separation. Its normals are the two boxes'
    axes and their edge cross products. Dropping a numerically parallel
    axis can only lower the result, making negative depth conservative.
    """
    pa,pb=np.asarray(position_a,float),np.asarray(position_b,float)
    aa,bb=np.asarray(rotation_a,float),np.asarray(rotation_b,float)
    sa,sb=np.asarray(size_a,float),np.asarray(size_b,float)
    if (pa.shape!=(3,) or pb.shape!=(3,) or aa.shape!=(3,3) or bb.shape!=(3,3)
            or sa.shape!=(3,) or sb.shape!=(3,) or not all(np.isfinite(x).all() for x in (pa,pb,aa,bb,sa,sb))
            or np.any(sa<=0) or np.any(sb<=0)):
        raise ValueError('box geometry needs finite poses and positive half extents')
    for rotation in (aa,bb):
        if not _proper_rotation(rotation):
            raise ValueError('box geometry needs a proper orthonormal rotation')
    return _box_gap_core(pa,aa,sa,pb,bb,sb)


def _box_gap_core(pa,aa,sa,pb,bb,sb):
    """The SAT arithmetic of ``box_gap_lower_bound`` on already validated inputs."""
    at, bt = aa.T, bb.T
    axes=np.empty((15,3),dtype=np.float64)
    axes[:3]=at
    axes[3:6]=bt
    axes[6:]=_cross3(at[:,None,:],bt[None,:,:]).reshape(9,3)
    lengths=np.sqrt(np.sum(axes*axes,axis=1))
    valid=lengths>1e-12
    axes=axes[valid]/lengths[valid,None]
    radii=np.abs(axes@aa)@sa+np.abs(axes@bb)@sb
    d=pb-pa
    scale=max(1.,float(np.sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2])),float(sa[0]+sa[1]+sa[2]+sb[0]+sb[1]+sb[2]))
    return float(np.max(np.abs(axes@d)-radii)-128*np.finfo(float).eps*scale)


class ContactDepth(NamedTuple):
    native_depth_m: float
    geometric_depth_m: float
    depth_m: float
    geometry_checked: bool


def box_gap_lower_bounds(position_a, rotation_a, size_a, position_b, rotation_b, size_b):
    """Batch the scalar box SAT bound without changing its axes or allowance."""
    pa, pb = np.asarray(position_a, float), np.asarray(position_b, float)
    aa, bb = np.asarray(rotation_a, float), np.asarray(rotation_b, float)
    sa, sb = np.asarray(size_a, float), np.asarray(size_b, float)
    n = pa.shape[0] if pa.ndim else -1
    if (pa.shape != (n, 3) or pb.shape != (n, 3) or aa.shape != (n, 3, 3)
            or bb.shape != (n, 3, 3) or sa.shape != (n, 3) or sb.shape != (n, 3)
            or not all(np.isfinite(v).all() for v in (pa, pb, aa, bb, sa, sb))
            or np.any(sa <= 0) or np.any(sb <= 0)):
        raise ValueError("box geometry needs finite poses and positive half extents")
    if not n:
        return np.empty(0)
    rotations = np.concatenate((aa, bb))
    with np.errstate(over="ignore", invalid="ignore"):
        gram = rotations.transpose(0, 2, 1) @ rotations
        determinants = _det3_batch(rotations)
        borderline = (~np.isfinite(determinants)) | ((np.abs(determinants - 1.0) > 0.5e-8) & (np.abs(determinants - 1.0) <= 2e-8))
        if np.any(borderline):
            determinants[borderline] = np.linalg.det(rotations[borderline])
    if (not np.isfinite(gram).all() or not np.isfinite(determinants).all()
            or np.any(np.max(np.abs(gram-_EYE3), axis=(1, 2)) > 1e-8)
            or np.any(np.abs(determinants-1) > 1e-8)):
        raise ValueError("box geometry needs a proper orthonormal rotation")
    at, bt = aa.transpose(0, 2, 1), bb.transpose(0, 2, 1)
    axes = np.empty((n, 15, 3), dtype=np.float64)
    axes[:, :3, :] = at
    axes[:, 3:6, :] = bt
    axes[:, 6:, :] = _cross3(at[:, :, None, :], bt[:, None, :, :]).reshape(n, 9, 3)
    lengths = np.sqrt(np.sum(axes * axes, axis=2))
    active = lengths > 1e-12
    axes = axes / np.where(active, lengths, 1.)[:, :, None]
    radii = (np.sum(np.abs(axes @ aa)*sa[:, None, :], axis=2)
             + np.sum(np.abs(axes @ bb)*sb[:, None, :], axis=2))
    delta = pb - pa
    gaps = np.abs(np.sum(axes*delta[:, None, :], axis=2))-radii
    scale = np.maximum(1., np.maximum(np.sqrt(np.sum(delta*delta, axis=1)), np.sum(sa, axis=1)+np.sum(sb, axis=1)))
    result = np.max(np.where(active, gaps, -np.inf), axis=1)-128*np.finfo(float).eps*scale
    if not np.isfinite(result).all():
        raise ValueError("nonfinite box bound arithmetic")
    return result
def certified_geom_distance(model,data,a,b,cutoff):
    """Correct a pessimistic native distance only with a convex support proof.

    The bound underestimates separated distance and overestimates penetration.
    Thus a bound above a requested clearance proves that clearance even when
    GJK returns a false negative gap. Native runtime contact depths are separate.
    """
    import mujoco
    if not np.isfinite(cutoff) or cutoff<=0:
        raise ValueError('geometry distance cutoff must be finite and positive')
    native=float(mujoco.mj_geomDistance(model,data,a,b,cutoff,None))
    if not np.isfinite(native):
        raise ValueError('native geometry distance is nonfinite')
    # MuJoCo sometimes uses DBL_MAX rather than cutoff for a culled pair.
    # Normalize both forms to the same certified, cutoff-censored gap.
    if native>=cutoff:return float(cutoff)
    try:
        bound=_convex_gap_bound(model,data,a,b,None,int(mujoco.mjtGeom.mjGEOM_PLANE))
    except (ValueError,FloatingPointError):
        return native
    return min(float(cutoff),max(native,bound)) if np.isfinite(bound) else native


_MESH_VERT_CACHE: dict[tuple[int, int, int, int, int], tuple[bytes, np.ndarray, np.ndarray, bool, float]] = {}
_MESH_VERT_CACHE_LIMIT = 512


def _cached_mesh_verts(model, mesh: int):
    """Return validated ``(raw_bytes, verts_f64, verts_f64_T, is_finite, max_abs)`` for a compiled mesh.

    Always verifies raw bytes against ``model.mesh_vert[start:start+count]`` via a
    zero-copy C-level ``memoryview`` comparison so in-place mutations are never missed.
    """
    if not 0 <= mesh < model.nmesh:
        raise ValueError('invalid compiled mesh index')
    start = int(model.mesh_vertadr[mesh])
    count = int(model.mesh_vertnum[mesh])
    total = len(model.mesh_vert)
    if start < 0 or count < 1 or start + count > total:
        raise ValueError('invalid compiled mesh vertices')
    raw_slice = model.mesh_vert[start : start + count]
    key = (id(model), mesh, start, count, total)
    entry = _MESH_VERT_CACHE.get(key)
    if entry is not None:
        raw_view = memoryview(raw_slice).cast('B') if raw_slice.flags.c_contiguous else None
        if raw_view is not None and raw_view == entry[0]:
            return entry
    raw_contig = np.ascontiguousarray(raw_slice)
    raw_bytes = raw_contig.tobytes()
    verts = np.asarray(raw_contig, dtype=np.float64)
    verts.flags.writeable = False
    verts_T = np.ascontiguousarray(verts.T)
    verts_T.flags.writeable = False
    is_finite = bool(np.isfinite(verts).all())
    max_abs = float(np.max(np.abs(verts))) if is_finite else float('nan')
    entry = (raw_bytes, verts, verts_T, is_finite, max_abs)
    if len(_MESH_VERT_CACHE) >= _MESH_VERT_CACHE_LIMIT:
        _MESH_VERT_CACHE.clear()
    _MESH_VERT_CACHE[key] = entry
    return entry


_GEOM_TYPES_ALL = None


def _geom_types_all():
    """Cached tuple of MuJoCo geom-type ints plus bounded primitive/mesh lookup table."""
    global _GEOM_TYPES_ALL
    if _GEOM_TYPES_ALL is None:
        import mujoco
        plane = int(mujoco.mjtGeom.mjGEOM_PLANE)
        sphere = int(mujoco.mjtGeom.mjGEOM_SPHERE)
        capsule = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        ellipsoid = int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
        cylinder = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
        box = int(mujoco.mjtGeom.mjGEOM_BOX)
        mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
        bounded_set = (sphere, capsule, cylinder, ellipsoid, box, mesh)
        lut = np.zeros(max(bounded_set) + 16, dtype=bool)
        for g in bounded_set:
            lut[g] = True
        lut.flags.writeable = False
        _GEOM_TYPES_ALL = (plane, sphere, capsule, ellipsoid, cylinder, box, mesh, lut)
    return _GEOM_TYPES_ALL


def _support_intervals(model,data,geom,axes):
    """Projection intervals enclosing MuJoCo's compiled convex shape."""
    plane,sphere,capsule,ellipsoid,cylinder,box,mesh_type,_=_geom_types_all()
    kind=int(model.geom_type[geom]);size=np.asarray(model.geom_size[geom],float)
    rotation=np.asarray(data.geom_xmat[geom]).reshape(3,3)
    local=axes@rotation;centre=axes@data.geom_xpos[geom]
    if kind==mesh_type:
        mesh=int(model.geom_dataid[geom])
        _,_,verts_T,is_finite,_=_cached_mesh_verts(model,mesh)
        if not is_finite:raise ValueError('invalid compiled convex mesh')
        projected=local@verts_T
        return centre+projected.min(axis=1),centre+projected.max(axis=1)
    is_axial=kind==capsule or kind==cylinder
    active=size[:1] if kind==sphere else size[:2] if is_axial else size
    if (not np.isfinite(active).all() or active[0]<=0
            or (is_axial and active[1]<0)
            or (not is_axial and np.any(active<=0))):
        raise ValueError('invalid primitive dimensions')
    if kind==sphere:radius=np.full(len(axes),size[0])
    elif kind==capsule:radius=size[0]+size[1]*np.abs(local[:,2])
    elif kind==cylinder:radius=size[0]*np.sqrt(local[:,0]*local[:,0]+local[:,1]*local[:,1])+size[1]*np.abs(local[:,2])
    elif kind==ellipsoid:
        scaled=local*size
        radius=np.sqrt(np.sum(scaled*scaled,axis=1))
    elif kind==box:radius=np.abs(local)@size
    else:raise ValueError('unsupported bounded convex shape')
    if not np.isfinite(radius).all() or np.any(radius<=0):raise ValueError('invalid primitive support radius')
    return centre-radius,centre+radius


def _convex_gap_bound(model,data,a,b,contact,plane):
    """Any tested separating translation upper-bounds true penetration.

    For overlapping convex shapes, moving their projection intervals apart
    along ANY unit axis separates the shapes. The shortest tested such move
    therefore bounds minimum translation depth from above. More axes tighten
    the bound. A positive gap certifies separation without trusting GJK.
    """
    _,_,_,_,_,_,mesh_type,_=_geom_types_all()
    # Model geometry is mutable. Derive the rounding scale from the actual
    # support inputs, rather than trusting a possibly stale cached rbound.
    pa=data.geom_xpos[a];pb=data.geom_xpos[b]
    scale=max(1.,float(np.max(np.abs(pa))),float(np.max(np.abs(pb))))
    type_a=int(model.geom_type[a]);type_b=int(model.geom_type[b])
    for geom,gtype in ((a,type_a),(b,type_b)):
        if gtype==mesh_type:
            mesh=int(model.geom_dataid[geom])
            _,_,_,is_finite,max_abs=_cached_mesh_verts(model,mesh)
            if is_finite:
                scale=max(scale,max_abs)
            else:
                scale=float('nan')
        else:scale=max(scale,float(np.max(np.abs(model.geom_size[geom]))))
    allowance=128*np.finfo(float).eps*scale
    if type_a==plane or type_b==plane:
        surface,shape=(a,b) if type_a==plane else (b,a)
        normal=np.asarray(data.geom_xmat[surface]).reshape(3,3)[:,2]
        normal=normal/np.linalg.norm(normal)
        low,_=_support_intervals(model,data,shape,normal[None,:])
        return float(low[0]-normal@data.geom_xpos[surface]-allowance)
    ra=np.asarray(data.geom_xmat[a]).reshape(3,3);rb=np.asarray(data.geom_xmat[b]).reshape(3,3)
    frame=getattr(contact,'frame',None)
    n_axes=20 if frame is not None else 19
    axes=np.empty((n_axes,3),dtype=np.float64)
    axes[0:3]=_EYE3
    axes[3:6]=ra.T
    axes[6:9]=rb.T
    axes[9]=pb-pa
    axes[10:19]=_cross3(ra.T[:,None,:],rb.T[None,:,:]).reshape(9,3)
    if frame is not None:axes[19]=np.asarray(frame).reshape(-1)[:3]
    lengths=np.sqrt(np.sum(axes*axes,axis=1))
    valid=np.isfinite(lengths)&(lengths>1e-12)
    axes=axes[valid]/lengths[valid,None]
    low_a,high_a=_support_intervals(model,data,a,axes)
    low_b,high_b=_support_intervals(model,data,b,axes)
    return float(np.max(np.maximum(low_b-high_a,low_a-high_b))-allowance)


_GEOM_TYPES=None


def _geom_types():
    """(plane, box, supported set, mesh) as ints, read from mujoco once."""
    global _GEOM_TYPES
    if _GEOM_TYPES is None:
        import mujoco
        _GEOM_TYPES=(int(mujoco.mjtGeom.mjGEOM_PLANE),int(mujoco.mjtGeom.mjGEOM_BOX),
            frozenset(int(getattr(mujoco.mjtGeom,'mjGEOM_'+name))
                for name in ('PLANE','SPHERE','CAPSULE','ELLIPSOID','CYLINDER','BOX','MESH')),
            int(mujoco.mjtGeom.mjGEOM_MESH))
    return _GEOM_TYPES


def contact_depth(model,data,contact,*,rotation_checks=None):
    """Observe cached geometry at the same evaluation state as a contact.

    The caller chooses raw-step or freshly forwarded observations. This
    function never forwards or writes live data. The native observation
    is retained even when a geometric query is shallower. Unsupported flex
    contacts, height fields, SDF/plugin geoms and plane/plane pairs report
    geometry_checked=False. True means a finite conservative convex bound
    completed. Mesh support uses the compiled vertices, enclosing MuJoCo's
    physical convex hull. Bounds can overestimate penetration; a tiny negative
    bound does not prove actual overlap. The optional contact normal tightens
    the bound, so exact values depend on that frame as well as cached poses;
    no numeric equality across collision pipelines is implied. Admission requires
    a successful status and a finite depth, never only depth > limit.

    ``rotation_checks`` is an optional dict shared by the calls of ONE
    observation (same data, unchanged poses); it remembers each geom's
    rotation validity so the identical check is not repeated per contact.
    """
    model=getattr(model,'_model',model);data=getattr(data,'_data',data)
    if data.model is not model:raise ValueError('contact geometry data belongs to a different model')
    distance=float(contact.dist)
    if not np.isfinite(distance):return ContactDepth(float('nan'),float('nan'),float('nan'),False)
    native=max(0.,-distance)
    a,b=int(contact.geom1),int(contact.geom2)
    if not (0<=a<model.ngeom and 0<=b<model.ngeom):return ContactDepth(native,0.,native,False)
    types=(int(model.geom_type[a]),int(model.geom_type[b]))
    plane,box,supported,_=_geom_types()
    plugin=getattr(model,'geom_plugin',None)
    if (not (types[0] in supported and types[1] in supported) or types==(plane,plane)
            or (plugin is not None and any(int(plugin[g])>=0 for g in (a,b)))):
        return ContactDepth(native,0.,native,False)
    if not np.isfinite(data.geom_xpos[[a,b]]).all() or not np.isfinite(data.geom_xmat[[a,b]]).all():
        return ContactDepth(native,float('nan'),float('nan'),False)
    for geom in (a,b):
        proper=None if rotation_checks is None else rotation_checks.get(geom)
        if proper is None:
            proper=_proper_rotation(np.asarray(data.geom_xmat[geom]).reshape(3,3))
            if rotation_checks is not None:rotation_checks[geom]=proper
        if not proper or not np.isfinite(model.geom_rbound[geom]):
            return ContactDepth(native,float('nan'),float('nan'),False)
    box_pair=types[0]==box and types[1]==box
    try:
        if box_pair and not memo_safe():
            gap=box_gap_lower_bound(data.geom_xpos[a],data.geom_xmat[a].reshape(3,3),model.geom_size[a],
                data.geom_xpos[b],data.geom_xmat[b].reshape(3,3),model.geom_size[b])
        elif box_pair:
            # The poses and rotations were validated just above on the same
            # arrays; only the half extents remain to check before the SAT.
            sa=np.asarray(model.geom_size[a],float);sb=np.asarray(model.geom_size[b],float)
            if not (np.isfinite(sa).all() and np.isfinite(sb).all()) or np.any(sa<=0) or np.any(sb<=0):
                raise ValueError('box geometry needs finite poses and positive half extents')
            gap=_box_gap_core(np.asarray(data.geom_xpos[a],float),np.asarray(data.geom_xmat[a].reshape(3,3),float),sa,
                np.asarray(data.geom_xpos[b],float),np.asarray(data.geom_xmat[b].reshape(3,3),float),sb)
        else:
            gap=_convex_gap_bound(model,data,a,b,contact,plane)
    except ValueError:
        return ContactDepth(native,float('nan'),float('nan'),False)
    if not np.isfinite(gap):return ContactDepth(native,float('nan'),float('nan'),False)
    geometric=max(0.,-gap)
    return ContactDepth(native,geometric,max(native,geometric),True)


def certified_contact_depth(model,data,contact,*,limit=.001):
    """A conservative normal-axis pass, otherwise the complete V4 query.

    Returned provenance distinguishes the possibly looser single-axis bound
    from the full V4 bound. Valid-geometry arithmetic is retained; malformed
    rotations now require finite Gram and determinant intermediates. This is
    an observation optimization, not a
    new contact law or a larger permitted depth. Box/box and planes retain V4.
    The fast domain excludes extreme/degenerate dimensions, making all V4
    support calculations finite; anything outside it follows the original
    function with that stronger rotation validation. A numerical reserve
    keeps accepted fast results away from the admission boundary.
    """
    import mujoco
    def full():return contact_depth(model,data,contact),'support_axes_v4'
    if np.ndim(limit)!=0 or isinstance(limit,(bool,np.bool_)):
        raise ValueError('certification limit must be a scalar number')
    limit=float(limit)
    if not np.isfinite(limit) or limit<=0:raise ValueError('certification limit must be finite and positive')
    model=getattr(model,'_model',model);data=getattr(data,'_data',data)
    if data.model is not model:raise ValueError('contact geometry data belongs to a different model')
    distance=float(contact.dist)
    if not np.isfinite(distance):return full()
    a,b=int(contact.geom1),int(contact.geom2)
    if not (0<=a<model.ngeom and 0<=b<model.ngeom):return full()
    types=tuple(int(model.geom_type[g]) for g in (a,b))
    box=int(mujoco.mjtGeom.mjGEOM_BOX)
    supported={int(getattr(mujoco.mjtGeom,'mjGEOM_'+name)) for name in ('SPHERE','CAPSULE','ELLIPSOID','CYLINDER','BOX','MESH')}
    plugin=getattr(model,'geom_plugin',None)
    if (types==(box,box) or not set(types)<=supported
            or (plugin is not None and any(int(plugin[g])>=0 for g in (a,b)))):return full()
    if not np.isfinite(data.geom_xpos[[a,b]]).all() or not np.isfinite(data.geom_xmat[[a,b]]).all():return full()
    scale=max(1.,float(np.max(np.abs(data.geom_xpos[[a,b]]))))
    for geom,kind in zip((a,b),types):
        rotation=np.asarray(data.geom_xmat[geom]).reshape(3,3)
        if not _proper_rotation(rotation) or not np.isfinite(model.geom_rbound[geom]):return full()
        if kind==int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh=int(model.geom_dataid[geom])
            if not 0<=mesh<model.nmesh:return full()
            start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
            if start<0 or count<1 or start+count>len(model.mesh_vert):return full()
            vertices=np.asarray(model.mesh_vert[start:start+count],float)
            if not np.isfinite(vertices).all():return full()
            scale=max(scale,float(np.max(np.abs(vertices))))
        else:
            size=np.asarray(model.geom_size[geom],float)
            axial=kind in (int(mujoco.mjtGeom.mjGEOM_CAPSULE),int(mujoco.mjtGeom.mjGEOM_CYLINDER))
            active=size[:1] if kind==int(mujoco.mjtGeom.mjGEOM_SPHERE) else size[:2] if axial else size
            if not np.isfinite(active).all() or np.any(active<1e-12):return full()
            scale=max(scale,float(np.max(np.abs(size))))
    if not np.isfinite(scale) or scale>1e6:return full()
    frame=getattr(contact,'frame',None)
    if frame is None:return full()
    axis=np.asarray(frame,float).reshape(-1)[:3]
    if axis.shape!=(3,) or not np.isfinite(axis).all():return full()
    length=float(np.linalg.norm(axis[None,:],axis=1)[0])
    if not np.isfinite(length) or length<=1e-12:return full()
    axis=axis[None,:]/length
    try:
        low_a,high_a=_support_intervals(model,data,a,axis)
        low_b,high_b=_support_intervals(model,data,b,axis)
    except ValueError:return full()
    allowance=128*np.finfo(float).eps*scale
    gap=float(np.maximum(low_b-high_a,low_a-high_b)[0]-allowance)
    if not np.isfinite(gap):return full()
    native=max(0.,-distance);geometric=max(0.,-gap)
    observation=ContactDepth(native,geometric,max(native,geometric),True)
    reserve=max(1e-12,4096*np.finfo(float).eps*scale)
    if observation.depth_m+reserve<=limit:
        return observation,'contact_normal_support_bound'
    return full()


_MAX_BATCH_VERTICES=1_000_000


def prepare_contact_normal_bounds(model,data,contacts,*,limit=.001,include_boxes=False,fields=None):
    """Prepare bounded normal-axis certificates for one immutable observation.

    Only used geometry is validated. Primitive and compiled-mesh supports are
    grouped in NumPy; mesh groups are bounded by total stored vertices and
    per-projection scratch, independently, rather than a single aggregate
    element ceiling. At the default budget, stored float64 vertices use at
    most24MB and a projection's copied vertices plus output at most32MB;
    contact/geometry metadata uses memory linear in the input counts.
    Box/box certificates are opt-in; the default retains their full query.
    A valid projection axis also bounds box penetration, including containment.
    Returned bounds can be looser than the full separating-axis observation.
    None means the caller must run the full query,
    including its normal unavailable/error behavior. No full query runs here.
    The caller must not mutate model, cached poses or contacts before consuming
    these values; NativePanda's synchronous observer owns precisely this scope.
    ``fields`` may carry ``contact_fields(data)`` for these same contacts; the
    pair, frame and distance rows are then read from those arrays instead of
    one attribute at a time (identical values).
    """
    if type(include_boxes) is not bool:raise TypeError('include_boxes must be bool')
    if np.ndim(limit)!=0 or isinstance(limit,(bool,np.bool_)):
        raise ValueError('certification limit must be a scalar number')
    limit=float(limit)
    if not np.isfinite(limit) or limit<=0:raise ValueError('certification limit must be finite and positive')
    if fields is None:contacts=list(contacts)
    n=len(contacts) if fields is None else len(fields[2]);result=[None]*n
    if not n:return tuple(result)
    model=getattr(model,'_model',model);data=getattr(data,'_data',data)
    if data.model is not model:return tuple(result)
    ngeom=model.ngeom
    if fields is not None:
        g1,g2=fields[0],fields[1]
        pair_valid=(g1>=0)&(g1<ngeom)&(g2>=0)&(g2<ngeom)
        if not pair_valid.any():return tuple(result)
        g1_list=g1.tolist();g2_list=g2.tolist()
    else:
        g1_list=[int(c.geom1) for c in contacts]
        g2_list=[int(c.geom2) for c in contacts]
        g1=np.array(g1_list,dtype=np.int64);g2=np.array(g2_list,dtype=np.int64)
        pair_valid=(g1>=0)&(g1<ngeom)&(g2>=0)&(g2<ngeom)
        if not pair_valid.any():return tuple(result)
    used_set=set()
    for a_i,b_i in zip(g1_list,g2_list):
        if 0<=a_i<ngeom and 0<=b_i<ngeom:
            used_set.add(a_i);used_set.add(b_i)
    used_list=sorted(used_set)
    k=len(used_list)
    used=np.array(used_list,dtype=np.int64)
    idx_map={g:i for i,g in enumerate(used_list)}
    loc0=np.array([idx_map.get(a_i,0) for a_i in g1_list],dtype=np.int64)
    loc1=np.array([idx_map.get(b_i,0) for b_i in g2_list],dtype=np.int64)
    kind=np.asarray(model.geom_type[used],dtype=np.int64)
    sizes=np.asarray(model.geom_size[used],dtype=np.float64)
    positions=np.asarray(data.geom_xpos[used],dtype=np.float64)
    rotations=np.asarray(data.geom_xmat[used],dtype=np.float64).reshape(k,3,3)
    _,sphere,capsule,ellipsoid,cylinder,box,mesh_type,bounded_lut=_geom_types_all()
    present_kinds=set(kind.tolist())
    lut_len=len(bounded_lut)
    bounded=np.array([bool(bounded_lut[t]) if 0<=t<lut_len else False for t in kind.tolist()],dtype=bool)
    geom_ok=bounded&np.isfinite(positions).all(axis=1)&np.isfinite(model.geom_rbound[used])
    plugin=getattr(model,'geom_plugin',None)
    if plugin is not None:geom_ok&=np.asarray(plugin[used])<0
    # The tighter fast tolerance leaves a wide numerical margin to V4's1e-8
    # test. Invalid/extreme matrices are sanitized only for batch arithmetic;
    # their eligibility remains false and the caller still performs full V4.
    rotation_finite=np.isfinite(rotations).all(axis=(1,2))
    rotation_bounded=rotation_finite&(np.abs(rotations).max(axis=(1,2))<=2.)
    safe_rotations=rotations if rotation_bounded.all() else np.where(rotation_bounded[:,None,None],rotations,_EYE3)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore',under='ignore'):
        gram=safe_rotations.transpose(0,2,1)@safe_rotations
        determinants=_det3_batch(safe_rotations)
        ad=np.abs(determinants-1.)
        borderline=(~np.isfinite(determinants))|((ad>.25e-8)&(ad<=1e-8))
        if borderline.any():
            determinants[borderline]=np.linalg.det(safe_rotations[borderline])
            ad=np.abs(determinants-1.)
        proper=(rotation_bounded&np.isfinite(gram).all(axis=(1,2))&np.isfinite(determinants)
            &(np.abs(gram-_EYE3).max(axis=(1,2))<=.5e-8)&(ad<=.5e-8))
        geom_ok&=proper
        scale=np.maximum(1.,np.abs(positions).max(axis=1))
        has_mesh=mesh_type in present_kinds
        if has_mesh:
            primitives=kind!=mesh_type
            geom_ok[primitives]&=np.isfinite(sizes[primitives]).all(axis=1)
        else:
            geom_ok&=np.isfinite(sizes).all(axis=1)
        present_primitives=tuple(p for p in (sphere,capsule,cylinder,ellipsoid,box) if p in present_kinds)
        for primitive in present_primitives:
            rows=np.nonzero(kind==primitive)[0]
            active=sizes[rows,:1] if primitive==sphere else sizes[rows,:2] if primitive in (capsule,cylinder) else sizes[rows]
            geom_ok[rows]&=(active>=1e-12).all(axis=1)
            scale[rows]=np.maximum(scale[rows],np.abs(sizes[rows]).max(axis=1))
        # Validate and cache per-mesh float64 vertex arrays without copying per contact.
        mesh_verts_T: dict[int, tuple[np.ndarray, float]] = {}
        mesh_id_for_local=None
        if has_mesh:
            mesh_rows=np.nonzero((kind==mesh_type)&geom_ok)[0]
            mesh_id_for_local=np.full(k,-1,dtype=np.int64)
            if len(mesh_rows):
                mesh_ids=np.asarray(model.geom_dataid[used[mesh_rows]],dtype=np.int64)
                valid=(mesh_ids>=0)&(mesh_ids<model.nmesh)
                if not valid.all():
                    geom_ok[mesh_rows[~valid]]=False
                    mesh_rows=mesh_rows[valid];mesh_ids=mesh_ids[valid]
                if len(mesh_rows):
                    starts_m=model.mesh_vertadr[mesh_ids];counts_m=model.mesh_vertnum[mesh_ids]
                    valid=(starts_m>=0)&(counts_m>=1)&(starts_m+counts_m<=len(model.mesh_vert))
                    if not valid.all():
                        geom_ok[mesh_rows[~valid]]=False
                        mesh_rows=mesh_rows[valid];mesh_ids=mesh_ids[valid];counts_m=counts_m[valid]
                    if int(counts_m.sum())>_MAX_BATCH_VERTICES:
                        geom_ok[mesh_rows]=False;mesh_rows=np.empty(0,dtype=np.int64)
                    else:
                        for row_idx,mid in zip(mesh_rows.tolist(),mesh_ids.tolist()):
                            if mid not in mesh_verts_T:
                                try:
                                    _,_,v_T,is_fin,max_a=_cached_mesh_verts(model,mid)
                                except ValueError:
                                    geom_ok[row_idx]=False
                                    continue
                                if not is_fin:
                                    geom_ok[row_idx]=False
                                    continue
                                mesh_verts_T[mid]=(v_T,max_a)
                            v_T,max_a=mesh_verts_T[mid]
                            if max_a>float(scale[row_idx]):
                                scale[row_idx]=max_a
                            mesh_id_for_local[row_idx]=mid
        geom_ok&=np.isfinite(scale)&(scale<=1e6)
        if fields is not None:
            frame=fields[3][:,:3]
            distances=fields[2]
        else:
            frame=np.full((n,3),np.nan)
            for row,contact in enumerate(contacts):
                try:
                    value=np.asarray(getattr(contact,'frame',()),float).reshape(-1)
                    if len(value)>=3:frame[row]=value[:3]
                except (TypeError,ValueError):pass
            distances=np.full(n,np.nan)
            for row,contact in enumerate(contacts):
                try:distances[row]=float(contact.dist)
                except (TypeError,ValueError,OverflowError):pass
        # Native records always have9frame entries. Unsupported synthetic frames
        # are left to full V4; do not infer a zero-depth certificate from them.
        lengths=np.sqrt(frame[:,0]*frame[:,0]+frame[:,1]*frame[:,1]+frame[:,2]*frame[:,2])
        normal_ok=np.isfinite(frame).all(axis=1)&np.isfinite(lengths)&(lengths>1e-12)
        axes=np.divide(frame,lengths[:,None],out=np.zeros((n,3),dtype=np.float64),where=normal_ok[:,None])
        pair_scale=np.maximum(scale[loc0],scale[loc1])
        eligible=(pair_valid&geom_ok[loc0]&geom_ok[loc1]&normal_ok&np.isfinite(distances))
        if not include_boxes and box in present_kinds:
            eligible&=~((kind[loc0]==box)&(kind[loc1]==box))
        if not eligible.any():return tuple(result)

        def support(ids):
            types=kind[ids]
            low=np.full(n,np.nan);high=np.full(n,np.nan)
            for primitive in present_primitives:
                rows=np.nonzero(eligible&(types==primitive))[0]
                if not len(rows):continue
                own=ids[rows];axis=axes[rows]
                rot=rotations[own]
                local=axis[:,0:1]*rot[:,0,:]+axis[:,1:2]*rot[:,1,:]+axis[:,2:3]*rot[:,2,:]
                pos=positions[own]
                centre=axis[:,0]*pos[:,0]+axis[:,1]*pos[:,1]+axis[:,2]*pos[:,2]
                size=sizes[own]
                if primitive==sphere:radius=size[:,0]
                elif primitive==capsule:radius=size[:,0]+size[:,1]*np.abs(local[:,2])
                elif primitive==cylinder:radius=size[:,0]*np.sqrt(local[:,0]*local[:,0]+local[:,1]*local[:,1])+size[:,1]*np.abs(local[:,2])
                elif primitive==ellipsoid:
                    scaled=local*size
                    radius=np.sqrt(scaled[:,0]*scaled[:,0]+scaled[:,1]*scaled[:,1]+scaled[:,2]*scaled[:,2])
                else:radius=(np.abs(local)*size).sum(axis=1)
                valid=np.isfinite(radius)&(radius>0)
                if valid.all():
                    low[rows]=centre-radius;high[rows]=centre+radius
                else:
                    vr=rows[valid];low[vr]=centre[valid]-radius[valid];high[vr]=centre[valid]+radius[valid]
            if mesh_verts_T:
                rows=np.nonzero(eligible&(types==mesh_type))[0]
                if len(rows):
                    mids_for_rows=mesh_id_for_local[ids[rows]]
                    for mid in set(mids_for_rows.tolist()):
                        entry_m=mesh_verts_T.get(mid)
                        if entry_m is None:continue
                        v_T=entry_m[0]
                        selected=rows if len(mesh_verts_T)==1 else rows[mids_for_rows==mid]
                        own=ids[selected]
                        ax=axes[selected]
                        rot=rotations[own]
                        local=ax[:,0:1]*rot[:,0,:]+ax[:,1:2]*rot[:,1,:]+ax[:,2:3]*rot[:,2,:]
                        pos=positions[own]
                        centre=ax[:,0]*pos[:,0]+ax[:,1]*pos[:,1]+ax[:,2]*pos[:,2]
                        projected=local@v_T
                        low[selected]=centre+projected.min(axis=1)
                        high[selected]=centre+projected.max(axis=1)
            return low,high

        low_a,high_a=support(loc0);low_b,high_b=support(loc1)
        eps=np.finfo(float).eps
        gap=np.maximum(low_b-high_a,low_a-high_b)-(128*eps)*pair_scale
        geometric=np.maximum(0.,-gap);native=np.maximum(0.,-distances)
        union=np.maximum(native,geometric);reserve=np.maximum(1e-12,(4096*eps)*pair_scale)
        accepted=eligible&np.isfinite(gap)&np.isfinite(union)&(union+reserve<=limit)
    for row in np.nonzero(accepted)[0].tolist():
        result[row]=ContactDepth(float(native[row]),float(geometric[row]),float(union[row]),True)
    return tuple(result)


class ContactRecord:
    """Plain copy of the four contact fields the depth queries read.

    The values are the same float64/int words MuJoCo stores, read in bulk;
    building one ``MjContact`` wrapper per contact was the costly part.
    """
    __slots__=('geom1','geom2','dist','frame')

    def __init__(self,geom1,geom2,dist,frame):
        self.geom1=geom1;self.geom2=geom2;self.dist=dist;self.frame=frame


def contact_fields(data):
    """Bulk copies of the active contacts' geom1, geom2, dist and frame."""
    data=getattr(data,'_data',data)
    contacts=data.contact[:int(data.ncon)]
    geom1=np.array(contacts.geom1,dtype=np.int64).reshape(-1)
    geom2=np.array(contacts.geom2,dtype=np.int64).reshape(-1)
    dist=np.array(contacts.dist,dtype=np.float64).reshape(-1)
    frame=np.array(contacts.frame,dtype=np.float64).reshape(len(dist),9)
    return geom1,geom2,dist,frame


def records_from_fields(fields):
    """One ContactRecord per contact from ``contact_fields`` arrays."""
    geom1,geom2,dist,frame=fields
    return [ContactRecord(int(geom1[i]),int(geom2[i]),dist[i],frame[i]) for i in range(len(dist))]


def contact_records(data):
    """Bulk-read the active contacts: (records, raw field arrays)."""
    fields=contact_fields(data)
    return records_from_fields(fields),fields


_MEMO_PURE_NAMES=('contact_depth','prepare_contact_normal_bounds','certified_contact_depth','box_gap_lower_bound',
    'box_gap_lower_bounds','_box_gap_core','_convex_gap_bound','_support_intervals','_proper_rotation','_geom_types',
    'ContactDepth')
_MEMO_ORIGINALS=None


def memo_safe(**bound):
    """True when the depth queries are this module's own functions.

    The memo relies on those queries being pure functions of their inputs.
    If any of them (or a caller's bound name, passed as ``name=function``) has
    been replaced, for example by a test double that reads other state, the
    caller must evaluate every observation instead of reusing one.
    """
    global _MEMO_ORIGINALS
    if _MEMO_ORIGINALS is None:return False
    current=globals()
    return (all(current[name] is original for name,original in _MEMO_ORIGINALS.items())
            and all(_MEMO_ORIGINALS.get(name) is function for name,function in bound.items()))


class GeometryMemo:
    """Reuse a depth result when every input of the depth query is byte-identical.

    The depth observers are pure functions of the contact list (pair, distance,
    frame), the geom poses and the geom/mesh description in the model. After a
    raw ``mj_step`` the live contacts and poses come from the same collision
    pass that a scratch forward of the preceding state already evaluated, so the
    observer often sees the same inputs twice in a row. Both the legacy
    ``make_key/get/put`` path and the fast zero-copy ``lookup/store`` path
    enforce exact byte identity (separating -0.0 from 0.0 and never matching
    NaN by value), so a hit returns precisely what recomputation would return.
    """
    __slots__=(
        'model','key','value','hits','misses',
        '_fast_valid','_fast_extra','_fast_ncon','_fast_g1','_fast_g2','_fast_dist','_fast_frame',
        '_fast_dims','_fast_used','_fast_xpos','_fast_xmat','_fast_static','_fast_meshes','_fast_val',
    )

    def __init__(self,model):
        self.model=getattr(model,'_model',model)
        self.key=None;self.value=None;self.hits=0;self.misses=0
        self._fast_valid=False
        self._fast_extra=b''
        self._fast_ncon=-1
        self._fast_g1=b'';self._fast_g2=b'';self._fast_dist=b'';self._fast_frame=b''
        self._fast_dims=(0,0,0)
        self._fast_used=None
        self._fast_xpos=b'';self._fast_xmat=b''
        self._fast_static=()
        self._fast_meshes=()
        self._fast_val=None

    def lookup(self,data,fields,extra=b''):
        if not self._fast_valid or extra!=self._fast_extra:
            self.misses+=1
            return None
        geom1,geom2,dist,frame=fields
        ncon=len(dist)
        if ncon!=self._fast_ncon:
            self.misses+=1
            return None
        if ncon==0:
            self.hits+=1
            return self._fast_val
        if (memoryview(geom1).cast('B')!=self._fast_g1
                or memoryview(geom2).cast('B')!=self._fast_g2
                or memoryview(dist).cast('B')!=self._fast_dist
                or memoryview(frame).cast('B')!=self._fast_frame):
            self.misses+=1
            return None
        model=self.model
        if (model.ngeom,model.nmesh,len(model.mesh_vert))!=self._fast_dims:
            self.misses+=1
            return None
        used=self._fast_used
        if used is not None and len(used):
            if (np.ascontiguousarray(data.geom_xpos[used],np.float64).tobytes()!=self._fast_xpos
                    or np.ascontiguousarray(data.geom_xmat[used],np.float64).tobytes()!=self._fast_xmat):
                self.misses+=1
                return None
            plugin=getattr(model,'geom_plugin',None)
            cur_static=(
                np.ascontiguousarray(model.geom_type[used]).tobytes(),
                np.ascontiguousarray(model.geom_size[used]).tobytes(),
                np.ascontiguousarray(model.geom_rbound[used]).tobytes(),
                np.ascontiguousarray(model.geom_dataid[used]).tobytes(),
                b'' if plugin is None else np.ascontiguousarray(plugin[used]).tobytes(),
            )
            if cur_static!=self._fast_static:
                self.misses+=1
                return None
            for mesh,start,count,mesh_bytes in self._fast_meshes:
                if (int(model.mesh_vertadr[mesh])!=start
                        or int(model.mesh_vertnum[mesh])!=count
                        or memoryview(model.mesh_vert[start:start+count]).cast('B')!=mesh_bytes):
                    self.misses+=1
                    return None
        self.hits+=1
        return self._fast_val

    def store(self,data,fields,value,extra=b''):
        model=self.model
        geom1,geom2,dist,frame=fields
        ncon=len(dist)
        self._fast_valid=True
        self._fast_extra=extra
        self._fast_ncon=ncon
        self._fast_val=value
        if ncon==0:
            self._fast_g1=self._fast_g2=self._fast_dist=self._fast_frame=b''
            self._fast_used=None
            self._fast_meshes=()
            return
        self._fast_g1=np.ascontiguousarray(geom1).tobytes()
        self._fast_g2=np.ascontiguousarray(geom2).tobytes()
        self._fast_dist=np.ascontiguousarray(dist).tobytes()
        self._fast_frame=np.ascontiguousarray(frame).tobytes()
        self._fast_dims=(model.ngeom,model.nmesh,len(model.mesh_vert))
        both_list = geom1.tolist() + geom2.tolist()
        ngeom = model.ngeom
        used_list = sorted({g for g in both_list if 0 <= g < ngeom})
        used = np.array(used_list, dtype=np.int64) if used_list else np.empty(0, dtype=np.int64)
        self._fast_used=used
        if len(used):
            self._fast_xpos=np.ascontiguousarray(data.geom_xpos[used],np.float64).tobytes()
            self._fast_xmat=np.ascontiguousarray(data.geom_xmat[used],np.float64).tobytes()
            plugin=getattr(model,'geom_plugin',None)
            gtypes=np.ascontiguousarray(model.geom_type[used])
            gdataid=np.ascontiguousarray(model.geom_dataid[used])
            self._fast_static=(
                gtypes.tobytes(),
                np.ascontiguousarray(model.geom_size[used]).tobytes(),
                np.ascontiguousarray(model.geom_rbound[used]).tobytes(),
                gdataid.tobytes(),
                b'' if plugin is None else np.ascontiguousarray(plugin[used]).tobytes(),
            )
            mesh_type=_geom_types()[3]
            mesh_mask=gtypes==mesh_type
            meshes_info=[]
            if np.any(mesh_mask):
                for mid in sorted({int(m) for m in gdataid[mesh_mask].tolist() if 0<=int(m)<model.nmesh}):
                    start=int(model.mesh_vertadr[mid]);count=int(model.mesh_vertnum[mid])
                    if start>=0 and count>=1 and start+count<=len(model.mesh_vert):
                        raw_bytes=_cached_mesh_verts(model,mid)[0]
                        meshes_info.append((mid,start,count,raw_bytes))
                    elif start>=0 and count==0:
                        meshes_info.append((mid,start,0,b''))
            self._fast_meshes=tuple(meshes_info)
        else:
            self._fast_xpos=self._fast_xmat=b''
            self._fast_static=()
            self._fast_meshes=()

    def make_key(self,data,fields):
        model=self.model
        geom1,geom2,dist,frame=fields
        parts=[np.asarray(len(dist),np.int64),geom1,geom2,dist,frame,
            np.ascontiguousarray(data.geom_xpos,np.float64),np.ascontiguousarray(data.geom_xmat,np.float64),
            np.ascontiguousarray(model.geom_type),np.ascontiguousarray(model.geom_size),
            np.ascontiguousarray(model.geom_rbound),np.ascontiguousarray(model.geom_dataid),
            np.ascontiguousarray(model.mesh_vertadr),np.ascontiguousarray(model.mesh_vertnum),
            np.asarray(model.mesh_vert.shape,np.int64)]
        plugin=getattr(model,'geom_plugin',None)
        if plugin is not None:parts.append(np.ascontiguousarray(plugin))
        # The queries read the vertices of every mesh a contact geom uses, so
        # those exact bytes are part of the key as well.
        if len(dist):
            mesh_type=_geom_types()[3]
            meshes=sorted({int(model.geom_dataid[g]) for g in set(geom1.tolist())|set(geom2.tolist())
                           if 0<=g<model.ngeom and int(model.geom_type[g])==mesh_type})
            for mesh in meshes:
                if 0<=mesh<model.nmesh:
                    start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
                    if start>=0 and count>=0:
                        parts.append(np.ascontiguousarray(model.mesh_vert[start:start+count]))
        return b''.join(part.tobytes() for part in parts)

    def get(self,key):
        if key==self.key:
            self.hits+=1
            return self.value
        self.misses+=1
        return None

    def put(self,key,value):
        self.key=key;self.value=value


_MEMO_ORIGINALS={name:globals()[name] for name in _MEMO_PURE_NAMES}
