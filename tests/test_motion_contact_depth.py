"""CI-only analytical and native contact-depth measurement regressions."""
import mujoco
import numpy as np
import pytest
from types import SimpleNamespace
from vifbench.motion.contact_depth import contact_depth,box_gap_lower_bound


def fixture(kind='box',overlap=.0012):
    geometry='size=".1 .1 .1"' if kind=='box' else 'size=".1"'
    model=mujoco.MjModel.from_xml_string(f'''<mujoco><option gravity="0 0 0"/>
      <worldbody><geom name="a" type="{kind}" {geometry}/>
      <body pos="0 0 {'.2' if overlap is None else .2-overlap}"><freejoint/>
      <geom name="b" type="{kind}" {geometry} mass="1"/></body></worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return model,data


@pytest.mark.parametrize('overlap',[.0002,.0009,.0012,.0024])
def test_box_overlap_uses_analytic_geometry_even_when_manifold_depth_is_smaller(overlap):
    model,data=fixture(overlap=overlap)
    before=data.qpos.copy();assert data.ncon
    observations=[contact_depth(model,data,c) for c in data.contact[:data.ncon]]
    assert all(x.geometry_checked for x in observations)
    assert max(x.geometric_depth_m for x in observations)==pytest.approx(overlap,abs=1e-11)
    assert max(x.depth_m for x in observations)>=overlap-1e-11
    assert (max(x.depth_m for x in observations)>.001+1e-9)==(overlap>.001)
    np.testing.assert_array_equal(data.qpos,before)


def test_box_native_gjk_is_not_called_and_union_keeps_deeper_native_observation(monkeypatch):
    model,data=fixture(overlap=.0004)
    monkeypatch.setattr(mujoco,'mj_geomDistance',lambda *args:(_ for _ in ()).throw(AssertionError('box GJK forbidden')))
    observation=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=-.0008))
    assert observation.native_depth_m==.0008 and observation.depth_m==.0008
    assert observation.geometric_depth_m==pytest.approx(.0004,abs=1e-11)


def test_other_rigid_contacts_use_support_bounds_without_distance_queries_or_live_forward(monkeypatch):
    model,data=fixture(kind='sphere',overlap=.0004)
    monkeypatch.setattr(mujoco,'mj_forward',lambda *args:(_ for _ in ()).throw(AssertionError('no live forward')))
    monkeypatch.setattr(mujoco,'mj_geomDistance',lambda *args:(_ for _ in ()).throw(AssertionError('no GJK')))
    observation=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=-.0002))
    assert observation.geometry_checked and observation.depth_m==pytest.approx(.0004,abs=1e-11)


def test_nonfinite_distance_is_not_erased_by_max_and_flex_is_explicitly_unchecked():
    model,data=fixture()
    invalid=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=float('nan')))
    assert not np.isfinite(invalid.depth_m)
    flex=contact_depth(model,data,SimpleNamespace(geom1=-1,geom2=1,dist=-.0012))
    assert not flex.geometry_checked and flex.depth_m==.0012


def test_signed_box_bound_is_rigid_transform_invariant_for_penetration():
    from scipy.spatial.transform import Rotation
    rotation=Rotation.from_euler('xyz',[.3,.4,.5]).as_matrix();translation=np.array([3.,-2.,1.])
    a=np.zeros(3);b=np.array([0.,0.,.199]);half=np.full(3,.1)
    gap=box_gap_lower_bound(a,np.eye(3),half,b,np.eye(3),half)
    moved=box_gap_lower_bound(translation+rotation@a,rotation,half,translation+rotation@b,rotation,half)
    assert gap==pytest.approx(-.001,abs=1e-11) and moved==pytest.approx(gap,abs=1e-11)


def test_foreign_model_data_is_rejected_before_query():
    model,data=fixture();other,_=fixture()
    with pytest.raises(ValueError,match='different model'):
        contact_depth(other,data,SimpleNamespace(geom1=0,geom2=1,dist=-.0002))


def test_nonfinite_cached_geometry_is_not_a_successful_observation():
    model,data=fixture(kind='sphere')
    data.geom_xpos[1,0]=float('nan')
    observation=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=-.0002))
    assert not observation.geometry_checked and not np.isfinite(observation.depth_m)


def test_unsupported_rigid_heightfield_and_plane_pairs_are_not_claimed_checked(monkeypatch):
    model=mujoco.MjModel.from_xml_string('''<mujoco><asset><hfield name="terrain" nrow="2" ncol="2" size="1 1 1 .1"/></asset>
       <worldbody><geom type="hfield" hfield="terrain"/><geom type="plane" size="1 1 .1"/>
       <geom type="plane" size="1 1 .1" pos="0 0 -.1"/></worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    monkeypatch.setattr(mujoco,'mj_geomDistance',lambda *args:(_ for _ in ()).throw(AssertionError('unsupported query')))
    for pair in ((0,1),(1,2)):
        observation=contact_depth(model,data,SimpleNamespace(geom1=pair[0],geom2=pair[1],dist=-.0002))
        assert not observation.geometry_checked and observation.depth_m==.0002


def test_support_bound_never_queries_gjk_even_with_legacy_ccd_enabled(monkeypatch):
    model,data=fixture(kind='sphere')
    model.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    monkeypatch.setattr(mujoco,'mj_geomDistance',lambda *args:(_ for _ in ()).throw(AssertionError('no GJK')))
    observation=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=-.0002))
    assert observation.geometry_checked and observation.geometric_depth_m>=.0012-1e-11


@pytest.mark.parametrize('kind,size,radius',[
    ('sphere','.1',.1),('capsule','.1 .2',.3),
    ('cylinder','.1 .2',.2),('ellipsoid','.1 .2 .3',.3),('box','.1 .2 .3',.3)])
def test_primitive_plane_support_measures_full_shape_depth(kind,size,radius):
    model=mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom type="plane" size="1 1 .1"/>
      <geom type="{kind}" size="{size}" pos="0 0 {radius-.0012}"/>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    observation=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=-.0006))
    assert observation.geometry_checked
    assert observation.geometric_depth_m==pytest.approx(.0012,abs=1e-11)


def test_containment_uses_translation_to_separation_not_intersection_width():
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="sphere" size=".1"/><geom type="sphere" size=".01"/>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    observation=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=-.001))
    assert observation.geometry_checked
    assert observation.geometric_depth_m==pytest.approx(.11,abs=1e-11)


def test_compiled_mesh_support_preserves_authored_scale_offset_and_rotation():
    from vifbench.motion.contact_depth import _support_intervals
    vertices=np.array([[1,2,3],[2,2,3],[1,3,3],[1,2,4]],float)
    model=mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <mesh name="asymmetric" scale=".1 .2 .3" vertex="1 2 3 2 2 3 1 3 3 1 2 4"/>
      </asset><worldbody><geom type="mesh" mesh="asymmetric" pos=".4 .5 .6"
      quat=".7071067811865476 0 0 .7071067811865476"/></worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    axes=np.vstack((np.eye(3),np.array([1.,2.,3.])/np.sqrt(14)))
    low,high=_support_intervals(model,data,0,axes)
    rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    authored=(vertices*np.array([.1,.2,.3]))@rotation.T+np.array([.4,.5,.6])
    projections=axes@authored.T
    # MuJoCo stores compiled mesh vertices as float32.
    np.testing.assert_allclose(low,projections.min(axis=1),atol=1e-7,rtol=0)
    np.testing.assert_allclose(high,projections.max(axis=1),atol=1e-7,rtol=0)


def test_invalid_cached_rotation_is_not_claimed_checked():
    model,data=fixture(kind='sphere')
    data.geom_xmat[1,0]=2.
    observation=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=-.0002))
    assert not observation.geometry_checked and not np.isfinite(observation.depth_m)


@pytest.mark.parametrize('kind,size,bad_size',[
    ('sphere','.1',[-.1,0,0]),('capsule','.1 .2',[.1,-.2,0]),
    ('cylinder','.1 .2',[.1,-.2,0]),('ellipsoid','.1 .2 .3',[.1,-.2,.3]),
    ('box','.1 .2 .3',[.1,-.2,.3])])
def test_invalid_mutated_primitive_dimensions_are_not_claimed_checked(kind,size,bad_size):
    model=mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <geom type="plane" size="1 1 .1"/><geom type="{kind}" size="{size}"/>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    model.geom_size[1]=bad_size
    observation=contact_depth(model,data,SimpleNamespace(geom1=0,geom2=1,dist=-.0002))
    assert not observation.geometry_checked and not np.isfinite(observation.depth_m)


def test_batch_box_sat_matches_scalar_for_rotated_nested_and_nearly_parallel_boxes():
    from scipy.spatial.transform import Rotation
    from vifbench.motion.contact_depth import box_gap_lower_bounds
    rng=np.random.default_rng(20261023);n=300
    pa=rng.normal(size=(n,3));pb=pa+rng.normal(scale=.05,size=(n,3))
    sa=rng.uniform(.001,.2,size=(n,3));sb=rng.uniform(.001,.2,size=(n,3))
    ra=Rotation.random(n,random_state=rng).as_matrix();rb=Rotation.random(n,random_state=rng).as_matrix()
    ra[:5]=np.eye(3);rb[:5]=Rotation.from_euler('z',[[0.],[1e-14],[1e-12],[1e-10],[.3]]).as_matrix()
    scalar=np.array([box_gap_lower_bound(pa[i],ra[i],sa[i],pb[i],rb[i],sb[i]) for i in range(n)])
    batch=box_gap_lower_bounds(pa,ra,sa,pb,rb,sb)
    np.testing.assert_allclose(batch,scalar,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(box_gap_lower_bounds(pb,rb,sb,pa,ra,sa),scalar,rtol=1e-12,atol=1e-12)


def test_batch_box_sat_rejects_nonrigid_or_nonfinite_geometry():
    from vifbench.motion.contact_depth import box_gap_lower_bounds
    pos=np.zeros((2,3));rot=np.tile(np.eye(3),(2,1,1));size=np.full((2,3),.1)
    rot[1,0,0]=2.
    with pytest.raises(ValueError,match='orthonormal'):
        box_gap_lower_bounds(pos,rot,size,pos,np.tile(np.eye(3),(2,1,1)),size)
    rot[1]=np.eye(3);pos[1,0]=float('nan')
    with pytest.raises(ValueError,match='finite'):
        box_gap_lower_bounds(pos,rot,size,pos,rot,size)
