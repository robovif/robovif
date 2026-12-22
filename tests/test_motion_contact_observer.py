"""Construction's batched, read-only cached and fresh observations."""
import mujoco
import numpy as np
import pytest
from vifbench.families.block_build.depth_observer import ConstructionDepthObserver as ContactDepthObserver


def fixture():
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="box" size=".1 .1 .1"/>
      <body pos="0 0 .1995"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return model,data


def test_cached_and_fresh_observations_keep_their_own_contact_geometry_and_live_state():
    model,data=fixture();observer=ContactDepthObserver(model)
    data.qpos[2]=.1985  # Deliberately retain the preceding collision evaluation.
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    before=np.empty(mujoco.mj_stateSize(model,spec));mujoco.mj_getState(model,data,before,spec)
    geometry=data.geom_xpos.copy();acceleration=data.qacc.copy()
    cached=observer.observe(data);fresh=observer.observe(data,fresh=True)
    assert cached['geometry_complete'] and fresh['geometry_complete']
    assert cached['geometric_depth_m']==pytest.approx(.0005,abs=1e-11)
    assert fresh['geometric_depth_m']==pytest.approx(.0015,abs=1e-11)
    assert cached['evaluation']=='cached' and fresh['evaluation']=='fresh_scratch'
    after=before.copy();mujoco.mj_getState(model,data,after,spec)
    np.testing.assert_array_equal(after,before)
    np.testing.assert_array_equal(data.geom_xpos,geometry)
    np.testing.assert_array_equal(data.qacc,acceleration)


def test_foreign_model_is_rejected():
    model,data=fixture();other,_=fixture()
    with pytest.raises(ValueError,match='original model'):ContactDepthObserver(other).observe(data)


def test_nonfinite_contact_is_unavailable_instead_of_an_observed_zero():
    model,data=fixture();assert data.ncon
    data.contact[0].dist=float('nan')
    result=ContactDepthObserver(model).observe(data)
    assert not result['geometry_complete'] and result['depth_m'] is None
    assert result['native_depth_m'] is None and result['unchecked_contacts']==1
    assert result['checked_contacts']==data.ncon-1
    assert result['geometric_known_depth_m']>.00049


def test_nonfinite_advanced_state_cannot_be_forwarded_into_a_successful_certificate(monkeypatch):
    model,data=fixture();observer=ContactDepthObserver(model);data.qpos[2]=float('nan')
    def forbidden(*args):raise AssertionError('nonfinite live state must not be scratch-forwarded')
    monkeypatch.setattr(mujoco,'mj_forward',forbidden)
    for fresh in (False,True):
        result=observer.observe(data,fresh=fresh)
        assert not result['geometry_complete'] and result['depth_m'] is None
        assert result['reason']=='nonfinite_physics_state'


def test_external_control_callback_is_not_invoked_by_observation():
    model,data=fixture();calls=[];previous=mujoco.get_mjcb_control()
    try:
        mujoco.set_mjcb_control(lambda model,data:calls.append(float(data.time)))
        observer=ContactDepthObserver(model)
        result=observer.observe(data,fresh=True)
        assert not result['geometry_complete'] and result['depth_m'] is None
        assert result['reason']=='unsupported_native_callback' and calls==[]
    finally:mujoco.set_mjcb_control(previous)


def test_batched_box_observation_matches_each_scalar_contact_and_reads_mutations():
    from vifbench.motion.contact_depth import contact_depth
    model,data=fixture();observer=ContactDepthObserver(model)
    for extra in (0.,.0004,.0012):
        model.geom_size[1,2]=.1+extra
        expected=[contact_depth(model,data,c) for c in data.contact[:data.ncon]]
        actual=observer.observe(data)
        assert actual['geometry_complete'] and actual['checked_contacts']==data.ncon
        assert actual['native_depth_m']==max(x.native_depth_m for x in expected)
        assert actual['geometric_depth_m']==pytest.approx(max(x.geometric_depth_m for x in expected),abs=1e-12)
    model.geom_size[1,2]=float('nan')
    actual=observer.observe(data)
    assert not actual['geometry_complete'] and actual['depth_m'] is None


def test_valid_boxes_use_batch_and_keep_deeper_native_distance(monkeypatch):
    import vifbench.families.block_build.depth_observer as module
    model,data=fixture();data.contact[0].dist=-.0008
    def forbidden(*args):raise AssertionError('valid box pair should use the batch')
    monkeypatch.setattr(module,'contact_depth',forbidden)
    actual=ContactDepthObserver(model).observe(data)
    assert actual['geometry_complete'] and actual['depth_m']==.0008
    assert actual['geometric_depth_m']==pytest.approx(.0005,abs=1e-11)


def test_overflowed_batch_geometry_is_unavailable_not_a_zero_depth():
    model,data=fixture()
    data.geom_xpos[0,0]=-1e308;data.geom_xpos[1,0]=1e308
    with np.errstate(over='ignore',invalid='ignore'):
        result=ContactDepthObserver(model).observe(data)
    assert not result['geometry_complete'] and result['depth_m'] is None
    assert result['unchecked_contacts']==data.ncon
    assert np.isfinite(result['native_depth_m'])


def test_inverse_shape_from_numpy_200_remains_a_contact_vector(monkeypatch):
    model,data=fixture()
    unique=np.unique
    def older_shape(*args,**kwargs):
        pairs,inverse=unique(*args,**kwargs)
        return pairs,inverse.reshape(-1,1)
    monkeypatch.setattr(np,'unique',older_shape)
    result=ContactDepthObserver(model).observe(data)
    assert result['geometry_complete'] and result['checked_contacts']==data.ncon
    assert result['geometric_depth_m']==pytest.approx(.0005,abs=1e-11)


def test_empty_contact_arrays_are_complete_zero_observations():
    model,data=fixture();data.qpos[2]=1.;mujoco.mj_forward(model,data)
    assert data.ncon==0
    result=ContactDepthObserver(model).observe(data)
    assert result['geometry_complete'] and result['depth_m']==0.
    assert result['checked_contacts']==result['unchecked_contacts']==0


def test_mixed_box_and_sphere_contacts_keep_scalar_geometry_and_counts():
    from vifbench.motion.contact_depth import contact_depth
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="box" size="1 1 .1"/>
      <body pos="-.3 0 .1995"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
      <body pos=".3 0 .1995"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    expected=[contact_depth(model,data,c) for c in data.contact[:data.ncon]]
    result=ContactDepthObserver(model).observe(data)
    assert result['geometry_complete'] and result['checked_contacts']==data.ncon
    assert result['geometric_depth_m']==pytest.approx(max(v.geometric_depth_m for v in expected),abs=1e-12)
