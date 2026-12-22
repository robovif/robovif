"""Conservative pass/fallback counterexamples; CI only, no renderer."""
from types import SimpleNamespace
import mujoco
import numpy as np
import pytest
from vifbench.motion.contact_depth import contact_depth,certified_contact_depth


def fixture(kind='sphere',overlap=.0004):
    sizes={'sphere':'.1','capsule':'.1 .1','cylinder':'.1 .1','ellipsoid':'.08 .09 .1','box':'.1 .1 .1'}
    support=.2 if kind=='capsule' else .1
    assets=''
    geom=f'type="{kind}" size="{sizes[kind]}"' if kind!='mesh' else 'type="mesh" mesh="cube"'
    if kind=='mesh':
        assets='<asset><mesh name="cube" vertex="-.1 -.1 -.1 .1 -.1 -.1 .1 .1 -.1 -.1 .1 -.1 -.1 -.1 .1 .1 -.1 .1 .1 .1 .1 -.1 .1 .1"/></asset>'
    model=mujoco.MjModel.from_xml_string(f'<mujoco>{assets}<worldbody><geom name="a" {geom}/><body pos="0 0 {support+.1-overlap}"><freejoint/><geom name="b" type="box" size=".1 .1 .1" mass="1"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return model,data,SimpleNamespace(geom1=0,geom2=1,dist=0.,frame=np.array([0.,0.,1.,1.,0.,0.,0.,1.,0.]))


def assert_same(left,right):
    assert np.array_equal(np.asarray(left,float),np.asarray(right,float),equal_nan=True)


@pytest.mark.parametrize('kind',['sphere','capsule','cylinder','ellipsoid','mesh'])
def test_normal_axis_certifies_safe_supported_shapes_without_gjk_or_forward(kind,monkeypatch):
    model,data,c=fixture(kind)
    expected=contact_depth(model,data,c)
    before=data.qpos.copy()
    monkeypatch.setattr(mujoco,'mj_forward',lambda *a:(_ for _ in ()).throw(AssertionError('no forward')))
    monkeypatch.setattr(mujoco,'mj_geomDistance',lambda *a:(_ for _ in ()).throw(AssertionError('no GJK')))
    actual,method=certified_contact_depth(model,data,c)
    assert method=='contact_normal_support_bound' and actual.geometry_checked
    assert expected.depth_m<=actual.depth_m+1e-12 and actual.depth_m<=.001
    assert np.array_equal(before,data.qpos)


@pytest.mark.parametrize('kind',['sphere','capsule','cylinder','ellipsoid','mesh','box'])
@pytest.mark.parametrize('overlap',[.0004,.0009999999999,.001,.001+1e-9-1e-12,.001+1e-9+1e-12,.0012])
def test_admission_and_refusal_match_full_bound_near_limit(kind,overlap):
    model,data,c=fixture(kind,overlap)
    expected=contact_depth(model,data,c);actual,method=certified_contact_depth(model,data,c)
    assert actual.geometry_checked==expected.geometry_checked
    assert (actual.depth_m>.001+1e-9)==(expected.depth_m>.001+1e-9)
    if method=='support_axes_v4':assert_same(actual,expected)
    else:assert expected.depth_m<=actual.depth_m+1e-12<=.001+1e-12


@pytest.mark.parametrize('kind',['sphere','capsule','cylinder','ellipsoid','mesh'])
def test_loose_or_missing_normal_falls_back_without_false_refusal(kind):
    model,data,c=fixture(kind)
    for frame in (None,np.array([1.,0.,0.]),np.array([0.,0.,0.]),np.array([float('nan'),0.,1.])):
        c.frame=frame
        expected=contact_depth(model,data,c);actual,method=certified_contact_depth(model,data,c)
        assert method=='support_axes_v4';assert_same(actual,expected)
    c.frame=np.array([0.,0.,1.]);c.dist=-.0012
    actual,method=certified_contact_depth(model,data,c)
    assert method=='support_axes_v4' and actual.native_depth_m==.0012 and actual.depth_m>=.0012


@pytest.mark.parametrize('mutation',['dimension_zero','dimension_negative','dimension_nan','tiny_dimension','huge_dimension',
    'position_nan','position_huge','rotation_nan','rotation_improper','rotation_overflow','rbound_nan','unsupported','mesh_vertices_nan','mesh_index','mesh_count'])
def test_invalid_degenerate_or_extreme_geometry_preserves_original_status(mutation):
    kind='mesh' if mutation.startswith('mesh') else 'ellipsoid'
    model,data,c=fixture(kind)
    if mutation=='dimension_zero':model.geom_size[0,2]=0.
    elif mutation=='dimension_negative':model.geom_size[0,2]=-.1
    elif mutation=='dimension_nan':model.geom_size[0,2]=float('nan')
    elif mutation=='tiny_dimension':model.geom_size[0,2]=1e-300
    elif mutation=='huge_dimension':model.geom_size[0,2]=1e100
    elif mutation=='position_nan':data.geom_xpos[0,0]=float('nan')
    elif mutation=='position_huge':data.geom_xpos[0,0]=1e100
    elif mutation=='rotation_nan':data.geom_xmat[0,0]=float('nan')
    elif mutation=='rotation_improper':data.geom_xmat[0,0]=1.1
    elif mutation=='rotation_overflow':data.geom_xmat[0]=np.array([[1e308,1e308,1.],[-1e308,1e308,1.],[1e308,-1e308,1.]]).ravel()
    elif mutation=='rbound_nan':model.geom_rbound[0]=float('nan')
    elif mutation=='unsupported':model.geom_type[0]=int(mujoco.mjtGeom.mjGEOM_HFIELD)
    elif mutation=='mesh_vertices_nan':model.mesh_vert[0,0]=float('nan')
    elif mutation=='mesh_index':model.geom_dataid[0]=model.nmesh
    elif mutation=='mesh_count':model.mesh_vertnum[0]=len(model.mesh_vert)+1
    expected=contact_depth(model,data,c);actual,method=certified_contact_depth(model,data,c)
    assert method=='support_axes_v4';assert_same(actual,expected)


@pytest.mark.parametrize('limit',[True,[.001],0.,-1.,float('nan'),float('inf')])
def test_fast_limit_is_not_an_unchecked_override(limit):
    model,data,c=fixture()
    with pytest.raises(ValueError):certified_contact_depth(model,data,c,limit=limit)


def test_foreign_model_and_flex_status_are_preserved():
    model,data,c=fixture();other,_,_=fixture()
    with pytest.raises(ValueError,match='different model'):certified_contact_depth(other,data,c)
    c.geom1=-1
    actual,method=certified_contact_depth(model,data,c)
    assert method=='support_axes_v4';assert_same(actual,contact_depth(model,data,c))


def test_finite_overflow_rotation_cannot_bypass_full_unavailable_geometry():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="cylinder" size=".0001 .0001"/><body><freejoint/><geom type="sphere" size=".0001" mass=".001"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    H=1e200
    data.geom_xmat[0]=np.array([[1.,H,H],[0.,H,-H],[0.,0.,1./H]]).ravel()
    c=SimpleNamespace(geom1=0,geom2=1,dist=0.,frame=np.array([0.,0.,1.]))
    with np.errstate(over='ignore',invalid='ignore'):
        expected=contact_depth(model,data,c);actual,method=certified_contact_depth(model,data,c)
    assert not expected.geometry_checked and method=='support_axes_v4'
    assert_same(actual,expected)


def test_full_box_api_refuses_nonfinite_rotation_intermediates():
    from vifbench.motion.contact_depth import box_gap_lower_bound
    model,data,c=fixture('box')
    H=1e200;bad=np.array([[1.,H,H],[0.,H,-H],[0.,0.,1./H]])
    data.geom_xmat[0]=bad.ravel()
    expected=contact_depth(model,data,c)
    assert not expected.geometry_checked and not np.isfinite(expected.geometric_depth_m)
    with pytest.raises(ValueError,match='proper orthonormal'):
        box_gap_lower_bound(np.zeros(3),bad,np.full(3,.0001),np.zeros(3),np.eye(3),np.full(3,.0001))
