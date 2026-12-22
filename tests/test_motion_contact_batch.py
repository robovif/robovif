"""Batch certificates vs scalar/full queries; CI-only, no rendering."""
from types import SimpleNamespace
import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tests.test_motion_contact_certification import fixture
from vifbench.motion.contact_depth import (contact_depth,certified_contact_depth,
    prepare_contact_normal_bounds,_support_intervals)
import vifbench.motion.contact_depth as module


def assert_decision(model,data,contacts):
    rows=prepare_contact_normal_bounds(model,data,contacts)
    assert len(rows)==len(contacts)
    for contact,prepared in zip(contacts,rows):
        reference=contact_depth(model,data,contact)
        actual=reference if prepared is None else prepared
        assert actual.geometry_checked==reference.geometry_checked
        if prepared is not None:
            assert actual.geometry_checked and np.isfinite(actual).all()
            assert actual.depth_m<=.001
            assert reference.depth_m<=actual.depth_m+1e-12
            scalar,method=certified_contact_depth(model,data,contact)
            assert scalar.geometry_checked
            if method=='contact_normal_support_bound':
                assert actual.geometric_depth_m==pytest.approx(scalar.geometric_depth_m,abs=1e-12)
        if actual.geometry_checked:
            assert (actual.depth_m>.001+1e-9)==(reference.depth_m>.001+1e-9)
    return rows


@pytest.mark.parametrize('kind',['sphere','capsule','cylinder','ellipsoid','mesh','box'])
@pytest.mark.parametrize('overlap',[.0004,.0009999999999,.001,.001+1e-9-1e-12,.001+1e-9+1e-12,.0012])
def test_batch_preserves_near_limit_full_decisions(kind,overlap):
    model,data,contact=fixture(kind,overlap)
    contacts=[]
    for normal,native in [([0,0,1],0.),([.6,0,.8],.001),([1,0,0],0.),([0,0,1],.0012)]:
        contacts.append(SimpleNamespace(geom1=0,geom2=1,dist=-native,frame=np.array(normal,float)))
    rows=assert_decision(model,data,contacts)
    if kind!='box' and overlap==.0004:assert rows[0] is not None
    if kind=='box':assert all(row is None for row in rows)


@pytest.mark.parametrize('kind',['sphere','capsule','cylinder','ellipsoid','mesh'])
def test_batch_random_proper_poses_and_normals(kind):
    model,data,contact=fixture(kind);rng=np.random.default_rng(164928)
    for iteration in range(16):
        for geom in (0,1):data.geom_xmat[geom]=Rotation.random(random_state=rng).as_matrix().ravel()
        axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
        data.geom_xpos[:]=0.
        _,ha=_support_intervals(model,data,0,axis[None,:]);lb,_=_support_intervals(model,data,1,axis[None,:])
        overlap=[.0004,.0009999999999,.0010000005,.0012][iteration%4]
        centre=rng.uniform(-.3,.3,size=3)
        data.geom_xpos[0]=centre;data.geom_xpos[1]=centre+axis*(ha[0]-lb[0]-overlap)
        contacts=[SimpleNamespace(geom1=0,geom2=1,dist=-value,frame=axis.copy()) for value in (0.,.0005,.001)]
        assert_decision(model,data,contacts)


@pytest.mark.parametrize('mutation',['size_nan','size_zero','rotation_nan','rotation_overflow','rotation_near_boundary',
    'position_nan','position_huge','rbound_nan','unsupported','vertices_nan','mesh_index','mesh_count'])
def test_batch_delegates_bad_extreme_and_marginal_geometry(mutation):
    model,data,contact=fixture('mesh' if mutation in ('vertices_nan','mesh_index','mesh_count') else 'ellipsoid')
    if mutation=='size_nan':model.geom_size[0,0]=float('nan')
    elif mutation=='size_zero':model.geom_size[0,0]=0.
    elif mutation=='rotation_nan':data.geom_xmat[0,0]=float('nan')
    elif mutation=='rotation_overflow':
        H=1e200;data.geom_xmat[0]=np.array([[1,H,H],[0,H,-H],[0,0,1/H]]).ravel()
    elif mutation=='rotation_near_boundary':data.geom_xmat[0,0]=np.sqrt(1+7e-9)
    elif mutation=='position_nan':data.geom_xpos[0,0]=float('nan')
    elif mutation=='position_huge':data.geom_xpos[0,0]=1e100
    elif mutation=='rbound_nan':model.geom_rbound[0]=float('nan')
    elif mutation=='unsupported':model.geom_type[0]=int(mujoco.mjtGeom.mjGEOM_HFIELD)
    elif mutation=='vertices_nan':model.mesh_vert[0,0]=float('nan')
    elif mutation=='mesh_index':model.geom_dataid[0]=model.nmesh
    elif mutation=='mesh_count':model.mesh_vertnum[0]=len(model.mesh_vert)+1
    with np.errstate(over='ignore',invalid='ignore'):
        assert prepare_contact_normal_bounds(model,data,[contact])==(None,)
        assert_decision(model,data,[contact])


def test_batch_vertex_budget_defers_to_full_without_omitting_contacts(monkeypatch):
    model,data,contact=fixture('mesh')
    monkeypatch.setattr(module,'_MAX_BATCH_VERTICES',1)
    contacts=[contact]*9
    assert prepare_contact_normal_bounds(model,data,contacts)==(None,)*9
    assert_decision(model,data,contacts)


def test_batch_unknown_frame_ids_model_and_native_values_are_deferred():
    model,data,contact=fixture()
    contacts=[SimpleNamespace(geom1=-1,geom2=1,dist=0.,frame=np.array([0,0,1.])),
        SimpleNamespace(geom1=0,geom2=1,dist=float('nan'),frame=np.array([0,0,1.])),
        SimpleNamespace(geom1=0,geom2=1,dist=0.,frame=np.array([0.,1.])),
        SimpleNamespace(geom1=0,geom2=1,dist=0.,frame=None)]
    assert prepare_contact_normal_bounds(model,data,contacts)==(None,)*len(contacts)
    other,_,_=fixture()
    assert prepare_contact_normal_bounds(other,data,[contact])==(None,)
    assert prepare_contact_normal_bounds(model,data,[])==()


def grouped_mesh_fixture():
    model=mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <mesh name="cube" vertex="-.05 -.05 -.05 .05 -.05 -.05 .05 .05 -.05 -.05 .05 -.05 -.05 -.05 .05 .05 -.05 .05 .05 .05 .05 -.05 .05 .05"/>
      <mesh name="rect" vertex="-.03 -.04 -.04 .03 -.04 -.04 .03 .04 -.04 -.03 .04 -.04 -.03 -.04 .04 .03 -.04 .04 .03 .04 .04 -.03 .04 .04"/>
      <mesh name="prism" vertex="-.05 -.05 -.05 .05 -.05 -.05 0 .05 -.05 -.05 -.05 .05 .05 -.05 .05 0 .05 .05"/>
      <mesh name="tetra" vertex="0 0 0 .1 0 0 0 .1 0 0 0 .1"/>
      </asset><worldbody>
      <geom name="unused0" type="sphere" size=".01" pos="99 0 0" contype="0" conaffinity="0"/>
      <geom name="cube" type="mesh" mesh="cube"/>
      <geom name="unused2" type="sphere" size=".01" pos="99 0 0" contype="0" conaffinity="0"/>
      <geom name="rect" type="mesh" mesh="rect"/>
      <geom name="unused4" type="sphere" size=".01" pos="99 0 0" contype="0" conaffinity="0"/>
      <geom name="prism" type="mesh" mesh="prism"/>
      <geom name="tetra" type="mesh" mesh="tetra" pos="0 0 -.05"/>
      <geom name="box" type="box" size=".1 .1 .1" pos="0 0 .1496"/>
      <geom name="rect_far" type="mesh" mesh="rect" pos="0 0 .0896"/>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    ids={name:model.geom(name).id for name in ('cube','rect','prism','tetra','box','rect_far')}
    pairs=[('cube','box'),('rect','box'),('prism','box'),('tetra','box'),
           ('cube','rect_far'),('rect_far','cube'),('prism','rect_far')]
    contacts=[SimpleNamespace(geom1=ids[a],geom2=ids[b],dist=0.,frame=np.array([0.,0.,1.]))
              for a,b in pairs for _ in range(13)]
    return model,data,contacts


def test_mesh_groups_distinct_same_counts_sparse_ids_and_actual_chunking(monkeypatch):
    model,data,contacts=grouped_mesh_fixture()
    assert {4,6,8}<=set(map(int,model.mesh_vertnum))
    # Used unique meshes total34vertices; repeated contacts exceed the64vertex
    # projection scratch, so this exercises real chunk boundaries, not fallback.
    monkeypatch.setattr(module,'_MAX_BATCH_VERTICES',64)
    model.geom_rbound[model.geom('unused0').id]=float('nan')
    rows=assert_decision(model,data,contacts)
    assert sum(row is not None for row in rows)>30
    cube=next(row for c,row in zip(contacts,rows) if c.geom1==model.geom('cube').id and c.geom2==model.geom('box').id)
    rect=next(row for c,row in zip(contacts,rows) if c.geom1==model.geom('rect').id and c.geom2==model.geom('box').id)
    assert cube.geometric_depth_m>.00039 and rect.geometric_depth_m<1e-10
    assert any(row is not None and c.geom1==model.geom('tetra').id for c,row in zip(contacts,rows))
    assert any(row is not None and c.geom2==model.geom('rect_far').id for c,row in zip(contacts,rows))
    # A common rigid transform preserves the represented compiled geometry.
    rotation=Rotation.from_euler('xyz',[.3,-.4,.2]).as_matrix();translation=np.array([.27,-.13,.4])
    data.geom_xpos[:]=data.geom_xpos@rotation.T+translation
    data.geom_xmat[:]=(rotation@data.geom_xmat.reshape(-1,3,3)).reshape(-1,9)
    for c in contacts:c.frame=rotation@c.frame
    moved=assert_decision(model,data,contacts)
    for before,after in zip(rows,moved):
        if before is not None:
            assert after is not None
            assert after.geometric_depth_m==pytest.approx(before.geometric_depth_m,abs=1e-12)


def test_batch_accepted_geometry_near_scale_ceiling():
    model,data,c=fixture('sphere')
    data.geom_xpos[:]+=np.array([9.9e5,-9.8e5,9.7e5])
    rows=assert_decision(model,data,[c])
    assert rows[0] is not None
