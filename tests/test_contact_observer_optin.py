"""Opt-in box certificates retain strict depth and observation coverage."""
import numpy as np
import mujoco
from vifbench.motion.contact_observer import ContactDepthObserver
from vifbench.motion.contact_depth import prepare_contact_normal_bounds


def scene():
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="floor" type="box" size=".3 .3 .01" pos="0 0 -.01"/>
      <body pos="0 0 .0195"><freejoint/>
        <geom name="cube" type="box" size=".01 .013 .02"/>
      </body></worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return model,data


def test_box_certificate_is_optin_and_does_not_survive_geometry_changes():
    model,data=scene()
    assert data.ncon>0
    assert all(x is None for x in prepare_contact_normal_bounds(model,data,data.contact[:data.ncon]))
    full=ContactDepthObserver(model)
    fast=ContactDepthObserver(model,certify_normals=True,certify_boxes=True)
    before=data.qpos.copy()
    a=full.observe_pair(data);b=fast.observe_pair(data)
    assert a['geometry_complete'] and b['geometry_complete']
    assert a['depth_m']<.001 and b['depth_m']<.001
    assert a['native_depth_m']==b['native_depth_m']
    assert a['checked_contacts']==b['checked_contacts']==2*data.ncon
    assert np.array_equal(data.qpos,before)
    assert fast.method_counts['contact_normal_support_bound']>0
    data.qpos[2]=.0188;mujoco.mj_forward(model,data)
    a=full.observe_pair(data);b=fast.observe_pair(data)
    assert a['depth_m']>.001 and b['depth_m']>.001
    assert a['native_depth_m']==b['native_depth_m']
    assert a['checked_contacts']==b['checked_contacts']==2*data.ncon


def test_box_certificate_refuses_malformed_cached_geometry():
    model,data=scene()
    data.geom_xmat[model.geom('cube').id,0]=np.nan
    result=ContactDepthObserver(model,certify_normals=True,certify_boxes=True).observe(data)
    assert not result['geometry_complete'] and result['depth_m'] is None
    assert result['unchecked_contacts']>0
