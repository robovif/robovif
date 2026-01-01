"""Public OSC admission uses geometric depth, with a native MuJoCo fixture."""
from types import SimpleNamespace
import mujoco
import numpy as np
import pytest
from vifbench.envs.robot import RobotTabletopEnv
from vifbench.core.oracle import PhysicalActionIncompletableError


def fixture(overlap):
    model=mujoco.MjModel.from_xml_string(f'''<mujoco><option gravity="0 0 0"/>
      <worldbody><geom type="box" size=".1 .1 .1"/>
      <body pos="0 0 {.2-overlap}"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    env=RobotTabletopEnv.__new__(RobotTabletopEnv)
    env._motion_setpoint=SimpleNamespace(command=lambda command,dimension:command)
    env._touch_setpoint=None;env._tv_remote_state=None
    env._motion_sim_step_originals={'step':object()};env._motion_depth_observer=None
    env._motion_substep_diagnostics={'physics_steps':0,'maximum_all_contact_depth_m':0.}
    env._pose_hold_active=lambda:False
    env._eef_pos=lambda:data.geom_xpos[1].copy()
    env.max_ee_step=.05
    called=[]
    def step(command):
        called.append(command.copy())
        for _ in range(25):
            mujoco.mj_step(model,data);env._observe_motion_touch_substep()
    env._backend=SimpleNamespace(action_dim=7,sim=SimpleNamespace(model=model,data=data),step=step)
    env._after_osc_step=lambda:None
    return env,model,data,called


def test_native_half_depth_cannot_admit_a_geometric_cap_violation():
    env,model,data,called=fixture(.0012)
    assert max(-float(c.dist) for c in data.contact[:data.ncon])<.001
    before=data.qpos.copy();clock=float(data.time)
    with pytest.raises(PhysicalActionIncompletableError) as caught:
        env._apply_osc_action(np.zeros(7,np.float32),record_samples=False)
    error=caught.value
    assert error.native_contact_depth_m<.001
    assert error.geometric_contact_depth_m==pytest.approx(.0012,abs=1e-11)
    assert error.conservative_contact_depth_m>.001
    assert error.geometry_complete and error.contact_depth_phase=='preflight'
    assert error.native_observed_steps==0 and called==[]
    np.testing.assert_array_equal(data.qpos,before);assert float(data.time)==clock


def test_valid_public_tick_checks_cached_and_new_endpoint_contacts_without_extra_physics():
    env,model,data,called=fixture(.0004)
    env._apply_osc_action(np.zeros(7,np.float32),record_samples=False)
    assert len(called)==1 and float(data.time)==pytest.approx(.05)
    assert env._motion_substep_observed_steps==25
    assert env._motion_substep_diagnostics['physics_steps']==25
    assert env._motion_substep_diagnostics['geometry_evaluations']==52
    assert env._motion_substep_diagnostics['geometry_complete']
    assert env._motion_substep_max_contact_depth_m<=.001


def test_unobserved_displacement_error_does_not_certify_initialized_zeros():
    env,model,data,called=fixture(.0004)
    error=env._osc_physical_error('controlled reset displacement failure')
    assert error.native_contact_depth_m is None and not error.native_contact_depth_complete
    assert error.geometric_contact_depth_m is None and error.conservative_contact_depth_m is None
    assert not error.geometry_complete and error.contact_depth_phase=='unobserved'


def test_preflight_and_fresh_native_values_do_not_change_the_legacy_raw_native_stream():
    env,model,data,called=fixture(.0004)
    env._motion_substep_observed_steps=0;env._motion_substep_last_time=0.
    data.qpos[2]=.1985  # Fresh overlap1.5mm; retain cached overlap.4mm.
    env._observe_motion_geometry(preflight=True)
    assert env._motion_substep_diagnostics['maximum_all_contact_depth_m']==0.
    assert env._motion_substep_diagnostics['maximum_native_union_contact_depth_m']>.00074
    preflight=env._osc_physical_error('controlled preflight rejection')
    assert preflight.native_contact_depth_source=='preflight_cached_and_fresh'
    assert preflight.native_contact_depth_m>.00074 and preflight.native_observed_steps==0
    data.time=.002;env._observe_motion_touch_substep()
    error=env._osc_physical_error('controlled observed rejection')
    assert error.native_contact_depth_source=='raw_step_cached' and error.native_observed_steps==1
    assert error.native_contact_depth_m==pytest.approx(.0002,abs=1e-11)
    assert error.native_union_contact_depth_m>.00074
    assert error.conservative_contact_depth_m==pytest.approx(.0015,abs=1e-11)
    assert env._motion_substep_diagnostics['maximum_all_contact_depth_m']==pytest.approx(.0002,abs=1e-11)
