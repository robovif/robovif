"""The native judgement snapshot must match the integrated control time."""
from types import SimpleNamespace
import mujoco
import numpy as np
from vifbench.families.organize.env import OrganizeEnv


def test_current_scratch_velocity_is_used_without_forwarding_live_data():
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="box" size=".01 .02 .03"/></body></worldbody></mujoco>')
    live=mujoco.MjData(model)
    live.qvel[3]=.1;mujoco.mj_forward(model,live)
    cached=live.cvel.copy()
    live.qvel[3]=0.
    scratch=mujoco.MjData(model)
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(model,spec))
    mujoco.mj_getState(model,live,state,spec);mujoco.mj_setState(model,scratch,state,spec)
    mujoco.mj_forward(model,scratch)
    env=SimpleNamespace(sim=SimpleNamespace(data=live),organize_motion_solver=True,
                        _motion_depth_observer=SimpleNamespace(scratch=scratch))
    assert OrganizeEnv._state_data(env) is scratch
    assert np.linalg.norm(scratch.cvel[1,:3])==0.
    assert np.array_equal(live.cvel,cached)
    scratch.qvel[3]=.2
    assert OrganizeEnv._state_data(env) is live
