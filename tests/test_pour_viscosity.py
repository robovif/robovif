"""Mechanical invariants of regional drag; execute on a simulator machine."""
import numpy as np
import pytest
import mujoco
from vifbench.families.pour_manner.env import PourMannerEnv


@pytest.mark.parametrize('region,position',[
    ('vessel',[0.,0.,.853]),('air',[.3,0.,.85]),('cup',[.12,0.,.79])])
def test_drag_dissipates_energy_and_owns_only_its_force(region,position):
    xyz=' '.join(map(str,position))
    model=mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body name="pot" pos="0 0 .8"><freejoint/><geom type="sphere" size=".05" mass=".22"/></body>
      <body name="bead" pos="{xyz}"><joint type="free" damping=".00005"/>
        <geom type="sphere" size=".001" mass=".000001"/></body>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model)
    carrier=np.array([.1,-.02,.03]);velocity=np.array([.2,.01,-.1])
    data.qvel[:3]=carrier;data.qvel[6:9]=velocity
    mujoco.mj_forward(model,data)
    env=PourMannerEnv();env.model=model;env.data=data
    env.pot_id=model.body('pot').id;env.bead_ids=[model.body('bead').id];env.bead_dofs=[6]
    env.xy=np.array([[.12,0.]]);env._released_beads=set();env._fluid_force=np.zeros(model.nv)
    external=np.zeros(model.nv);external[0]=.017
    data.qfrc_applied[:]=external
    try:
        env._update_moving_medium();first=data.qfrc_applied.copy()
        env._update_moving_medium()
        assert np.array_equal(data.qfrc_applied,first), 'force compensation accumulated'
        drag=data.qfrc_applied-external-model.dof_damping*data.qvel
        power=float(drag@data.qvel);mass=float(model.body_mass[env.bead_ids[0]])
        if region=='vessel':
            expected=-50*mass*np.sum((velocity-carrier)**2)
            assert np.allclose(drag[:3]+drag[6:9],0,atol=1e-14), 'vessel lost reaction force'
        else:
            rate=10 if region=='cup' else 50
            expected=-rate*mass*np.sum(velocity**2)
            assert np.array_equal(drag[:6],np.zeros(6)), 'stationary medium pushed the pot'
        assert power<=0 and np.isclose(power,expected,rtol=1e-12,atol=1e-15)
    finally:env.close()
