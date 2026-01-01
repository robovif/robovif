"""Load compensation must balance gravity power and require actual contact."""
from types import SimpleNamespace
import numpy as np
import pytest
from vifbench.families.pour_manner.env import PourMannerEnv


@pytest.mark.parametrize('closing,sides',[(False,{'1','2'}),(True,{'1'}),(True,set())])
def test_payload_compensation_requires_bilateral_contact(closing,sides):
    env=PourMannerEnv();env._native_aux_on=closing;env.pot_id=0
    env._contact_sides=lambda name:sides
    assert env._native_additional_arm_torque() is None


def test_payload_compensation_balances_gravity_virtual_work():
    env=PourMannerEnv();env._native_aux_on=True;env.pot_id=0
    env._contact_sides=lambda name:{'1','2'}
    mass=.22;gravity=np.array([.2,-.1,-9.81]);offset=np.array([.091,.008,.045])
    env.model=SimpleNamespace(body_mass=np.array([mass]),opt=SimpleNamespace(gravity=gravity))
    env.data=SimpleNamespace(xipos=np.array([offset]));env._eef_pos=lambda:np.zeros(3)
    jacobian=np.array([[.1,.2,0,0,0,0,.1],[0,.3,.2,0,0,0,-.1],
        [0,0,.4,.1,0,0,.2],[.2,0,0,.5,0,0,0],[0,.1,0,0,.6,0,0],[0,0,.2,0,0,.7,.1]])
    env.controller=SimpleNamespace(J_full=jacobian)
    dq=np.array([.2,-.1,.3,.1,-.2,.4,.05]);twist=jacobian@dq
    com_velocity=twist[:3]+np.cross(twist[3:],offset)
    gravity_power=float((mass*gravity)@com_velocity)
    motor_power=float(env._native_additional_arm_torque()@dq)
    assert np.isclose(motor_power+gravity_power,0.,atol=1e-14)
