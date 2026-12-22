"""Room audit projects component geometry, not fictitious union-box corners."""
from types import SimpleNamespace
import mujoco
from vifbench.families.block_build.visibility import backdrop_audit


def fixture():
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <camera name="scene_camera" pos="0 0 0" quat="1 0 0 0" fovy="45"/>
      <geom name="vif_style_window_left" type="box" size=".02 .08 .02" pos="-.2 0 -1" group="1" contype="0" conaffinity="0"/>
      <geom name="vif_style_window_right" type="box" size=".02 .08 .02" pos=".2 0 -2" group="1" contype="0" conaffinity="0"/>
      <geom name="vif_style_frame" type="box" size=".02 .04 .02" pos=".22 0 -1" group="1" contype="0" conaffinity="0"/>
      </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    return SimpleNamespace(model=model,data=data,camera_width=640,camera_height=512)


def test_projected_bounds_do_not_use_empty_corners_between_window_components():
    env=fixture();result=backdrop_audit(env)
    assert not result['checks'][0]['overlap_projected']
    window=result['boxes']['window']['projected'];art=result['boxes']['styled_art']['projected']
    assert window[1][0]<art[0][0]


def test_actual_component_overlap_is_still_rejected():
    env=fixture();geom=env.model.geom('vif_style_frame').id
    env.model.geom_pos[geom]=[.2,0.,-2.]
    mujoco.mj_forward(env.model,env.data)
    result=backdrop_audit(env)
    assert result['checks'][0]['overlap_3d'] and result['checks'][0]['overlap_projected']
    assert not result['passed']
