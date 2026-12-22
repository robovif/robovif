"""Native collision-gradient checks for all three Mink constraint groups."""
from types import SimpleNamespace
import numpy as np
import pytest
from vifbench.motion import IKSolver


@pytest.mark.parametrize('scene_first', [False, True])
@pytest.mark.parametrize('shape', ['ellipsoid', 'box'])
@pytest.mark.parametrize('group', ['scene', 'selected', 'self'])
@pytest.mark.parametrize('penetrating', [False, True])
def test_mink_contact_jacobian_matches_native_distance_gradient(scene_first, shape, group, penetrating):
    import mujoco
    gap = -.0002 if penetrating else .0002 if group == 'self' else .004
    scene = f'<body name="scene">' + ('' if group == 'self' else '<freejoint/>') + f'<geom name="scene_col" type="{shape}" size=".02 .015 .01"/></body>'
    root = '<body name="robot0_link1"><joint name="arm_j0" type="slide" axis="0 0 1" range="-3 3"/><geom name="robot0_spacer" type="sphere" size=".001" pos=".2 0 .3"/>'
    root += f'<body name="robot0_link2" pos="0 0 {.02+gap}"><joint name="arm_j1" axis="0 0 1" range="-3 3"/><geom name="robot0_link2_collision" type="mesh" mesh="cube"/>'
    root += ''.join(f'<body name="robot0_link{i+1}" pos="0 0 .1"><joint name="arm_j{i}" axis="0 0 1" range="-3 3"/><geom name="robot0_link{i+1}_collision" type="sphere" size=".001"/>' for i in range(2,7))
    root += '<site name="tool"/>' + '</body>'*7
    asset='<asset><mesh name="cube" vertex="-.01 -.01 -.01 -.01 -.01 .01 -.01 .01 -.01 -.01 .01 .01 .01 -.01 -.01 .01 -.01 .01 .01 .01 -.01 .01 .01 .01"/></asset>'
    model=mujoco.MjModel.from_xml_string('<mujoco><compiler angle="radian"/>'+asset+'<worldbody>'+(scene+root if scene_first else root+scene)+'</worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    joints=np.array([model.joint(f'arm_j{i}').id for i in range(7)])
    qi=model.jnt_qposadr[joints].copy();vi=model.jnt_dofadr[joints].copy()
    robot=SimpleNamespace(robot_model=SimpleNamespace(contact_geoms=[],base=SimpleNamespace(contact_geoms=['scene_col'] if group=='self' else [])))
    env=SimpleNamespace(_backend=SimpleNamespace(sim=SimpleNamespace(model=model,data=data),robots=[robot]),_arm_kinematics=lambda:(model,mujoco.MjData(model),qi,vi,model.jnt_range[joints].copy(),model.site('tool').id))
    ik=IKSolver(env);q=ik.current_q();p,r=ik.forward(q)
    first,second=model.geom('robot0_link2_collision').id,model.geom('scene_col').id
    pair=tuple(sorted((first,second)))
    if group=='self':limit=ik._filtered_self_limit()
    else:limit=ik.collision_pairs([second] if group=='selected' else ())[1].limit[2 if group=='selected' else 1]
    assert pair in limit.geom_id_pairs
    idx=limit.geom_id_pairs.index(pair)
    ik.configuration.update(ik._live_qpos())
    inequality=limit.compute_qp_inequalities(ik.configuration,.05)
    plus,minus=q.copy(),q.copy();plus[0]+=1e-6;minus[0]-=1e-6
    gradient=(ik.geom_distance(plus,pair)-ik.geom_distance(minus,pair))/2e-6
    assert gradient > .99
    assert inequality.G[idx,vi[0]] == pytest.approx(-gradient,abs=1e-4)
    contact=limit._compute_contact_with_minimum_distance(ik.configuration.data,*pair)
    assert (contact.geom1,contact.geom2)==tuple(sorted(pair,key=lambda g:(int(model.geom_type[g]),g)))
    # Scalar/public keys remain ID-normalised despite canonical QP internals.
    assert pair in ik.collision_pair_caps([second] if group=='selected' else ())
    if group != 'selected':
        result=ik.solve(p+[0,0,.02],r,seed=q,collision=group=='scene',self_collision=group=='self',iterations=20)
        assert result.position_error < .001
