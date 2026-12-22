"""Block scene adapter to the shared solver and public Panda tracker.

The planner sees scratch poses only. Executing objects remain free bodies;
the arm receives torques derived from public seven-dimensional actions.
"""
from types import SimpleNamespace

import numpy as np


def initialize(env):
    from robosuite.controllers.parts.arm.osc import OperationalSpaceController
    from vifbench.envs.planned_setpoint import PlannedSetpoint
    from vifbench.motion import IKSolver

    sim = env._motion_sim
    owned = [env.model.geom(g).name for g in range(env.model.ngeom)
             if (env.model.geom(g).name or "").startswith(("robot0_", "gripper0_"))]
    tips = {g for g in range(env.model.ngeom)
            if (env.model.geom(g).name or "").startswith(
                ("gripper0_right_finger1_", "gripper0_right_finger2_"))
            and (env.model.geom_contype[g] or env.model.geom_conaffinity[g])}
    robot = SimpleNamespace(robot_model=SimpleNamespace(contact_geoms=owned))
    env._backend = SimpleNamespace(sim=sim, robots=[robot], action_dim=7,
                                   vif_fingertip_geom_ids=tips)
    env._obj_body_ids = env.objects
    env._motion_ready_arm_q = env.data.qpos[env.arm_q].copy()
    limits = np.array([87., 87., 87., 87., 12., 12., 12.])
    controller = OperationalSpaceController(sim, ref_name="gripper0_right_grip_site",
        joint_indexes={"joints": env.arm_jids, "qpos": env.arm_q, "qvel": env.arm_v},
        actuator_range=(-limits, limits), kp=300, input_ref_frame="world",
        lite_physics=False, uncouple_pos_ori=False, naming_prefix="robot0_", part_name="right")
    controller.reset_goal(goal_update_mode="achieved")
    robot.part_controllers = {"right": controller}
    env.controller = controller
    env._osc_translation_output_max = controller.output_max[:3].copy()
    env._orientation_output_max = controller.output_max[3:6].copy()
    public = env._motion_setpoint = PlannedSetpoint(env)
    public.ik = IKSolver(env)
    solved = public.ik.solve(public.pos, public.rot, seed=env._motion_ready_arm_q,
        collision=False, self_collision=True, converged_posture=True)
    public.posture_q = solved.q.copy()
    public._posture_previous_valid_q = solved.q.copy()
    env.pos, env.rot = public.pos.copy(), public.rot.copy()


def torque(env):
    env.controller.update(force=True)
    return np.asarray(env.controller.run_controller())
