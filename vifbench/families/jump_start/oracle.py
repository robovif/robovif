"""Contact events joined exclusively by the shared motion solver and OSC."""
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.envs.contact_mode import strict_contact
from vifbench.core.oracle import OracleIncompletableError
from vifbench.motion import MotionSolver, MotionPlanningError, KeyPose, capture_payload
from .layout import HOME, DOWN, HANDLE, point, targets, clamp_order


# Root height above the seat point at which the saddle meets the post top.
SADDLE_CONTACT = .0012
# Stopped hover above each clamp before the straight descent.
HOVER = .08


class JumpStartOracle:
    def __init__(self):
        self.solver = MotionSolver(transit_speed=.40, approach_speed=.06, time_stretch=1.15,
                                   projection_refinements=12)

    def move(self, env, keys, payloads=(), *, escape=False):
        print(f'PLAN {env.phase} controls={env.step_count}', flush=True)
        plan = (self.solver.plan_with_initial_escape(env, keys,
                    exclude_geoms=keys[0].exclude_geoms, aux=keys[0].aux, contact=keys[0].contact)
                if escape else self.solver.plan(env, keys, payloads=payloads))
        self.solver.execute(env, plan)
        env._motion_plans.append(plan.diagnostics)
        print(f'EXECUTED {env.phase} controls={env.step_count}', flush=True)

    @staticmethod
    def settle_for_grip(env, clamp, close):
        """Wait for measured tool/cargo motion to settle at a contact event."""
        previous_position, previous_rotation = env._eef_pos().copy(), env._eef_matrix().copy()
        good = 0
        body = env._obj_body_ids[str(clamp)]
        joint = int(env.model.body_jntadr[body])
        velocity = int(env.model.jnt_dofadr[joint])
        for _ in range(120):
            env.step({'osc': [0., 0., 0., 0., 0., 0., 1. if close else -1.]})
            position, rotation = env._eef_pos().copy(), env._eef_matrix().copy()
            displacement = np.linalg.norm(position-previous_position)
            angle = Rotation.from_matrix(rotation @ previous_rotation.T).magnitude()
            speed = env.data.qvel[velocity:velocity+6]
            quiet = (displacement <= .000075 and angle <= .0005
                     and np.linalg.norm(speed[:3]) <= .003
                     and np.linalg.norm(speed[3:]) <= .03)
            good = good+1 if quiet else 0
            if good >= 2:
                return
            previous_position, previous_rotation = position, rotation
        raise OracleIncompletableError(f'clamp {clamp}: contact-event settling did not converge')

    @staticmethod
    def grip(env, clamp, close, *, settled=True):
        good = 0
        for _ in range(80):
            env.step({'osc': [0., 0., 0., 0., 0., 0., 1. if close else -1.]})
            contacts = env._contact_sides(str(clamp))
            if close:
                jaw_dofs = [int(env.model.joint(f'jaw{clamp}_{s}').dofadr[0]) for s in (-1,1)]
                finger_dofs = env.model.jnt_dofadr[env._native_finger_joints]
                complete = len(contacts) == 2
                if settled:
                    complete = (complete
                        and np.max(abs(env._native_finger_goal-env._native_tool.closed_positions)) < 1e-6
                        and np.max(abs(env.data.qvel[finger_dofs])) < .003
                        and np.max(abs(env.data.qvel[jaw_dofs])) < .1)
            else:
                complete = not contacts and min(abs(env.data.qpos[env._native_finger_qids])) >= .039
            good = good+1 if complete else 0
            if good >= 2:
                return
        raise OracleIncompletableError(f'clamp {clamp}: physical grip event failed, close={close}')

    @staticmethod
    def settle_arm(env):
        """Let the arm stop before the final window, so that window records no last post."""
        position, rotation = env._eef_pos().copy(), env._eef_matrix().copy()
        good = 0
        for _ in range(120):
            env.step({'osc': [0., 0., 0., 0., 0., 0., -1.]})
            previous_position, previous_rotation = position, rotation
            position, rotation = env._eef_pos().copy(), env._eef_matrix().copy()
            quiet = (np.linalg.norm(position-previous_position) <= 5e-7
                     and Rotation.from_matrix(rotation @ previous_rotation.T).magnitude() <= 5e-6)
            good = good+1 if quiet else 0
            if good >= 5:
                return
        raise OracleIncompletableError('arm did not settle at home')

    @staticmethod
    def wait_until_settled(env, samples=300):
        """Hold the released endpoint until every clamp has rested for the judge's 0.5 s plus margin."""
        rows = env.trajectory.tool_extra['jump_start_physics']
        for _ in range(120):
            if len(rows) >= samples and all(row['at_rest'] and not row['held'] for row in rows[-samples:]):
                return
            env.step({'osc': [0., 0., 0., 0., 0., 0., -1.]})
        raise OracleIncompletableError('released clamps did not come to rest')

    @strict_contact
    def run(self, env, task):
        mission = task.mission if hasattr(task, 'mission') else task
        flat, donor = mission['flat'], mission['donor']
        # one start from home, then directly from clamp to clamp. The
        # stopped hover above each clamp is what keeps grasps alike across orders.
        departure = []
        for clamp, target in zip(clamp_order(flat, donor), targets(flat, donor)):
            body = env._obj_body_ids[str(clamp)]
            pickup = env.data.xpos[body].copy()+[0, 0, HANDLE]
            yaw = env.config['clamp_yaw'][clamp]
            rotation = Rotation.from_euler('z', yaw).as_matrix() @ DOWN
            selected = tuple(env._native_object_geoms[str(clamp)])
            env.phase = 'approach'
            self.move(env, departure+[
                KeyPose(pickup+[0, 0, HOVER], rotation=rotation, stop=True, aux=-1.),
                KeyPose(pickup, rotation=rotation, stop=True, approach='line', aux=-1.,
                        exclude_geoms=selected, contact=True)])
            self.settle_for_grip(env, clamp, False)
            self.grip(env, clamp, True, settled=False)
            # Jaw opening raises the handles relative to the feet. Let the
            # free clamp clear its cradle while the squeeze finishes, rather
            # than forcing that motion against a fixed floor.
            cradle = tuple(g for g in range(env.model.ngeom)
                            if env.model.geom(g).name.startswith(f'rack{clamp}_'))
            source_contacts = selected+cradle+(env.model.geom('table_collision').id,)
            env.phase = 'grasp'
            lift_payload = capture_payload(env,str(clamp))
            self.move(env,[KeyPose(env._eef_pos()+[0,0,.025],rotation=env._eef_matrix(),
                                  stop=True,approach='line',aux=1.,exclude_geoms=source_contacts,contact=True)],
                      [lift_payload])
            self.grip(env,clamp,True)
            payload = capture_payload(env, str(clamp))
            # Retain the physical squeeze orientation. Independent pixels must
            # still establish whether retained pose reveals event order.
            seat_rotation = rotation
            destination = (point(env.config, *target)+[0., 0., SADDLE_CONTACT]
                           -seat_rotation @ payload.tool_to_body_position)
            # Only actual cradle support and the destination post/lid use
            # contact clearance. All native contacts retain the 1 mm cap.
            receiver = tuple(g for g in range(env.model.ngeom)
                             if env.model.geom(g).name.startswith(f'car{target[0]}_'))
            env.phase = 'carry'
            errors = []
            for lift, hover in ((.13, .10), (.11, .08), (.095, .065)):
                before = float(env.data.time)
                try:
                    self.move(env, [KeyPose(pickup+[0, 0, lift], rotation=rotation, aux=1.,
                                            exclude_geoms=source_contacts, contact=True),
                                    KeyPose(destination+[0, 0, hover], rotation=seat_rotation, aux=1.),
                                    KeyPose(destination, rotation=seat_rotation, stop=True, approach='line', aux=1.,
                                            exclude_geoms=receiver)], [payload], escape=True)
                    break
                except MotionPlanningError as error:
                    # Planning alternatives never discard an executed prefix.
                    if float(env.data.time) != before or env._native_fault is not None:
                        raise
                    errors.append(str(error))
            else:
                raise OracleIncompletableError(f'clamp {clamp}: no verified carry: {errors}')
            self.settle_for_grip(env, clamp, True)
            self.grip(env, clamp, False)
            departure = [KeyPose(destination+[0, 0, .09], rotation=seat_rotation, aux=-1.,
                                  exclude_geoms=selected, contact=True)]
        env.phase = 'retreat'
        self.move(env, departure+[KeyPose(HOME, rotation=DOWN, stop=True, aux=-1.)])
        self.settle_arm(env)
        # Media keyframes are 1 s apart. A full second of stillness guarantees one before the
        # window opens, so no window frame is predicted from the arm's last motion.
        for _ in range(20):
            env.step({'osc': [0., 0., 0., 0., 0., 0., -1.]})
        env.phase = 'final'
        # Reserve a complete two-second released endpoint window for the
        # prespecified shortcut test. No attachment or object pose is changed.
        for _ in range(41):
            env.step({'osc': [0., 0., 0., 0., 0., 0., -1.]})
        self.wait_until_settled(env)
        return env.trajectory


def oracle_rollout(env, task):
    return JumpStartOracle().run(env, task)
