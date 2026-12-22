"""Cargo oracle as task-event key poses for the shared mink/TOPP-RA solver."""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.core.oracle import OracleIncompletableError
from vifbench.core.test_case import Task
from vifbench.envs.contact_mode import strict_contact
from vifbench.envs.robot import TABLE_TOP_Z
from vifbench.motion import MotionSolver, MotionPlanningError
from . import design as d
from .environment import PARK, down


class CargoMotionSolver(MotionSolver):
    """Keep transit brisk and reduce speed only near the actual task stop."""
    @staticmethod
    def _timing_grid(ss: np.ndarray) -> np.ndarray:
        # The reviewed an earlier revision sparse-build grid policy is family-local;
        # every exact required knot and the shared planner guards remain.
        intervals = [np.linspace(a, b, 15) for a, b in zip(ss[:-1], ss[1:])]
        if np.any(np.diff(ss) <= 1e-10):
            raise MotionPlanningError("joint spline timing knots are numerically ill-conditioned")
        proposals = np.concatenate([np.linspace(0., 1., max(101, 20 * len(ss))), *intervals])
        tolerance = min(1e-5, float(np.min(np.diff(ss))) / 100.)
        extra = []
        for value in np.sort(proposals):
            if np.min(np.abs(ss-value)) > tolerance and (not extra or value-extra[-1] > tolerance):
                extra.append(value)
        return np.sort(np.r_[ss, extra])

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._approach_goal = None

    def plan(self, env, key_poses, **kwargs):
        self._approach_goal = key_poses[-1].position if key_poses[-1].approach == 'line' else None
        return super().plan(env, key_poses, **kwargs)

    def approach_speed_limit(self, position):
        if self._approach_goal is None:
            return self.approach_speed
        distance = float(np.linalg.norm(position-self._approach_goal))
        return min(self.approach_speed, .045+3.*max(0., distance-.012))


class TrainCargoOracle:
    def __init__(self):
        self.solver = None

    def _solver(self):
        if self.solver is None:
            self.solver = CargoMotionSolver(transit_speed=.60, approach_speed=.12,
                velocity_scale=.80, acceleration_scale=.55, time_stretch=1.,
                transit_speed_ceiling=.65, projection_refinements=12)
        return self.solver

    def _plan(self, env, keys, *, escape=False):
        self._solver()
        env.phase = "transit"
        plan = (self.solver.plan_with_initial_escape(env,keys) if escape
                else self.solver.plan(env,keys))
        env._line_goal=np.asarray(keys[-1].position) if keys[-1].approach=="line" else None
        self.solver.execute(env,plan)
        return plan

    @staticmethod
    def _tool(env, grip):
        if env.phase not in ("final","budget_hold"):
            env.phase = "grasp" if grip>0 else "release"
        env.step({"osc":[0.,0.,0.,0.,0.,0.,float(grip)]})

    def _grip(self, env, pid, close):
        """Bounded event execution, ending on measured contact or finger clearance."""
        consecutive=0
        for tick in range(16):
            self._tool(env,1. if close else -1.)
            if close:
                complete=len(env._contact_sides(pid))==2
            else:
                complete=(not env._contact_sides(pid)
                          and min(abs(env.data.qpos[env.finger_q]))>.024)
            consecutive=consecutive+1 if complete else 0
            if consecutive>=2:
                env.events.append(dict(event="grasp" if close else "release",crate=pid,
                                       step=env.step_count,ticks=tick+1))
                return
        raise OracleIncompletableError(f"{pid}: physical {'grasp' if close else 'release'} did not complete")

    @strict_contact
    def run(self, env, task):
        from vifbench.motion import KeyPose
        mission=task.mission if isinstance(task,Task) else task
        d.validate(mission["parameters"])
        env.training_exclusions=isinstance(task,Task) and task.instruction_spec.get("split")=="train"
        rows=d.placements(mission["parameters"],env.scene.table["build_frame"]["origin"])
        departure=[]
        for row in rows:
            pid=row["id"]
            body=env.objects[pid]
            Rbody=env.data.xmat[body].reshape(3,3).copy()
            yaw=math.atan2(Rbody[1,0],Rbody[0,0])
            source=env.data.xpos[body].copy()+[0,0,.026]
            from vifbench.motion import KeyPose, MotionSolver, MotionPlanningError
            self._solver()
            failures=[]
            for direction in (1,-1):
                rot=down(yaw+direction*math.pi/2)
                keys=departure+[KeyPose(source+[0,0,.045],rotation=rot,aux=-1.),
                                KeyPose(source,rotation=rot,stop=True,approach="line",aux=-1.,
                                        exclude_geoms=tuple(env._native_object_geoms[pid]),contact=True)]
                try:
                    plan=self.solver.plan(env,keys)
                    break
                except MotionPlanningError as error:
                    failures.append(str(error))
            else:
                raise OracleIncompletableError(f"{pid}: no verified side grasp: {failures}")
            env.phase="transit"
            env._line_goal=source.copy()
            self.solver.execute(env,plan)
            self._grip(env,pid,True)
            if len(env._contact_sides(pid))!=2:
                raise OracleIncompletableError(f"{pid}: lost bilateral support")
            # Use the actual rigid grasp transform, never an attachment.
            offset=env.eef_rot.T@(env.data.xpos[body]-env.eef_pos)
            relrot=env.eef_rot.T@env.data.xmat[body].reshape(3,3)
            destrot=relrot.T
            target=np.asarray(row["xyz"])+[0,0,TABLE_TOP_Z+.0020]
            destination=target-destrot@offset
            heading=destination-env.eef_pos
            heading[2]=0.
            heading*=min(1.,.025/max(float(np.linalg.norm(heading)),1e-9))
            lift=env.eef_pos+heading+[0,0,.040]
            support=row["supports"][0]
            assembly_names=(support, "coupler"+support[-1], "coupler"+str(int(support[-1])+1)) if support.startswith("car") else ()
            support_geoms=(tuple(env._native_object_geoms[support]) if support in env.objects
                           else tuple(g for g in range(env.model.ngeom)
                                      if any((env.model.geom(g).name or "").startswith("fixture_"+name) for name in assembly_names)
                                      and (env.model.geom_contype[g] or env.model.geom_conaffinity[g])))
            failures=[]
            # Retain the original higher vertical route when the short diagonal
            # departure has no verified IK. No action is executed until a full
            # route passes the existing payload, scene and public-path checks.
            for departure_point, clearance in ((lift,.045), (env.eef_pos+[0,0,.065],.065)):
                keys=[KeyPose(departure_point,rotation=env.eef_rot,aux=1.,
                              exclude_geoms=tuple(env._native_object_geoms[pid])+(env.model.geom("table_collision").id,),contact=True),
                      KeyPose(destination+[0,0,clearance],rotation=destrot,aux=1.),
                      KeyPose(destination,rotation=destrot,stop=True,approach="line",aux=1.,exclude_geoms=support_geoms)]
                try:
                    plan=self.solver.plan(env,keys)
                    break
                except MotionPlanningError as exc:
                    failures.append(str(exc))
            else:
                raise OracleIncompletableError(f'{pid}: no verified carry route: {failures}')
            env.phase='transit'
            env._line_goal=destination.copy()
            self.solver.execute(env,plan)
            if len(env._contact_sides(pid))!=2:
                raise OracleIncompletableError(f"{pid}: payload lost during carry")
            self._grip(env,pid,False)
            # Keep this clearance key inside the next task-event trajectory.
            departure=[KeyPose(env.eef_pos+[0,0,.040],rotation=env.eef_rot,aux=-1.,
                               exclude_geoms=tuple(env._native_object_geoms[pid]),contact=True)]
            env.events.append(dict(event="released",crate=pid,step=env.step_count))
        self._plan(env,departure+[KeyPose(PARK,rotation=down(),stop=True,aux=-1.)])
        # This is the evaluator's only fixed settling interval.
        env.phase="final"
        for _ in range(10): self._tool(env,-1.)
        env.execution_steps=env.step_count
        if env.step_budget is not None:
            if env.step_count>env.step_budget:
                raise OracleIncompletableError("cargo exceeded fixed mission-type budget")
            env.phase="budget_hold"
            while env.step_count<env.step_budget:
                self._tool(env,-1.)
        if env.training_exclusions:
            from .split import assert_training_rollout
            assert_training_rollout(env.frames)
        return env.trajectory


def oracle_rollout(env,task):
    return TrainCargoOracle().run(env,task)
