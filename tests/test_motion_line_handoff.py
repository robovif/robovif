"""A numerical copy of a line boundary must not stop a real planned press."""
import json
from pathlib import Path
import numpy as np
import pytest

from vifbench.motion import IKSolver, KeyPose, MotionSolver


@pytest.mark.parametrize('preview,buffer',[
    (.06,.06-.04),(.06,.02),(.06,.02+5e-11),(.06,.02-5e-11),
    (.057,.017),(.04,0.),(.009,0.),(0.,0.),
    (.06,1e-12),(.06,.06-1e-12),(.06,.06)])
def test_metric_line_nodes_keep_exact_anchors_and_dense_spacing(preview,buffer):
    values=MotionSolver._line_distances(preview,buffer)
    assert values[0]==0. and values[-1]==preview
    assert np.count_nonzero(values==buffer)==1
    assert np.all(np.diff(values)>0.)
    assert np.max(np.diff(values),initial=0.)<=.002+2e-15
    if abs(buffer-.02)<=1e-10:
        # There is one required 20 mm physical handoff, not two IK targets
        # whose Cartesian separation is merely floating-point roundoff.
        assert np.count_nonzero(np.abs(values-buffer)<=1e-10)==1


@pytest.mark.parametrize('preview,buffer',[(float('nan'),0.),(.06,float('inf')),(-.01,0.),(.06,-.001),(.06,.061),(.061,.02)])
def test_invalid_line_metric_anchors_are_rejected(preview,buffer):
    with pytest.raises(ValueError,match='metric anchors'):
        MotionSolver._line_distances(preview,buffer)


@pytest.mark.parametrize('task',[0,2])
def test_real_planned_press_keeps_moving_at_locked_line_handoff(monkeypatch,task):
    from vifbench.envs.robot import RobotTabletopEnv
    from vifbench.families.touch_in_order import generate_test_case
    import toppra.algorithm as algorithm

    fixture=json.loads((Path(__file__).parent/'data/motion_line_handoff.json').read_text())
    sample=next(row for row in fixture['cases'] if row['task']==task)
    monkeypatch.setenv('VIF_TOUCH_SPLIT',sample['split'])
    case=generate_test_case(sample['seed'],sample['cell'])
    assert case.uid==sample['case_uid']
    env=RobotTabletopEnv(seed=int(case.test_scene.seed),motion_solver=True)
    env.lazy_policy_frames=True
    captured={}
    original_compute=algorithm.TOPPRA.compute_trajectory
    def compute(self,*args,**kwargs):
        result=original_compute(self,*args,**kwargs)
        captured.update(algorithm=self,trajectory=result)
        return result
    monkeypatch.setattr(algorithm.TOPPRA,'compute_trajectory',compute)
    try:
        env.reset(case.test_scene)
        model=env._backend.sim.model
        geoms=tuple(g for g,part in env._backend.vif_part_geom_ids.items()
                    if part==sample['part_id'] and (model.geom_contype[g] or model.geom_conaffinity[g]))
        assert geoms
        solver=MotionSolver()
        original_constraint=solver._approach_velocity_constraint
        def constraint(ik,path,ss,locked):
            captured.update(path=path,ss=np.asarray(ss).copy(),locked=list(locked))
            return original_constraint(ik,path,ss,locked)
        monkeypatch.setattr(solver,'_approach_velocity_constraint',constraint)
        keys=[KeyPose(sample['key_poses'][0]['position'],rotation=env._tool_target_matrix),
              KeyPose(sample['key_poses'][1]['position'],rotation=env._tool_target_matrix,
                      stop=True,approach='line',exclude_geoms=geoms,contact=True)]
        # This runs the full IK/public-inverse, joint, scene/self collision,
        # straight-line and TOPPRA checks. It does not execute a physical press.
        plan=solver.plan(env,keys)
        assert plan.diagnostics['stop_sample_indices']==[len(plan.samples)-1]
        edge=next(i for i,value in enumerate(captured['locked']) if value)
        entry=float(captured['ss'][edge]);timing=captured['algorithm'].problem_data
        index=int(np.argmin(np.abs(timing.gridpoints-entry)))
        assert abs(timing.gridpoints[index]-entry)<1e-12
        stretch=len(plan.samples)*env.dt/captured['trajectory'].duration
        q=captured['path'](entry);dq=captured['path'](entry,1)*timing.sd_vec[index]/stretch
        speed=float(np.linalg.norm(IKSolver(env).tool_velocity(q,dq)))
        # One frozen failure was 0.00014 m/s here. The assertion observes the
        # checked trajectory; it does not impose a production speed floor.
        assert .02<speed<=solver.approach_speed+1e-6,speed
    finally:
        env.close()
