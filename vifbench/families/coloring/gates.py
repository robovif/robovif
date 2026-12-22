"""Evaluator counterfactuals over simulator-state snapshots, separate from physics."""
import copy
import numpy as np
from vifbench.envs.tabletop import Trajectory
from .catalog import SHADES,regions
from .evaluator import ColoringEvaluator


def evaluator_state_gate(case,baseline_states):
    """Require real successful terminal snapshots; never invent a physical run.

    These are adversarial *state* counterfactuals, not extra executed rollouts.
    Physical retry/undo/random-action probes are reported separately.
    """
    judge=ColoringEvaluator();rows=[]
    if len(baseline_states)!=3:raise ValueError('one successful state per sibling required')
    for k,(task,baseline) in enumerate(zip(case.tasks,baseline_states)):
        if not judge.score(Trajectory(),baseline,task).success:
            raise ValueError('baseline must be a successful simulator terminal state')
        def check(label,state,expected):
            actual=judge.score(Trajectory(),state,task).success
            rows.append({'sibling':k,'case':label,'expected':expected,'accepted':actual})
        check('correct',baseline,True)
        for j,state in enumerate(baseline_states):
            if j!=k:check('sibling_'+str(j),state,False)
        first=next(iter(task.mission['assignments']))
        wrong=next(s for s in case.test_scene.table['slot_shades'] if s!=task.mission['assignments'][first])
        state=copy.deepcopy(baseline);state['region_shades'][first]=wrong
        check('wrong_shade',state,False)
        # The corrected terminal state must pass regardless of an earlier error.
        state['region_shades'][first]=task.mission['assignments'][first]
        check('corrected_mistake',state,True)
        state=copy.deepcopy(baseline)
        blank=next(r for r in regions(task.mission['picture']) if r not in task.mission['assignments'])
        state['region_shades'][blank]=next(iter(task.mission['assignments'].values()))
        check('extra_region',state,False)
        state=copy.deepcopy(baseline);state['markers']['0']['off_page']=False
        check('marker_on_page',state,False)
        state=copy.deepcopy(baseline);state['markers']['0']['released']=False
        check('marker_held',state,False)
        state=copy.deepcopy(baseline);state['finger_free_seconds']=.499
        check('finger_contact_within_settle',state,False)
        state=copy.deepcopy(baseline);state['settled_seconds']=.499
        check('rest_boundary_below',state,False)
        state=copy.deepcopy(baseline);state['settled_seconds']=.5
        check('rest_boundary_at',state,True)
        state=copy.deepcopy(baseline);state['physics_valid']=False
        check('invalid_physics',state,False)
        rng=np.random.default_rng(203+k)
        for attempt in range(10):
            state=copy.deepcopy(baseline)
            state['region_shades']={r:str(rng.choice(tuple(SHADES))) for r in regions(task.mission['picture'])}
            check('random_state_'+str(attempt),state,False)
    return {'kind':'simulator_terminal_state_counterfactuals','checks':len(rows),
        'false_accepts':sum(r['accepted'] and not r['expected'] for r in rows),
        'false_rejects':sum(not r['accepted'] and r['expected'] for r in rows),'rows':rows}
