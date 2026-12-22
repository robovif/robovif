"""Final result, with physical release and a final half-second rest."""
from vifbench.core.progress import report_progress
from vifbench.core.release import released_for_settle
from dataclasses import dataclass,field
from typing import Any
import math
from vifbench.core.test_case import Task
from .catalog import regions

@dataclass
class Evaluation:
    success: bool
    score: float
    factor_metrics: dict[str,float]=field(default_factory=dict)
    violations: dict[str,int]=field(default_factory=dict)
    notes: str=''
    progress: float | None = None
    @property
    def metrics(self):
        return self.factor_metrics

class ColoringEvaluator:
    @report_progress("coloring")
    def score(self, trajectory, final_state_or_task, task=None):
        if task is None:
            task=final_state_or_task
            states=trajectory.tool_extra.get('coloring_states',[])
            state=states[-1] if states else {}
        else:
            state=final_state_or_task
        mission=task.mission if isinstance(task,Task) else task
        expected={r:mission['assignments'].get(r) for r in regions(mission['picture'])}
        observed=state.get('region_shades',{})
        matched=sum(observed.get(r)==s for r,s in expected.items())
        complete=set(observed)==set(expected) and matched==len(expected)
        # These flags are measured by the environment from actual bodies/contact,
        # not read from the fill-event log or from an oracle completion flag.
        markers=state.get('markers',{})
        release=(released_for_settle(state.get('finger_free_seconds'))
                 and set(markers)=={str(i) for i in range(8)} and all(v.get('released') is True and v.get('off_page') is True for v in markers.values()))
        settled=state.get('settled_seconds',0.)
        still=isinstance(settled,(float,int)) and math.isfinite(settled) and settled>=.5-1e-8
        valid=state.get('physics_valid') is True
        success=bool(complete and release and still and valid)
        return Evaluation(success, float(success),
            {'regions_correct':float(matched),'released':float(release),'settled':float(still)},
            {'wrong_final_result':int(not complete),'unreleased_or_on_page':int(not release),'unsettled':int(not still),'invalid_physics':int(not valid)})
