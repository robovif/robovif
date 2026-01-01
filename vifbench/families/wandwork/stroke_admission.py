"""Expert-only admission of projected crossings, after every join and solve.

This does not change the task judge. Detect geometric sub-loops, including
zero-winding curls which a reduced cut word necessarily cannot see.
"""
import numpy as np
from .loop_lights import cross
from .stroke_index import closed_subloops, near_empty_curls
SMALL_CURL_M = 2*np.pi*.050  # the circumference of the smallest loop an expert draws
LIFTOFF_RADIUS_M = .045      # withdrawing up the tilted socket, then turning for the first stone
LIFTOFF_LENGTH_M = .060
INVISIBLE_LOOP_M = .012      # under two 7 mm stars: where the preparation joins the stroke, nothing a viewer can see


def _at_liftoff(point):
    from .path import HOLDER
    return np.linalg.norm(np.asarray(point)[:2]-HOLDER) < LIFTOFF_RADIUS_M


def small_curl(loop):
    """An empty closed sub-loop a viewer would call a curl; the hook at lift-off is not part of the stroke."""
    if loop['winding'] or not INVISIBLE_LOOP_M <= loop['length_m'] < SMALL_CURL_M:
        return False
    return not (loop['length_m'] < LIFTOFF_LENGTH_M and _at_liftoff(loop['point']))


def _closure_samples(distance,spacing=.002):
    """Indices about 2 mm apart: enough for closures, far cheaper on dense curves."""
    bins=np.floor(np.asarray(distance)/spacing).astype(int)
    keep=np.r_[True,bins[1:]!=bins[:-1]];keep[-1]=True
    return np.flatnonzero(keep)


def admit_stroke(points, centers, route, mission_type, *, tracking_margin_m=.008,return_tracking_margin_m=None):
    """No small curl: a closed sub-loop smaller than a loop that circles no stone.

    Route strokes have no self-crossing at all. The judge reads none of this.
    """
    from .circling_eval import LOOPS
    expected = {} if mission_type == 'route' else {i: LOOPS[a] for i,a in route}
    loops = list(closed_subloops(points, centers))
    if mission_type == 'route':
        invalid = loops
    else:
        # Connectors may cross anything; the one thing a viewer objects to is a small curl.
        invalid = [loop for loop in loops if small_curl(loop)]
    sequence=[];wanted=[];last_closure_distance=0.
    if mission_type!='route':
        from .circling_eval import turn_events
        distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(np.asarray(points)[:,:2],axis=0),axis=1))]
        events=turn_events(points,centers,tuple(map(tuple,route)))
        sequence=[(identity,sign) for _,identity,sign in events]
        last_closure_distance=float(distance[events[-1][0]]) if events else 0.
        wanted=[(i,int(np.sign(LOOPS[a]))) for i,a in route for _ in range(abs(LOOPS[a]))]
    near=([curl for curl in near_empty_curls(points,centers,margin=tracking_margin_m) if not _at_liftoff(curl['point'])]
          if tracking_margin_m>0 and mission_type!='route' and not invalid and sequence==wanted else [])
    if (return_tracking_margin_m is not None and wanted and not invalid and not near and sequence==wanted):
        near=list(near_empty_curls(points,centers,margin=return_tracking_margin_m,
                                  minimum_distance_m=last_closure_distance+.060))
    return dict(success=not invalid and sequence==wanted and not near, crossings=len(loops),
                empty_curls=sum(not loop['winding'] for loop in loops),
                near_empty_curls=near,
                closure_order=sequence,expected_closure_order=wanted,
                invalid_subloops=invalid, scope='final projected expert stroke; no evaluator change')
