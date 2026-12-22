"""Circling turns are counted locally, stone by stone.

Each stone has a disk of radius DISK_RADIUS_M. While the pen is inside it, its signed angle
round the stone accumulates for that visit, and each full 360 degrees in a visit is one turn
in that direction. Crossings, the shape of the tour and where a loop starts play no part. This
reverses the "no distance thresholds" for circling: a loop drawn outside the disk does not
count. The judge and the lights both run this class, so they cannot disagree.
"""
import numpy as np

# Larger than the oracle's loops with their drift, and no more than half the closest
# two stones can be (the generator refuses any layout closer than twice this).
DISK_RADIUS_M=.075


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


class TurnCounter:
    def __init__(self, centers, radius=DISK_RADIUS_M):
        self.centers = {i: np.asarray(c, float) for i, c in centers.items()}
        self.radius = float(radius)
        self.counts = {i: {1: 0, -1: 0} for i in self.centers}
        self.turns = []  # (sample index, identity, sign), in time order
        self._visit = {}
        self._sample_index = 0

    def push(self, point, *, time=None):
        time = float(self._sample_index if time is None else time)
        index = self._sample_index
        self._sample_index += 1
        p = np.asarray(point, float)[:2]
        events = []
        for identity, center in self.centers.items():
            relative = p-center
            if float(relative @ relative) > self.radius*self.radius:
                self._visit.pop(identity, None)
                continue
            visit = self._visit.get(identity)
            if visit is None:
                self._visit[identity] = dict(last=relative, angle=0., turned={1: 0, -1: 0})
                continue
            a = visit['last']
            visit['angle'] += float(np.arctan2(a[0]*relative[1]-a[1]*relative[0], a @ relative))
            visit['last'] = relative
            for sign in (1, -1):
                while sign*visit['angle'] >= 2*np.pi*(visit['turned'][sign]+1)-1e-9:
                    visit['turned'][sign] += 1
                    self.counts[identity][sign] += 1
                    self.turns.append((index, identity, sign))
                    events.append(dict(point=p.tolist(), turns={identity: sign}, started_at=time,
                                       counts={i: dict(c) for i, c in self.counts.items()}))
        return events

    def credited(self, route):
        from .circling_eval import LOOPS
        return {i: a for i, a in route if LOOPS[a] and
                self.counts[i][int(np.sign(LOOPS[a]))] >= abs(LOOPS[a])}


def count_turns(points, centers, radius=DISK_RADIUS_M):
    state = TurnCounter(centers, radius)
    for q in np.asarray(points, float)[:, :2]:
        state.push(q)
    return state
