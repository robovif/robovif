"""Fixed-end homotopy; no circle fits, progress labels or shape matching."""
import numpy as np
from .path import R_INNER
from .topology import crossing_word, minimum_segment_radius


def cut_system_valid(centers):
    """Disjoint upward rays must miss every other closed stone collar."""
    for i, c in centers.items():
        c = np.asarray(c, float)
        for j, q in centers.items():
            if i == j:
                continue
            q = np.asarray(q, float)
            distance = abs(q[0]-c[0]) if q[1] >= c[1] else np.linalg.norm(q-c)
            if distance <= R_INNER:
                return False
    return True


def credited_route_stones(found, route):
    """Route has no lasting per-stone lights: the final picture hides its path."""
    return {}


def evaluate_route_path(points, centers, word):
    """Exact reduced cut word of the polygonal simulator path.

    Segment/disk distances catch contact between samples. The lifted angle
    around each stone rejects completed turns even when opposing turns cancel
    in the reduced word. Arbitrary small backtracking and cut-line wiggles
    remain neutral. Native grasp, release and quiet seating are checked outside.
    """
    from .holders import ROUTE_START_HOLDER as START, ROUTE_END_HOLDER as END
    try:
        p = np.asarray(points, float)
        word = tuple(tuple(x) for x in word)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
            return False, {'reason': 'malformed path'}
        if not cut_system_valid(centers):
            return False, {'reason': 'invalid cut system'}
        if (len({i for i, _ in word}) != len(word)
                or any(i not in centers or type(sign) is not int or sign != -1 for i, sign in word)):
            return False, {'reason': 'invalid side word'}
        if np.linalg.norm(p[0, :2]-START) > .008+1e-9 or np.linalg.norm(p[-1, :2]-END) > .008+1e-9:
            return False, {'reason': 'wrong holder endpoint'}
        for i, c in centers.items():
            rel = p[:, :2]-np.asarray(c)
            if minimum_segment_radius(p[:, :2], np.asarray(c)).min() <= R_INNER:
                return False, {'reason': 'stone intersection', 'identity': i}
            increments = np.arctan2(rel[:-1, 0]*rel[1:, 1]-rel[:-1, 1]*rel[1:, 0],
                                    np.sum(rel[:-1]*rel[1:], axis=1))
            lifted = np.r_[0., np.cumsum(increments)]
            if np.ptp(lifted) >= 2*np.pi-1e-6:
                return False, {'reason': 'loop around stone', 'identity': i}
        found = tuple(crossing_word(p[:, :2], centers))
        return found == word, {'reason': 'ok' if found == word else 'wrong topology',
                               'extracted': found, 'expected': word}
    except (TypeError, ValueError, IndexError, KeyError):
        return False, {'reason': 'malformed'}


def evaluate_route_rollout(points, centers, word):
    """All samples from the initial source seat through the final seat count."""
    return evaluate_route_path(points, centers, word)
