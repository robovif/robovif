"""Releasing means holding nothing at the end, in every family.

The final settle is judged as no finger contact with any movable object, whatever
the finger opening. An empty closed hand holds nothing and is released.
"""
import math

RELEASE_SETTLE_SECONDS = .5


def released_for_settle(finger_free_seconds) -> bool:
    """True when no finger touched a movable object through the final settle."""
    return (isinstance(finger_free_seconds, (float, int)) and math.isfinite(finger_free_seconds)
            and finger_free_seconds >= RELEASE_SETTLE_SECONDS - 1e-8)
