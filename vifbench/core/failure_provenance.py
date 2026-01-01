"""Detached JSON details for physical refusals crossing reporting boundaries."""
from collections.abc import Mapping
import math


_FIELDS = (
    'diagnostics', 'failure_stage', 'failure_channel',
    'native_contact_depth_m', 'native_contact_depth_complete',
    'native_union_contact_depth_m', 'geometric_contact_depth_m',
    'conservative_contact_depth_m', 'geometry_complete',
    'native_contact_depth_source', 'native_contact_depth_phases',
    'contact_depth_phase', 'native_observed_steps',
    'contact_depth_observed_substeps', 'contact_depth_observation_phase_counts',
)


def _detached(value, active, depth=0):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if depth > 32:
        return {'serialization_depth_limit': type(value).__name__}
    identity = id(value)
    if identity in active:
        return {'serialization_cycle': type(value).__name__}
    active.add(identity)
    try:
        if isinstance(value, Mapping):
            return {str(k): _detached(v, active, depth+1) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [_detached(v, active, depth+1) for v in value]
        convert = getattr(value, 'tolist', None)
        if callable(convert):
            return _detached(convert(), active, depth+1)
        return repr(value)
    except Exception as error:
        return {'serialization_error': type(error).__name__, 'value_type': type(value).__name__}
    finally:
        active.remove(identity)


def failure_provenance(error: BaseException) -> dict | None:
    """Keep explicit unavailable values and unwrap typed error causes.

    Existing failure type/message fields remain the caller's responsibility.
    Plain exceptions without structured details add no new payload. Wrappers
    such as the policy runner's invalid-action error retain their original
    physical cause instead of flattening its observations into a string.
    """
    visited = set()
    chain = []
    observations = []
    current = error
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        chain.append(type(current).__name__)
        values = {}
        for name in _FIELDS:
            try:
                values[name] = getattr(current, name)
            except AttributeError:
                pass
            except Exception as invalid:
                values[name] = {'observation_read_error': type(invalid).__name__}
        if values:
            observations.append(dict(error_type=type(current).__name__, message=str(current),
                exception_chain=list(chain), **_detached(values, set())))
        current = (current.__cause__ if current.__cause__ is not None else
                   None if current.__suppress_context__ else current.__context__)
    if not observations:
        return None
    result = observations[0]
    if len(observations) > 1:
        result['causes'] = observations[1:]
    return result
