"""Explicit contact contracts for clean data and evaluated policy dynamics."""
from enum import Enum
from functools import wraps
import math
import numpy as np
from vifbench.core.oracle import PhysicalActionIncompletableError


class ContactMode(Enum):
    STRICT = "oracle_recording_and_admission"
    POLICY_EVALUATION = "policy_evaluation"

    @property
    def penetration_limit_m(self):
        return .001 if self is ContactMode.STRICT else .020


class PolicyPhysicsError(PhysicalActionIncompletableError):
    """A scored policy failure, including numerical blow-ups, never infrastructure."""
    vif_status = "physics_invalid"


def require_strict_contact(env):
    if getattr(env, 'contact_mode', ContactMode.STRICT) is not ContactMode.STRICT:
        raise ValueError('oracle recording and data admission require ContactMode.STRICT')


def strict_contact(function):
    """Fail closed when an oracle is accidentally handed an evaluation plant."""
    @wraps(function)
    def run(self, env, *args, **kwargs):
        require_strict_contact(env)
        return function(self, env, *args, **kwargs)
    return run


class ContactGuard:
    """Mode is selected before reset and cannot be changed on a live plant."""
    @property
    def contact_mode(self):
        return getattr(self, '_contact_mode', ContactMode.STRICT)

    def configure_contact_mode(self, mode):
        if not isinstance(mode, ContactMode):
            raise TypeError('contact mode must be a ContactMode enum')
        if getattr(self, '_backend', None) is not None or getattr(self, '_native_ready', False):
            raise RuntimeError('select contact mode before resetting the plant')
        self._contact_mode = mode
        self._policy_max_penetration_m = 0.
        self._policy_penetration_complete = True

    @property
    def contact_limit_m(self):
        return self.contact_mode.penetration_limit_m

    def _contact_failure(self, error):
        if self.contact_mode is ContactMode.POLICY_EVALUATION:
            error.vif_status = PolicyPhysicsError.vif_status
        return error

    def _track_policy_penetration(self, depth, *, complete=True):
        self._policy_penetration_complete = getattr(self, "_policy_penetration_complete", True) and complete
        if depth is not None and math.isfinite(depth):
            self._policy_max_penetration_m = max(getattr(self, '_policy_max_penetration_m', 0.), float(depth))

    def _known_policy_depth(self, row, *, data, observer):
        """Missing certification is diagnostic; actual nonfinite data is a fault."""
        values = []
        for observation in row['evaluations']:
            reason = observation.get('reason', '')
            if observation['native_depth_m'] is None and not reason.startswith('unsupported_native_'):
                raise PolicyPhysicsError('native physics produced nonfinite contact observations')
            for name in ('native_known_depth_m', 'geometric_known_depth_m'):
                value = observation.get(name)
                if value is not None:
                    if not math.isfinite(value):
                        raise PolicyPhysicsError('native physics produced nonfinite contact depth')
                    values.append(value)
            # The strict observer coalesces unavailable geometry. Recover the
            # numeric/unsupported distinction only on this exceptional path;
            # never perform a scratch forward that the observer skipped.
            if not observation.get('geometry_complete', True) and not reason.startswith('unsupported_native_'):
                from vifbench.motion.contact_depth import contact_depth
                target = (observer.scratch if observation['evaluation'] == 'fresh_scratch'
                          else getattr(data, '_data', data))
                for contact in target.contact[:int(target.ncon)]:
                    depth = contact_depth(observer.model, target, contact)
                    if not np.isfinite(depth).all():
                        raise PolicyPhysicsError('native physics produced nonfinite contact geometry')
        return max(values, default=0.)

    def _check_policy_physics(self, data):
        if self.contact_mode is not ContactMode.POLICY_EVALUATION:
            return
        data = getattr(data, '_data', data)
        for name in ('qpos', 'qvel', 'qacc', 'act', 'ctrl'):
            if not np.isfinite(getattr(data, name)).all():
                raise PolicyPhysicsError(f'native physics produced nonfinite {name}')
        for name in ('geom_xpos', 'geom_xmat'):
            value = getattr(data, name, None)
            if value is not None and not np.isfinite(value).all():
                raise PolicyPhysicsError(f'native physics produced nonfinite {name}')
        if not math.isfinite(float(data.time)):
            raise PolicyPhysicsError('native physics produced nonfinite time')
        # Deliberately far above the Panda limits (2.61 rad/s). This is a
        # numerical runaway bound, not an oracle motion-quality requirement.
        if np.max(np.abs(data.qvel), initial=0.) > 1000.:
            raise PolicyPhysicsError('native physics produced exploding velocity (>1000 m/s or rad/s)')
        # MuJoCo may reset a divergent state inside mj_step before we see it.
        import mujoco
        for name in ('mjWARN_BADQPOS', 'mjWARN_BADQVEL', 'mjWARN_BADQACC', 'mjWARN_BADCTRL'):
            if data.warning[getattr(mujoco.mjtWarning, name)].number:
                raise PolicyPhysicsError(f'native physics numerical warning: {name}')
