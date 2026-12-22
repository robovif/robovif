"""Conservative cached and fresh contact geometry without live-data writes."""
from __future__ import annotations

import math
import numpy as np

from vifbench.motion.contact_depth import GeometryMemo, contact_depth, box_gap_lower_bounds, contact_fields, memo_safe
from vifbench.motion.contact_observer import (
    _callback_getters,
    _model_kinematics_bytes,
    _model_kinematics_matches,
    _orig_mj_forward,
)


class ConstructionDepthObserver:
    """Own a scratch state for checking post-integration endpoint geometry.

    MuJoCo's raw step advances qpos while retaining the preceding collision
    evaluation. Cached contacts are checked against their cached geom poses.
    A separate scratch forward checks the advanced state with its new contacts.
    Neither check forwards or writes live data.
    """
    def __init__(self,model):
        import mujoco
        self.model=getattr(model,'_model',model)
        self.plugins=bool(getattr(self.model,'nplugin',0))
        self.scratch=None if self.plugins else mujoco.MjData(self.model)
        self.state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self.state=np.empty(mujoco.mj_stateSize(self.model,self.state_spec))
        self.memo=GeometryMemo(self.model)
        self._box_type=int(mujoco.mjtGeom.mjGEOM_BOX)
        self._last_fresh_state=None
        self._last_fresh_model=None
        _orig_mj_forward()

    def observe(self,data,*,fresh=False):
        import mujoco
        data=getattr(data,'_data',data)
        if data.model is not self.model:raise ValueError('contact observer requires its original model')
        def unavailable(reason='nonfinite_physics_state'):
            return dict(native_depth_m=None,geometric_depth_m=None,depth_m=None,
                native_known_depth_m=None,geometric_known_depth_m=None,
                geometry_complete=False,checked_contacts=0,unchecked_contacts=0,
                evaluation='fresh_scratch' if fresh else 'cached',native_time=float(data.time),
                reason=reason)
        if not all(np.isfinite(getattr(data,name)).all() for name in ('qpos','qvel','act')):
            return unavailable()
        if fresh:
            # A forward can call process-global user callbacks or plugins.
            # Their external state is outside mjSTATE_INTEGRATION; refuse
            # unsupported instrumentation before invoking any callback.
            if self.plugins:return unavailable('unsupported_native_plugin')
            if any(getter() is not None for getter in _callback_getters()):
                return unavailable('unsupported_native_callback')
            mujoco.mj_getState(self.model,data,self.state,self.state_spec)
            if not np.isfinite(self.state).all():return unavailable()
            if mujoco.mj_forward is _orig_mj_forward():
                if (self._last_fresh_state is not None
                        and memoryview(self.state).cast('B')==self._last_fresh_state
                        and _model_kinematics_matches(self.model,self._last_fresh_model)):
                    pass
                else:
                    mujoco.mj_setState(self.model,self.scratch,self.state,self.state_spec)
                    mujoco.mj_kinematics(self.model,self.scratch)
                    mujoco.mj_comPos(self.model,self.scratch)
                    mujoco.mj_collision(self.model,self.scratch)
                    self._last_fresh_state=self.state.tobytes()
                    self._last_fresh_model=_model_kinematics_bytes(self.model)
            else:
                mujoco.mj_setState(self.model,self.scratch,self.state,self.state_spec)
                mujoco.mj_forward(self.model,self.scratch)
                self._last_fresh_state=None
            data=self.scratch
        ncon=int(data.ncon)
        pure = memo_safe(contact_depth=contact_depth, box_gap_lower_bounds=box_gap_lower_bounds)
        fields = contact_fields(data) if pure else None
        hit = self.memo.lookup(data, fields) if pure else None
        if hit is not None:
            return dict(hit, evaluation='fresh_scratch' if fresh else 'cached', native_time=float(data.time))
        if ncon == 0:
            result=dict(native_depth_m=0.,geometric_depth_m=0.,depth_m=0.,
                native_known_depth_m=0.,geometric_known_depth_m=0.,
                geometry_complete=True,checked_contacts=0,unchecked_contacts=0,
                evaluation='fresh_scratch' if fresh else 'cached',native_time=float(data.time))
            if pure:
                self.memo.store(data, fields, dict(result))
            return result
        contacts = data.contact[:ncon]
        distances = fields[2] if pure else np.asarray(contacts.dist)
        finite = np.isfinite(distances)
        native = max(0., float(np.max(-distances[finite], initial=0.)))
        geometric = 0.
        native_complete = bool(finite.all())
        geometry_complete = True
        checked = unchecked = 0
        # Read MuJoCo's contact arrays in bulk. Encode sorted pairs into a 1D
        # int64 key when geoms are in range so np.unique avoids slow 2D void sorts.
        g1 = fields[0] if pure else np.asarray(contacts.geom1, dtype=np.int64)
        g2 = fields[1] if pure else np.asarray(contacts.geom2, dtype=np.int64)
        lo = np.minimum(g1, g2)
        hi = np.maximum(g1, g2)
        ngeom = self.model.ngeom
        if int(lo.min()) >= 0 and int(hi.max()) < ngeom:
            stride = max(1, ngeom)
            uniq_keys, inverse = np.unique(lo * stride + hi, return_inverse=True)
            inverse = inverse.reshape(-1)
            pairs = np.column_stack((uniq_keys // stride, uniq_keys % stride))
            valid = np.ones(len(pairs), dtype=bool)
        else:
            raw_pairs = np.column_stack((lo, hi))
            pairs, inverse = np.unique(raw_pairs, axis=0, return_inverse=True)
            inverse = inverse.reshape(-1)
            valid = np.all((pairs >= 0) & (pairs < ngeom), axis=1)
        pair_bounds = np.full(len(pairs), np.nan)
        candidates = np.flatnonzero(valid)
        if len(candidates):
            ids = pairs[candidates]
            plugin = getattr(self.model, 'geom_plugin', None)
            boxes = np.all(self.model.geom_type[ids] == self._box_type, axis=1)
            boxes &= np.isfinite(self.model.geom_rbound[ids]).all(axis=1)
            if plugin is not None:
                boxes &= np.all(plugin[ids] < 0, axis=1)
            candidates = candidates[boxes]
        if len(candidates):
            ids = pairs[candidates]
            try:
                bounds = box_gap_lower_bounds(data.geom_xpos[ids[:, 0]],
                    data.geom_xmat[ids[:, 0]].reshape(-1, 3, 3), self.model.geom_size[ids[:, 0]],
                    data.geom_xpos[ids[:, 1]], data.geom_xmat[ids[:, 1]].reshape(-1, 3, 3),
                    self.model.geom_size[ids[:, 1]])
            except (ValueError, np.linalg.LinAlgError):
                pass
            else:
                pair_bounds[candidates] = np.maximum(0., -bounds)
        contact_bounds = pair_bounds[inverse]
        fast = finite & np.isfinite(contact_bounds)
        checked = int(np.count_nonzero(fast))
        geometric = max(0., float(np.max(contact_bounds[fast], initial=0.)))
        fallback_cache = {}
        rotation_checks = {}
        for index in np.flatnonzero(~fast):
            contact = contacts[int(index)]
            pair = (int(lo[index]), int(hi[index]))
            if pair in fallback_cache and finite[index]:
                geometric = max(geometric, fallback_cache[pair])
                checked += 1
                continue
            observation = (contact_depth(self.model, data, contact, rotation_checks=rotation_checks) if pure
                           else contact_depth(self.model, data, contact))
            if observation.geometry_checked and math.isfinite(observation.geometric_depth_m):
                geometric = max(geometric, observation.geometric_depth_m)
                checked += 1
                if all(0 <= g < ngeom and int(self.model.geom_type[g]) == self._box_type for g in pair):
                    fallback_cache[pair] = observation.geometric_depth_m
            else:
                geometry_complete = False
                unchecked += 1
        complete=native_complete and geometry_complete
        result=dict(native_depth_m=native if native_complete else None,
            geometric_depth_m=geometric if geometry_complete else None,
            depth_m=max(native,geometric) if complete else None,
            native_known_depth_m=native,geometric_known_depth_m=geometric,
            geometry_complete=complete,checked_contacts=checked,unchecked_contacts=unchecked,
            evaluation='fresh_scratch' if fresh else 'cached',native_time=float(data.time))
        if pure:
            self.memo.store(data, fields, dict(result))
        return result

    def observe_pair(self,data):
        rows=[self.observe(data),self.observe(data,fresh=True)]
        complete=all(row['geometry_complete'] for row in rows)
        def maximum(field):
            values=[row[field] for row in rows]
            return max(values) if all(value is not None for value in values) else None
        return dict(native_depth_m=maximum('native_depth_m'),
            geometric_depth_m=maximum('geometric_depth_m'),
            depth_m=maximum('depth_m') if complete else None,
            geometry_complete=complete,checked_contacts=sum(row['checked_contacts'] for row in rows),
            unchecked_contacts=sum(row['unchecked_contacts'] for row in rows),evaluations=rows)
