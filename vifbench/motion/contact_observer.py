"""Conservative cached and fresh contact geometry without live-data writes."""
from __future__ import annotations

import math
import numpy as np

from .contact_depth import (GeometryMemo, _geom_types, memo_safe, contact_depth, contact_fields, records_from_fields,
    prepare_contact_normal_bounds)


_CALLBACK_GETTER_NAMES=None
_ORIG_MJ_FORWARD=None


def _orig_mj_forward():
    global _ORIG_MJ_FORWARD
    if _ORIG_MJ_FORWARD is None:
        import mujoco
        _ORIG_MJ_FORWARD=mujoco.mj_forward
    return _ORIG_MJ_FORWARD


def _model_kinematics_bytes(model):
    return (
        np.ascontiguousarray(model.geom_pos).tobytes(),
        np.ascontiguousarray(model.geom_quat).tobytes(),
        np.ascontiguousarray(model.geom_size).tobytes(),
        np.ascontiguousarray(model.geom_type).tobytes(),
        np.ascontiguousarray(model.body_pos).tobytes(),
        np.ascontiguousarray(model.body_quat).tobytes(),
    )


def _model_kinematics_matches(model, cached):
    if cached is None:
        return False
    return (
        memoryview(model.geom_pos).cast('B')==cached[0]
        and memoryview(model.geom_quat).cast('B')==cached[1]
        and memoryview(model.geom_size).cast('B')==cached[2]
        and memoryview(model.geom_type).cast('B')==cached[3]
        and memoryview(model.body_pos).cast('B')==cached[4]
        and memoryview(model.body_quat).cast('B')==cached[5]
    )


def _callback_getters():
    """The current ``get_mjcb_*`` functions. Their names are listed once per
    process (``dir`` of the module was the cost); each function is looked up
    and called on every use, so a replaced getter is still seen."""
    global _CALLBACK_GETTER_NAMES
    import mujoco
    if _CALLBACK_GETTER_NAMES is None:
        _CALLBACK_GETTER_NAMES=tuple(name for name in dir(mujoco) if name.startswith('get_mjcb_'))
    return tuple(getattr(mujoco,name) for name in _CALLBACK_GETTER_NAMES)


class ContactDepthObserver:
    """Own a scratch state for checking post-integration endpoint geometry.

    MuJoCo's raw step advances qpos while retaining the preceding collision
    evaluation. Cached contacts are checked against their cached geom poses.
    A separate scratch forward checks the advanced state with its new contacts.
    Neither check forwards or writes live data.
    """
    supports_normal_axis_certificates=True
    supports_box_axis_certificates=True

    def __init__(self,model,*,certify_normals=False,certify_boxes=False):
        import mujoco
        if type(certify_normals) is not bool:raise TypeError('certify_normals must be bool')
        if type(certify_boxes) is not bool:raise TypeError('certify_boxes must be bool')
        if certify_boxes and not certify_normals:raise ValueError('box certificates require normal certificates')
        self.certify_normals=certify_normals
        self.certify_boxes=certify_boxes
        self.method_counts={}
        self.model=getattr(model,'_model',model)
        self.plugins=bool(getattr(self.model,'nplugin',0))
        self.scratch=None if self.plugins else mujoco.MjData(self.model)
        self.state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self.state=np.empty(mujoco.mj_stateSize(self.model,self.state_spec))
        self.memo=GeometryMemo(self.model)
        self._memo_extra=bytes((self.certify_normals,self.certify_boxes))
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
        pure=memo_safe(contact_depth=contact_depth,prepare_contact_normal_bounds=prepare_contact_normal_bounds,
            _geom_types=_geom_types)
        if pure:fields=contact_fields(data)
        else:contacts,fields=list(data.contact[:data.ncon]),None
        hit=self.memo.lookup(data,fields,self._memo_extra) if pure else None
        if hit is not None:
            # Replay the method tallies in the order recomputation counts them.
            result,methods=hit
            for method in methods:
                self.method_counts[method]=self.method_counts.get(method,0)+1
            return dict(result,evaluation='fresh_scratch' if fresh else 'cached',native_time=float(data.time))
        if pure and len(fields[2])==0:
            result=dict(native_depth_m=0.,geometric_depth_m=0.,depth_m=0.,
                native_known_depth_m=0.,geometric_known_depth_m=0.,
                geometry_complete=True,checked_contacts=0,unchecked_contacts=0,
                evaluation='fresh_scratch' if fresh else 'cached',native_time=float(data.time))
            self.memo.store(data,fields,(dict(result),()),self._memo_extra)
            return result
        if pure:contacts=records_from_fields(fields)
        methods=[]
        native=geometric=0.
        native_complete=geometry_complete=True
        checked=unchecked=0
        box_cache={}
        rotation_checks={}
        ngeom=self.model.ngeom;geom_type=self.model.geom_type;box=_geom_types()[1]
        normal_bounds=prepare_contact_normal_bounds(self.model,data,contacts,include_boxes=self.certify_boxes,**({'fields':fields} if pure else {})) if self.certify_normals else (None,)*len(contacts)
        for index,contact in enumerate(contacts):
            distance=float(contact.dist)
            if math.isfinite(distance):native=max(native,max(0.,-distance))
            else:native_complete=False
            pair=tuple(sorted((int(contact.geom1),int(contact.geom2))))
            box_pair=all(0<=g<ngeom and int(geom_type[g])==box for g in pair)
            if box_pair and pair in box_cache and math.isfinite(distance):
                bound=box_cache[pair]
                geometric=max(geometric,bound);checked+=1
                self.method_counts['box_pair_cache']=self.method_counts.get('box_pair_cache',0)+1
                methods.append('box_pair_cache')
                continue
            observation=normal_bounds[index]
            method='contact_normal_support_bound'
            if observation is None:
                observation=(contact_depth(self.model,data,contact,rotation_checks=rotation_checks) if pure
                    else contact_depth(self.model,data,contact))
                method='support_axes_v4'
            self.method_counts[method]=self.method_counts.get(method,0)+1
            methods.append(method)
            if observation.geometry_checked and math.isfinite(observation.geometric_depth_m):
                geometric=max(geometric,observation.geometric_depth_m);checked+=1
                if box_pair:box_cache[pair]=observation.geometric_depth_m
            else:geometry_complete=False;unchecked+=1
        complete=native_complete and geometry_complete
        result=dict(native_depth_m=native if native_complete else None,
            geometric_depth_m=geometric if geometry_complete else None,
            depth_m=max(native,geometric) if complete else None,
            native_known_depth_m=native,geometric_known_depth_m=geometric,
            geometry_complete=complete,checked_contacts=checked,unchecked_contacts=unchecked,
            evaluation='fresh_scratch' if fresh else 'cached',native_time=float(data.time))
        if pure:self.memo.store(data,fields,(dict(result),tuple(methods)),self._memo_extra)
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
