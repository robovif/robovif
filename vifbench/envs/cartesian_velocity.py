"""World Cartesian velocity reference for the installed OSC damping law.

The bounded positional goal stays independent of velocity feedforward. This
wrapper changes a controller's temporary damping reference, never MuJoCo
state or a private planned configuration.
"""
from functools import wraps
from types import MethodType
from typing import Any
import math
import numpy as np

_OSC_CLASSES = None
_EYE3 = np.eye(3, dtype=np.float64)
_EYE3.flags.writeable = False


def _osc_classes():
    global _OSC_CLASSES
    if _OSC_CLASSES is None:
        from robosuite.controllers.parts.arm.osc import OperationalSpaceController
        from robosuite.controllers.parts.controller import Controller
        _OSC_CLASSES = (OperationalSpaceController, Controller)
    return _OSC_CLASSES


def _validate_native_controller(controller: Any, original: Any, original_goal: Any, goal_offset: float) -> None:
    OperationalSpaceController, Controller = _osc_classes()
    if (getattr(original, '__self__', None) is not controller
            or getattr(original, '__func__', None) is not OperationalSpaceController.run_controller
            or getattr(original_goal, '__self__', None) is not controller
            or getattr(original_goal, '__func__', None) is not OperationalSpaceController.set_goal
            or getattr(controller.update, '__self__', None) is not controller
            or getattr(controller.update, '__func__', None) is not Controller.update):
        raise RuntimeError('Cartesian velocity feedforward requires the native OSC/update path')
    if controller.interpolator_pos is not None:
        raise RuntimeError('Cartesian velocity feedforward does not support positional interpolation')
    ref_frame = controller.input_ref_frame
    if ref_frame not in ('world', 'base'):
        raise RuntimeError('unsupported Cartesian velocity reference frame')
    if controller.input_type!='delta' or controller._goal_update_mode!='achieved' or controller.impedance_mode!='fixed':
        raise RuntimeError('Cartesian velocity requires fixed-gain achieved-relative delta goals')
    lo=controller.output_min[:3];hi=controller.output_max[:3]
    in_lo=controller.input_min[:3];in_hi=controller.input_max[:3]
    if (len(lo)!=3 or len(hi)!=3 or len(in_lo)!=3 or len(in_hi)!=3):
        raise RuntimeError('unsupported Cartesian positional action scaling')
    for i in range(3):
        lv=float(lo[i]);hv=float(hi[i])
        if (not math.isfinite(lv) or not math.isfinite(hv) or hv<goal_offset
                or lv!=-hv or float(in_lo[i])!=-1.0 or float(in_hi[i])!=1.0):
            raise RuntimeError('unsupported Cartesian positional action scaling')
    if ref_frame=='base':
        r=np.asarray(controller.origin_ori,float);p=np.asarray(controller.origin_pos,float)
        if (r.shape!=(3,3) or p.shape!=(3,) or not np.isfinite(r).all() or not np.isfinite(p).all()
                or np.max(np.abs(r.T@r-_EYE3))>1e-8):
            raise RuntimeError('Cartesian base origin is not initialized')
    kp=controller.kp[:3];kd=controller.kd[:3]
    if len(kp)!=3 or len(kd)!=3:
        raise RuntimeError('Cartesian velocity feedforward needs finite positive translation PD gains')
    for i in range(3):
        pv=float(kp[i]);dv=float(kd[i])
        if not math.isfinite(pv) or not math.isfinite(dv) or pv<=0. or dv<=0.:
            raise RuntimeError('Cartesian velocity feedforward needs finite positive translation PD gains')


def install_cartesian_velocity(controller: Any, goal_offset: float = .05) -> None:
    """Install once, rejecting wrappers/cache paths that could lose velocity."""
    installed=getattr(controller,'_vif_cartesian_velocity_installation',None)
    if installed is not None:
        original, had_attribute, value, wrapper, installed_bound, original_goal, _, _, goal_wrapper=installed
        _validate_native_controller(controller,original,original_goal,goal_offset)
        if goal_offset!=installed_bound:
            raise RuntimeError("Cartesian goal bound changed after installation")
        if (getattr(controller.run_controller,'__func__',None) is not wrapper
                or getattr(controller.set_goal,'__func__',None) is not goal_wrapper):
            raise RuntimeError('Cartesian velocity controller wrapper changed after installation')
        return
    original=controller.run_controller
    original_goal=controller.set_goal
    _validate_native_controller(controller,original,original_goal,goal_offset)
    if not np.isfinite(goal_offset) or goal_offset<=0.:
        raise ValueError('Cartesian position goal bound must be finite and positive')
    had_attribute='run_controller' in controller.__dict__
    value=controller.__dict__.get('run_controller')
    had_goal='set_goal' in controller.__dict__
    goal_value=controller.__dict__.get('set_goal')

    def read_world_goal(self):
        goal=np.asarray(self.goal_pos,float).copy()
        return np.asarray(self.origin_pos)+np.asarray(self.origin_ori)@goal if self.input_ref_frame=='base' else goal

    def apply_bounded_goal(self,nominal):
        delta=nominal-self.ref_pos
        distance=float(np.linalg.norm(delta))
        self._vif_maximum_requested_position_goal_offset=max(self._vif_maximum_requested_position_goal_offset,distance)
        bounded=self.ref_pos+delta*(min(1.,goal_offset/distance) if distance else 1.)
        if self.input_ref_frame=='base':
            self.goal_pos=np.asarray(self.origin_ori).T@(bounded-np.asarray(self.origin_pos))
        else:
            self.goal_pos=bounded.copy()
        bounded=read_world_goal(self)
        if distance>goal_offset:
            self._vif_position_goal_clamps+=1
        self._vif_maximum_position_goal_offset=max(self._vif_maximum_position_goal_offset,
            float(np.linalg.norm(bounded-self.ref_pos)))
        return bounded

    @wraps(original_goal.__func__)
    def set_goal(self,action):
        _validate_native_controller(self,original,original_goal,goal_offset)
        result=original_goal(action)
        # Capture the ORIGINAL per-control goal/velocity, before native-step
        # clamping. Every subsequent substep derives compensation from these
        # immutable values; no correction is forgotten or accumulated.
        self._vif_nominal_position_goal=read_world_goal(self)
        self._vif_nominal_cartesian_velocity=np.asarray(self._vif_cartesian_velocity,float).copy()
        apply_bounded_goal(self,self._vif_nominal_position_goal)
        return result

    @wraps(original.__func__)
    def run(self):
        _validate_native_controller(self,original,original_goal,goal_offset)
        # Refresh native reference/Jacobian/mass data even when set_goal has
        # consumed this tick's update. With lite_physics this uses the same
        # propagated state as native OSC, without a redundant mj_forward.
        self.new_update=True
        self.update()
        if self.new_update:
            raise RuntimeError('native OSC update did not close its cache')
        measured_velocity=np.asarray(self.ref_pos_vel,float).copy()
        if self._vif_nominal_position_goal is None:
            self._vif_nominal_position_goal=read_world_goal(self)
            self._vif_nominal_cartesian_velocity=np.asarray(self._vif_cartesian_velocity,float).copy()
        desired=np.asarray(self._vif_nominal_cartesian_velocity,float).copy()
        if measured_velocity.shape!=(3,) or desired.shape!=(3,) or not np.isfinite([measured_velocity,desired]).all():
            raise ValueError('invalid world Cartesian velocity reference')
        nominal=np.asarray(self._vif_nominal_position_goal,float)
        if nominal.shape!=(3,) or not np.isfinite(nominal).all():
            raise ValueError('invalid native OSC positional goal')
        bounded=apply_bounded_goal(self,nominal)
        desired=desired+(nominal-bounded)*np.asarray(self.kp[:3])/np.asarray(self.kd[:3])
        self._vif_effective_cartesian_velocity=desired.copy()
        # Native OSC damps velocity relative to its moving-base centre. The
        # public setpoint derivative is in world coordinates: cancel that
        # base velocity so the resulting error is desired_world-measured.
        base_velocity=np.asarray(self.sim.data.get_site_xvelp(f'{self.naming_prefix}{self.part_name}_center'),float)
        if base_velocity.shape!=(3,) or not np.isfinite(base_velocity).all():
            raise ValueError('invalid native OSC base velocity')
        damping_velocity=measured_velocity-(desired-base_velocity)
        self.ref_pos_vel[:]=damping_velocity
        try:
            torques=original()
            if not np.array_equal(self.ref_pos_vel,damping_velocity):
                raise RuntimeError('native OSC refreshed away the Cartesian velocity reference')
            return torques
        finally:
            # Never publish the synthetic damping velocity as measured state,
            # including when the underlying controller rejects its inputs.
            self.ref_pos_vel[:]=measured_velocity

    controller._vif_cartesian_velocity=np.zeros(3)
    controller._vif_effective_cartesian_velocity=np.zeros(3)
    controller._vif_nominal_position_goal=None
    controller._vif_nominal_cartesian_velocity=np.zeros(3)
    controller._vif_maximum_position_goal_offset=0.
    controller._vif_maximum_requested_position_goal_offset=0.
    controller._vif_position_goal_clamps=0
    controller._vif_cartesian_velocity_installation=(original,had_attribute,value,run,goal_offset,original_goal,had_goal,goal_value,set_goal)
    controller.run_controller=MethodType(run,controller)
    controller.set_goal=MethodType(set_goal,controller)


def remove_cartesian_velocity(controller: Any) -> None:
    """Restore instance-attribute status as well as the original callable."""
    installed=getattr(controller,'_vif_cartesian_velocity_installation',None)
    if installed is None:
        return
    _,had_attribute,value,_,_,_,had_goal,goal_value,_=installed
    if had_attribute:
        controller.run_controller=value
    else:
        del controller.run_controller
    if had_goal:
        controller.set_goal=goal_value
    else:
        del controller.set_goal
    del controller._vif_cartesian_velocity_installation
    del controller._vif_cartesian_velocity
    del controller._vif_effective_cartesian_velocity
    del controller._vif_nominal_position_goal
    del controller._vif_nominal_cartesian_velocity
    del controller._vif_maximum_position_goal_offset
    del controller._vif_maximum_requested_position_goal_offset
    del controller._vif_position_goal_clamps
