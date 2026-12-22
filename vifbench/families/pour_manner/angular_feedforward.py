"""Causal angular tracking for the native pouring plant's public setpoint.

The shared plant already compensates translational damping. Its orientation
term damps measured angular velocity against zero. A bounded goal lead approximates
kd*omega_desired from the guarded public pose difference, without reading a
mission, oracle path, planned joint sample or object target.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def install(env):
    sp=env._motion_setpoint
    if hasattr(sp,'_pour_original_command'):return
    original=sp.command;controller=env.controller
    sp._pour_reference_omega=np.zeros(3)
    if controller.input_ref_frame!='world':raise ValueError('pour angular tracking requires a world-frame controller')
    def command(action,action_dim):
        previous=sp.rot.copy()
        result=original(action,action_dim)
        omega=Rotation.from_matrix(sp.rot@previous.T).as_rotvec()/float(env.dt)
        sp._pour_reference_omega=omega.copy()
        norm=float(np.linalg.norm(omega))
        if norm>3.:omega*=3./norm
        lead=np.asarray(controller.kd[3:6])/np.asarray(controller.kp[3:6])*omega
        tracking=Rotation.from_rotvec(np.asarray(result[3:6],float)*env._orientation_output_max)
        delta=(Rotation.from_rotvec(lead)*tracking).as_rotvec()
        size=float(np.linalg.norm(delta))
        if size>.5:delta*=.5/size
        result[3:6]=np.clip(delta/env._orientation_output_max,-1.,1.)
        return result
    sp._pour_original_command=original
    sp.command=command


def remove(env):
    sp=getattr(env,'_motion_setpoint',None)
    if sp is not None and hasattr(sp,'_pour_original_command'):
        sp.command=sp._pour_original_command
        del sp._pour_original_command
