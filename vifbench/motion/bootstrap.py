"""Physical first-interval replacement for supported-cargo reference drift."""
from __future__ import annotations
import numpy as np
from .ik import PANDA_ACCELERATION, PANDA_VELOCITY


def polynomial_rate_ratio(path, derivative, limits):
    candidates = [0., 1.]
    for joint in range(7):
        coefficient = np.trim_zeros(np.polyder(path.cspl.c[:, 0, joint], derivative+1), "f")
        for root in np.roots(coefficient) if len(coefficient) > 1 else []:
            if abs(float(np.imag(root))) < 1e-10 and 0. < float(np.real(root)) < 1.:
                candidates.append(float(np.real(root)))
    return float(np.max(np.abs(path.cspl(candidates, nu=derivative))/limits))


def build_first_bridge(solver, trajectory, first_time, time_scale, diagnostics):
    """Build the reference so its exact derivative ratios can guide retiming."""
    import toppra
    from scipy.interpolate import BPoly, PPoly

    transition_steps = 2
    duration = solver.dt*transition_steps
    q0 = np.asarray(diagnostics["actual_start_q"])
    q1 = np.asarray(trajectory(first_time))
    v1 = np.asarray(trajectory(first_time, 1))/time_scale
    a1 = np.asarray(trajectory(first_time, 2))/time_scale**2
    v0 = np.asarray(diagnostics["physical_start_qvel"])
    a0 = np.asarray(diagnostics["physical_start_qacc"])
    polynomial = PPoly.from_bernstein_basis(BPoly.from_derivatives([0., 1.],
        [[q0, v0*duration, a0*duration**2], [q1, v1*duration, a1*duration**2]]))
    bridge = toppra.SplineInterpolator([0., 1.], np.array([q0, q1]), bc_type="clamped")
    bridge.cspl, bridge.cspld, bridge.cspldd = polynomial, polynomial.derivative(), polynomial.derivative(2)
    vr = polynomial_rate_ratio(bridge, 1, PANDA_VELOCITY*solver.velocity_scale*duration)
    ar = polynomial_rate_ratio(bridge, 2, PANDA_ACCELERATION*solver.acceleration_scale*duration**2)
    details = diagnostics["cargo_reference_bridge"]
    details.update(joint_velocity_limit_ratio=vr, joint_acceleration_limit_ratio=ar,
        transition_control_steps=transition_steps, transition_duration_seconds=duration,
        initial_public_reference_budget_rad=.001, post_transition_public_reference_budget_rad=.0001,
        first_public_sample_time_seconds=solver.dt, first_public_sample_q=bridge(1./transition_steps).tolist(),
        transition_end_q=q1.tolist(),
        joined_velocity_rad_s=v1.tolist(), joined_acceleration_rad_s2=a1.tolist(),
        initial_measured_velocity_rad_s=v0.tolist(), initial_measured_acceleration_rad_s2=a0.tolist(),
        reference_polynomial_tau_coefficients=polynomial.c[:, 0, :].tolist(),
        reference_time_domain_seconds=[0., duration],
        execution_contract="20 Hz public pose targets; reference curve is not a claim of exact substep tracking")
    return bridge, q0, q1, v1, a1, vr, ar


def validated_initial_cargo_gaps(ik, q0, policy, contact, diagnostics):
    """The new bridge may reuse only its measured cargo/scene allowance."""
    from .solver import MotionPlanningError
    allowed = {tuple(row["pair"]) for row in diagnostics.get("ik_initial_clearance_floors", ())}
    observed = ik.initial_buffer_gaps(q0, policy, contact=contact)
    extra = set(observed)-allowed
    details = diagnostics["cargo_reference_bridge"]
    details["initial_padding_pairs"] = [list(pair) for pair in sorted(observed)]
    details["unallowed_initial_padding_pairs"] = [list(pair) for pair in sorted(extra)]
    if extra:
        raise MotionPlanningError("cargo reference bridge needs an unapproved arm/self padding allowance")
    return observed


def certify_first_physical_bridge(solver, ik, path, ss, policies, contacts, locked,
        lines, rotations, trajectory, first_time, time_scale, diagnostics, knots, task_poses,
        public_prefix_q=None):
    """Replace the first interval with a checked C2 reference, without a stop.

    Its first target is sent through the ordinary public 20 Hz interface.
    Actual closed-loop tracking and native contacts are measured separately.
    """
    from scipy.spatial.transform import Rotation
    from .solver import MotionPlanningError
    bridge, q0, q1, v1, a1, vr, ar = build_first_bridge(
        solver, trajectory, first_time, time_scale, diagnostics)
    details = diagnostics["cargo_reference_bridge"]
    duration = float(details["transition_duration_seconds"])
    violation = solver._joint_limit_violation(bridge, ik.ranges)
    if violation is not None:
        raise MotionPlanningError(f"physical cargo bridge exceeds a hard joint limit: {violation}")
    if max(vr, ar) > 1.+1e-6:
        raise MotionPlanningError("physical cargo bridge exceeds scaled joint derivative limits")

    first_parameter = float(trajectory._eval_params(np.array([first_time]))[0][0])
    if not 1e-12 < first_parameter <= 1.+1e-12:
        raise MotionPlanningError("physical cargo bridge has an invalid continuation parameter")
    first_parameter = min(1., first_parameter)
    source_edge = min(len(policies)-1, max(0, int(np.searchsorted(ss, first_parameter, side="right")-1)))
    permitted = set(policies[0])
    for policy in policies[1:source_edge+1]:
        permitted.intersection_update(policy)
    first_policy = tuple(g for g in policies[0] if g in permitted)
    first_contact = all(contacts[:source_edge+1])

    line_error = orientation_error = maximum_tool_speed = maximum_profile_ratio = 0.
    bridge_poses = []
    for tau in np.linspace(0., 1., 81):
        q = bridge(float(tau))
        position, rotation = ik.forward(q)
        bridge_poses.append((position, rotation))
        speed = float(np.linalg.norm(ik.tool_velocity(q, bridge(float(tau), 1)/duration)))
        maximum_tool_speed = max(maximum_tool_speed, speed)
        if any(locked[:source_edge+1]):
            maximum_profile_ratio = max(maximum_profile_ratio, speed / solver._checked_approach_speed(position))
        for edge in range(source_edge+1):
            if not locked[edge] or lines[edge] is None:
                continue
            a, b = lines[edge]
            chord = b-a
            alpha = float((position-a)@chord/(chord@chord)) if chord@chord > 1e-16 else 0.
            line_error = max(line_error, float(np.linalg.norm(position-(a+np.clip(alpha, 0., 1.)*chord))))
            if rotations[edge] is not None:
                orientation_error = max(orientation_error,
                    float(Rotation.from_matrix(rotations[edge]@rotation.T).magnitude()))
    tool_limit = solver.approach_speed if any(locked[:source_edge+1]) else .5
    if solver.transit_speed_ceiling is not None:
        tool_limit = min(tool_limit, solver.transit_speed_ceiling)
    details.update(approach_line_error_m=line_error, orientation_error_rad=orientation_error,
                   maximum_tool_speed_m_s=maximum_tool_speed, maximum_approach_profile_ratio=maximum_profile_ratio)
    if line_error > .001 or orientation_error > .01 or maximum_tool_speed > tool_limit+1e-9 or maximum_profile_ratio > 1.+1e-9:
        raise MotionPlanningError("physical cargo bridge violates its tool/approach constraint")

    ordered_poses = [*bridge_poses,
        *[ik.forward(q) for parameter,q in zip(ss,knots) if parameter>first_parameter+1e-12]]
    cursor=0
    for key in task_poses:
        def matches(pose):
            position,rotation=pose
            return (np.linalg.norm(position-key.position)<=.00015 and
                (key.rotation is None or Rotation.from_matrix(np.asarray(key.rotation)@rotation.T).magnitude()<=.003))
        found=next((index for index in range(cursor,len(ordered_poses)) if matches(ordered_poses[index])),None)
        if found is None:
            raise MotionPlanningError("reference bridge would skip or reorder a required key pose")
        cursor=found

    class CompositePath:
        def __call__(self, parameters):
            values = np.asarray(parameters)
            if values.ndim == 0:
                return bridge(float(values)/first_parameter) if values <= first_parameter else path(float(values))
            return np.array([self(float(value)) for value in values])

    composite_ss = np.r_[0., first_parameter, ss[ss > first_parameter+1e-12]]
    composite_policies, composite_contacts = [first_policy], [first_contact]
    for a, b in zip(composite_ss[1:-1], composite_ss[2:]):
        edge = min(len(policies)-1, max(0, int(np.searchsorted(ss, (a+b)/2, side="right")-1)))
        composite_policies.append(policies[edge])
        composite_contacts.append(contacts[edge])
    physical_gaps = validated_initial_cargo_gaps(ik, q0, first_policy, first_contact, diagnostics)
    failure = solver._check_path(ik, CompositePath(), composite_ss, composite_policies,
                               diagnostics, composite_contacts, physical_gaps, initial_origin_q=q0)
    if failure is not None:
        error = MotionPlanningError(f"physical cargo bridge/continuation clearance failed: {failure}")
        parameter = diagnostics.get("failed_path_parameter", 0.)
        if parameter > first_parameter+1e-12:
            error.continuation_path_parameter = float(parameter)
            error.continuation_failure = failure
            error.continuation_source_interval = (float(composite_ss[failure[0]]),
                                                   float(composite_ss[failure[0]+1]))
        raise error
    if public_prefix_q is not None:
        certify_public_prefix_geometry(solver, ik, path, ss, policies, contacts, locked,
            lines, rotations, first_parameter, np.asarray(public_prefix_q),
            q0, first_policy, first_contact, physical_gaps, diagnostics)
    details.update(status="reference_curve_verified",
        bridge_position_join_error_rad=float(np.max(np.abs(bridge(1.)-q1))),
        bridge_velocity_join_error_rad_s=float(np.max(np.abs(bridge(1., 1)/duration-v1))),
        bridge_acceleration_join_error_rad_s2=float(np.max(np.abs(bridge(1., 2)/duration**2-a1))))


def retime_first_bridge(solver, trajectory, steps, diagnostics, *, ik=None):
    """Find an exactly checked integer timing before expensive public IK.

    The physical-to-canonical offset is fixed while motion timing changes,
    so its quintic acceleration does not follow a simple1/scale² rule. This
    finite scalar search never relaxes a limit or changes the curve's keys.
    Binary refinement keeps an explicitly feasible upper bound; it does not
    assume all smaller timings are infeasible or claim a global optimum.
    """
    import math
    from .solver import MotionPlanningError
    if solver.transit_speed_ceiling is not None and ik is None:
        raise ValueError('bridge transit ceiling requires tool kinematics')
    initial = max(2, int(steps))
    maximum = max(initial+32, initial*4)
    trials = []
    search = {"initial_steps": initial, "selected_steps": None,
              "maximum_steps": maximum, "evaluations": trials, "status": "searching"}
    diagnostics.setdefault("bridge_scalar_time_searches", []).append(search)
    def feasible(count):
        result = build_first_bridge(solver, trajectory, 2*trajectory.duration/count,
                                    count*solver.dt/trajectory.duration, diagnostics)
        vr, ar = result[-2:]
        transit_ratio = 0.
        if solver.transit_speed_ceiling is not None:
            bridge = result[0]
            duration = solver.dt*2
            transit_ratio = max(float(np.linalg.norm(ik.tool_velocity(bridge(tau), bridge(tau, 1)/duration)))
                                for tau in np.linspace(0., 1., 81)) / solver.transit_speed_ceiling
        trials.append({"steps": int(count), "velocity_ratio": vr, "acceleration_ratio": ar,
                       "transit_speed_ratio": transit_ratio})
        return max(vr, ar) <= 1.+1e-6 and transit_ratio <= 1.+1e-9
    selected = initial
    if not feasible(initial):
        lower = initial
        for _ in range(16):
            upper = min(maximum, max(lower+1, int(math.ceil(lower*1.15))))
            if feasible(upper):
                break
            lower = upper
            if upper == maximum:
                search["status"] = "budget_exhausted"
                raise MotionPlanningError("no feasible physical first-bridge timing found within the bounded search")
        else:
            search["status"] = "budget_exhausted"
            raise MotionPlanningError("physical first bridge exhausted scalar bracketing budget")
        # Every accepted upper bound has actually passed exact extrema checks.
        while upper > lower+1 and len(trials) < 31:
            midpoint = (lower+upper)//2
            if feasible(midpoint):
                upper = midpoint
            else:
                lower = midpoint
        selected = upper
        if not feasible(selected):
            search["status"] = "lost_feasible_bound"
            raise MotionPlanningError("physical first bridge lost its checked scalar timing")
    search.update(selected_steps=selected, status="verified")
    return selected


def certify_public_prefix_geometry(solver, ik, path, ss, policies, contacts, locked,
        lines, rotations, join_parameter, public_q, actual_q, first_policy,
        first_contact, physical_gaps, diagnostics):
    """Check a conservative target envelope, without claiming it is executed.

    The executed reference remains the C2 quintic. This supplemental geometric
    envelope checks actual q -> public target50ms -> public target100ms, then
    rejoins the already-certified reference through a tiny continuous span.
    Its timing is irrelevant; actual dynamics keep their native contact cap.
    """
    from scipy.spatial.transform import Rotation
    from .solver import MotionPlanningError
    if public_q.shape != (2, 7):
        raise ValueError("initial transition must supply exactly two public targets")
    later = ss[ss>join_parameter+1e-12]
    after = (min(float(later[0]), join_parameter+1e-6) if len(later) else join_parameter)
    midpoint = join_parameter/2
    class Envelope:
        def __call__(self, values):
            value = np.asarray(values)
            if value.ndim:
                return np.array([self(float(item)) for item in value])
            value = float(value)
            if value <= midpoint:
                return actual_q+(public_q[0]-actual_q)*(value/midpoint)
            if value <= join_parameter:
                return public_q[0]+(public_q[1]-public_q[0])*((value-midpoint)/midpoint)
            if value <= after and after>join_parameter:
                return public_q[1]+(path(after)-public_q[1])*((value-join_parameter)/(after-join_parameter))
            return path(value)
    envelope = Envelope()
    nodes = [actual_q, *public_q]
    if after>join_parameter:nodes.append(path(after))
    if np.any(np.asarray(nodes)<ik.ranges[:,0]-1e-8) or np.any(np.asarray(nodes)>ik.ranges[:,1]+1e-8):
        raise MotionPlanningError("initial public-target envelope exceeds a hard joint limit")
    knots = np.unique(np.r_[0., midpoint, join_parameter, after, ss[ss>after+1e-12]])
    envelope_policies, envelope_contacts = [], []
    for left,right in zip(knots[:-1],knots[1:]):
        if right<=join_parameter+1e-12:
            envelope_policies.append(first_policy);envelope_contacts.append(first_contact)
        else:
            edge=solver._coarse_edge_for_interval(ss,left,right)
            envelope_policies.append(policies[edge]);envelope_contacts.append(contacts[edge])
    for value in np.linspace(0.,after,81):
        position,rotation=ik.forward(envelope(float(value)))
        for edge,(left,right) in enumerate(zip(ss[:-1],ss[1:])):
            if left>join_parameter or not locked[edge] or lines[edge] is None:continue
            a,b=lines[edge];chord=b-a
            alpha=float((position-a)@chord/(chord@chord)) if chord@chord>1e-16 else 0.
            if np.linalg.norm(position-(a+np.clip(alpha,0.,1.)*chord))>.001:
                raise MotionPlanningError("initial public-target envelope leaves its approach line")
            if rotations[edge] is not None and Rotation.from_matrix(rotations[edge]@rotation.T).magnitude()>.01:
                raise MotionPlanningError("initial public-target envelope rotates away from its approach")
    failure=solver._check_path(ik,envelope,knots,envelope_policies,diagnostics,
        envelope_contacts,physical_gaps,initial_origin_q=actual_q)
    if failure is not None:
        raise MotionPlanningError(f"initial public-target envelope clearance failed: {failure}")
    diagnostics['cargo_reference_bridge']['public_target_geometry_checked']=True
