"""State-only cargo judgement, over the complete rollout.

A valid final half second has the named direct supports at every level,
released crates and bounded native motion. Unused crates must remain at their
starting poses throughout, so moving one away and returning it fails. Used
crates may be retried or reordered before the final interval; work between
cars is unrestricted. Stacking order means bottom-to-top support, not an
oracle's inter-car action sequence.
"""
from __future__ import annotations
from vifbench.core.progress import report_progress
from dataclasses import dataclass, field
import math
import numpy as np
from scipy.spatial.transform import Rotation
from vifbench.core.scene import Scene
from vifbench.core.test_case import Task
from vifbench.envs.contact_mode import ContactMode
from . import design as d

# Unused crates must stay where they started.
XY_TOL = .003
Z_TOL = .001
UPRIGHT_RAD = math.radians(5)
# Loaded crates. Plan: the crate's footprint stays over its own car's deck
# (37 - 30 mm), far below half the 90 mm to the next car. Height: riding up a 4 mm
# guide rail plus the original 1 mm seat, far below half the 30 mm to the next level.
# Tilt: one edge on a rail with the crate shifted to the plan limit has a 33 mm lever,
# 6.9 degrees; rollouts reach 7.1 on soft contacts. Bridge and castle also allow 8.
LOADED_XY_TOL = d.DECK_HALF-d.CRATE[0]/2
LOADED_Z_TOL = d.GUIDE_HEIGHT+Z_TOL
LOADED_TILT_RAD = math.radians(8)
MAX_LINEAR = .01
MAX_ANGULAR = .1
SETTLE_SECONDS = .5
MAX_PENETRATION = .001
MIN_SUPPORT_FORCE = .005


@dataclass
class Evaluation:
    success: bool
    score: float
    factor_metrics: dict = field(default_factory=dict)
    violations: dict = field(default_factory=dict)
    notes: str = ""
    progress: float | None = None

    @property
    def metrics(self):
        return self.factor_metrics


def pose_close(pose, target, *, yaw=0., xy_tol=XY_TOL, z_tol=Z_TOL, tilt_tol=UPRIGHT_RAD):
    xyz, q = np.asarray(pose["xyz"], float), np.asarray(pose["quat"], float)
    if (xyz.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[xyz,q]).all()
            or abs(np.linalg.norm(q)-1) > .0001):
        return False
    R = Rotation.from_quat([*q[1:],q[0]]).as_matrix()
    tilt = math.acos(float(np.clip(R[2,2], -1, 1)))
    heading = abs(math.remainder(math.atan2(R[1,0],R[0,0])-yaw, math.pi))
    return bool(np.linalg.norm(xyz[:2]-np.asarray(target)[:2]) <= xy_tol
                and abs(xyz[2]-target[2]) <= z_tol
                and tilt <= tilt_tol and heading <= UPRIGHT_RAD)


def supported(frame, upper, lower, bottom, *, z_tol=Z_TOL, max_penetration=MAX_PENETRATION, penetration_tol=0.):
    return any({c["a"],c["b"]} == {upper,lower}
               and c["force"] > MIN_SUPPORT_FORCE and abs(c["normal"][2]) > .7
               and abs(c["xyz"][2]-bottom) <= z_tol
               and c["distance"] >= -(max_penetration + penetration_tol)
               for c in frame["interval_contacts"])


def label_covered(lower,upper,camera):
    """Every corner ray of the lower label intersects the upper physical box."""
    def rotation(p):
        q=p["quat"]
        return Rotation.from_quat([*q[1:],q[0]]).as_matrix()
    lowR,upR=rotation(lower),rotation(upper)
    upper_centre=np.asarray(upper["xyz"])+upR@np.array([0.,0.,d.CRATE[2]/2])
    start=upR.T@(np.asarray(camera)-upper_centre)
    half=np.asarray(d.CRATE)/2
    for x in (-d.LABEL[0]/2,d.LABEL[0]/2):
        for y in (-d.LABEL[1]/2,d.LABEL[1]/2):
            point=np.asarray(lower["xyz"])+lowR@np.array([x,y,d.LABEL_Z+d.LABEL[2]/2])
            end=upR.T@(point-upper_centre)
            delta=end-start
            entry,exit=0.,1.
            for axis in range(3):
                if abs(delta[axis])<1e-14:
                    if abs(start[axis])>half[axis]:return False
                    continue
                aa,bb=sorted(((-half[axis]-start[axis])/delta[axis],(half[axis]-start[axis])/delta[axis]))
                entry=max(entry,aa);exit=min(exit,bb)
            if entry>exit+1e-12 or entry>=1.-1e-9 or exit<=0.:
                return False
    return True


def _check_final(frame, scene, parameters, *, max_penetration=MAX_PENETRATION, penetration_tol=0.):
    if frame["held"] or any("gripper" in (c["a"],c["b"])
                            for c in frame["contacts"]+frame["interval_contacts"]):
        return "not released"
    for pid in scene.part_ids():
        vel = frame["velocities"][pid]
        motion = frame["interval_motion"][pid]
        if (np.linalg.norm(vel["linear"]) >= MAX_LINEAR
                or np.linalg.norm(vel["angular"]) >= MAX_ANGULAR
                or motion["peak_linear"] >= MAX_LINEAR
                or motion["peak_angular"] >= MAX_ANGULAR
                or motion["translation"] >= MAX_LINEAR*.05
                or motion["rotation"] >= MAX_ANGULAR*.05):
            return "not settled"
    rows = d.placements(parameters,scene.table["build_frame"]["origin"])
    used = {r["id"] for r in rows}
    for row in rows:
        pid = row["id"]
        if not pose_close(frame["poses"][pid],row["xyz"],xy_tol=LOADED_XY_TOL,z_tol=LOADED_Z_TOL,tilt_tol=LOADED_TILT_RAD):
            return f"wrong car or level: {pid}"
        if not supported(frame,pid,row["supports"][0],row["xyz"][2],z_tol=LOADED_Z_TOL,
                         max_penetration=max_penetration,penetration_tol=penetration_tol):
            return f"missing direct support: {pid}"
        lower=row["supports"][0]
        if lower in used and not label_covered(frame["poses"][lower],frame["poses"][pid],scene.camera["pos"]):
            return "lower label exposed"
    for pid in set(scene.part_ids())-used:
        if not supported(frame,pid,"table",0,max_penetration=max_penetration,penetration_tol=penetration_tol):
            return "unused crate unsupported"
    return None


class TrainCargoEvaluator:
    supports_contact_mode = True

    def __init__(self, *, require_budget=True, contact_mode=ContactMode.STRICT):
        if not isinstance(contact_mode, ContactMode):
            raise TypeError("contact mode must be a ContactMode enum")
        self.contact_mode = contact_mode
        self.require_budget = require_budget

    @report_progress("train_cargo")
    def score(self, trajectory, final_state, task):
        def fail(reason):
            return Evaluation(False,0.,violations={reason:1},notes=reason)
        try:
            mission = task.mission if isinstance(task,Task) else task
            if mission["family"] != "train_cargo" or mission["mission_type"] != "load":
                return fail("wrong family or mission type")
            d.validate(mission["parameters"])
            scene = Scene.from_dict(final_state["scene"])
            if scene.table["family"] != "train_cargo" or set(scene.part_ids()) != set(d.COLORS):
                return fail("invalid scene inventory")
            if (isinstance(task,Task) and task.test_scene is not None
                    and task.test_scene.canonical_json() != scene.canonical_json()):
                return fail("rollout scene differs from task scene")
            frames = trajectory.tool_extra.get("cargo_frames",[])
            if len(frames) < 10:
                return fail("short settle interval")
            if (len(frames) != final_state["step_count"]
                or len(trajectory.actions) != len(frames)
                or not np.allclose([f["t"] for f in frames],np.arange(1,len(frames)+1)*.05,
                                   atol=1e-8,rtol=0)):
                return fail("incomplete simulator log")
            if frames[-1] != final_state["frame"]:
                return fail("terminal state mismatch")
            if (final_state.get("native_fault") is not None
                    or final_state.get("native_tick_complete") is not True
                    or abs(final_state.get("native_elapsed",-1)-len(frames)*.05)>1e-8):
                return fail("failed or partial native tick")
            expected = final_state.get("judgement_step")
            if self.require_budget:
                from .budget import step_budget
                measured = step_budget(required=False)
                if measured is None:
                    return fail("unmeasured judgement step budget")
                if type(expected) is not int or expected != measured:
                    return fail("judgement budget differs from measured receipt")
            if expected is not None and expected != len(frames):
                return fail("incomplete rollout")
            ids = set(scene.part_ids())
            unused = ids - {pid for s in mission["parameters"]["stacks"] for pid in s}
            starts = {p["id"]:([*pose["xy"],pose.get("z",0)],pose["yaw"])
                      for p,pose in scene.parts}
            pen_limit = self.contact_mode.penetration_limit_m
            pen_tol = 0.0 if self.contact_mode is ContactMode.STRICT else 1e-9
            previous_max = 0.
            for f in frames:
                if (set(f["poses"]) != ids or set(f["velocities"]) != ids
                        or set(f["interval_motion"]) != ids):
                    return fail("object inventory")
                values = [f["penetration"],f["max_penetration"]]
                if (not np.isfinite(values).all() or min(values) < 0
                        or f["max_penetration"]+1e-12 < max(previous_max,f["penetration"])):
                    return fail("inconsistent penetration history")
                previous_max = f["max_penetration"]
                if previous_max > pen_limit + pen_tol:
                    return fail(f"invalid physics: penetration above {pen_limit * 1000:g} mm during rollout")
                # Each endpoint is backed by all 25 native observations.
                if f.get("native_substeps") != 25:
                    return fail("incomplete native interval")
                for pid in ids:
                    v = f["velocities"][pid]
                    m = f["interval_motion"][pid]
                    if (len(v["linear"]) != 3 or len(v["angular"]) != 3
                            or not np.isfinite([*v["linear"],*v["angular"],
                                               m["translation"],m["rotation"],m["peak_linear"],m["peak_angular"]]).all()
                            or min(m.values()) < 0):
                        return fail("invalid motion evidence")
                    q = np.asarray(f["poses"][pid]["quat"],float)
                    xyz = np.asarray(f["poses"][pid]["xyz"],float)
                    if (xyz.shape != (3,) or q.shape != (4,)
                        or not np.isfinite(np.r_[xyz,q]).all() or abs(np.linalg.norm(q)-1)>.0001):
                        return fail("invalid object pose")
                for c in f["contacts"]+f["interval_contacts"]:
                    if (len(c["xyz"]) != 3 or len(c["normal"]) != 3
                        or not np.isfinite([c["force"],c["distance"],*c["xyz"],*c["normal"]]).all()
                        or c["force"] < 0):
                        return fail("invalid contact evidence")
                for pid in unused:
                    xyz,yaw = starts[pid]
                    if not pose_close(f["poses"][pid],xyz,yaw=yaw):
                        return fail("unused crate moved")
                    errors=f["max_start_errors"][pid]
                    if (not np.isfinite(list(errors.values())).all() or min(errors.values())<0
                        or errors["xy"]>XY_TOL or errors["z"]>Z_TOL or errors["angle"]>UPRIGHT_RAD):
                        return fail("unused crate moved during native interval")
                    # A returned endpoint cannot hide a within-control excursion.
                    if (f["interval_motion"][pid]["translation"] > XY_TOL
                            or f["interval_motion"][pid]["rotation"] > UPRIGHT_RAD):
                        return fail("unused crate moved within interval")
            for f in frames[-10:]:
                reason = _check_final(f,scene,mission["parameters"],
                                      max_penetration=pen_limit,penetration_tol=pen_tol)
                if reason:
                    return fail(reason)
        except (KeyError,ValueError,TypeError,IndexError,AttributeError):
            return fail("invalid simulator state")
        return Evaluation(True,1.,factor_metrics=dict(settled=1.,physical_support=1.),
                          notes="named stacks, released and settled; unused crates unmoved")
