"""Adversarial state-log gate, distinct from physical oracle qualification.

Labels follow the published result criterion, not the oracle's action order.
Synthetic state mutations test the evaluator; they are never robot rollouts.
"""

from __future__ import annotations
import copy
import gzip
import json
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from . import design as d
from .evaluator import BlockBuildEvaluator
from .evaluator import _required_rows
from vifbench.core.scene import Scene


def _evaluation_binding(require_budget):
    import importlib.metadata

    return dict(
        require_budget=require_budget,
        source_sha256={
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (
                "design.py",
                "evaluator.py",
                "gates.py",
                "budget.py",
                "step_budget.json",
                "construction_budget.py",
                "construction_step_budget.json",
            )
            if Path(__file__).with_name(name).is_file()
        },
        versions={
            name: importlib.metadata.version(name) for name in ("numpy", "scipy")
        },
    )


def adversarial_gate(trajectory, state, task, out, *, require_budget=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    evaluator = BlockBuildEvaluator(require_budget=require_budget)
    mission = task.mission
    mt = mission["mission_type"]
    scene = Scene.from_dict(state["scene"])
    rows, heading = _required_rows(scene, mission, state["frame"]["poses"])
    pid = rows[-1]["id"]
    # The selected last object is coloured (or a cargo identity), so cube
    # interchangeability does not affect adversarial labels.
    target = rows[-1]["xyz"]

    def horizontal(frame, dx):
        pose = frame["poses"][pid]
        if mt == "bridge":

            q = pose["quat"]
            R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
            shift = R @ np.array([0, 0, d.BEAM[2] / 2])
            pose["xyz"] = [
                target[0] + dx - shift[0],
                target[1] - shift[1],
                pose["xyz"][2],
            ]
        else:
            pose["xyz"] = [target[0] + dx, target[1], pose["xyz"][2]]

    records = []
    base = out / "oracle.json.gz"
    with gzip.open(base, "wt") as stream:
        json.dump(
            dict(
                trajectory=trajectory.to_dict(), final_state=state, task=task.to_dict()
            ),
            stream,
            separators=(",", ":"),
        )
    base_sha = hashlib.sha256(base.read_bytes()).hexdigest()
    with gzip.open(out / "adversaries.jsonl.gz", "wt") as stream:

        def add(category, expected, mutate=None, truncate=False, earlier=False):
            log = copy.copy(trajectory)
            log.tool_extra = dict(trajectory.tool_extra)
            frames = list(trajectory.tool_extra["block_frames"])
            start = max(0, len(frames) - 12)
            if earlier:
                start = 0
                stop = min(3, len(frames))
            else:
                stop = len(frames)
            for i in range(start, stop):
                frames[i] = copy.deepcopy(frames[i])
                if mutate:
                    mutate(frames[i])
            final = copy.deepcopy(state)
            if truncate:
                frames = frames[:-1]
            else:
                final["frame"] = copy.deepcopy(frames[-1])
            log.tool_extra["block_frames"] = frames
            result = evaluator.score(log, final, task)
            row = dict(
                category=category,
                expected=expected,
                actual=result.success,
                reason=result.notes,
            )
            records.append(row)
            # Lossless deltas against the saved real rollout avoid repeating
            # megabytes of unchanged simulator prefix for every adversary.
            updates = {str(i): frames[i] for i in range(start, min(stop, len(frames)))}
            stream.write(
                json.dumps(
                    dict(
                        case=row,
                        base=base.name,
                        base_sha256=base_sha,
                        frame_count=len(frames),
                        frame_updates=updates,
                        final_frame=final["frame"],
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )

        add("correct", True)
        add(
            "perturbed_correct",
            True,
            lambda f: horizontal(f, 0.0002),
        )
        add(
            "repaired_earlier_mistake",
            True,
            lambda f: f["poses"][pid]["xyz"].__setitem__(0, 1.0),
            earlier=True,
        )
        add(
            "fulfilled_then_undone",
            False,
            lambda f: f["poses"][pid]["xyz"].__setitem__(0, target[0] + 0.02),
        )
        add(
            "earlier_excess_penetration",
            False,
            lambda f: f.__setitem__("penetration", 0.0012),
            earlier=True,
        )
        add("not_released", False, lambda f: f["held"].append(pid))
        add(
            "closed_empty_fingers", True, lambda f: f.__setitem__("gripper_open", False)
        )
        add(
            "moving_at_judgement",
            False,
            lambda f: f["interval_motion"][pid].__setitem__("translation", 0.001),
        )
        add(
            "rotating_at_judgement",
            False,
            lambda f: f["interval_motion"][pid].__setitem__("rotation", 0.01),
        )
        add(
            "floating_without_contact",
            False,
            lambda f: f.__setitem__(
                "interval_contacts",
                [c for c in f["interval_contacts"] if pid not in (c["a"], c["b"])],
            ),
        )
        from .evaluator import _cube_center, _box_center

        def construction_boundary(f, dx):
            # Canonicalise the used XY positions first: a real base's small
            # placement errors must not move this labelled 6 mm boundary.
            required, heading = _required_rows(scene, mission, f["poses"])
            remaining = {k for k in f["poses"] if k.startswith("cube")}
            selected = None
            first_target = None
            for row in required:
                name = row["id"]
                if name.startswith("cube"):
                    name = min(
                        remaining,
                        key=lambda k: np.linalg.norm(
                            _cube_center(f["poses"][k])
                            - np.asarray(row["xyz"])
                            - [0, 0, d.CUBE / 2]
                        ),
                    )
                    remaining.remove(name)
                    if selected is None:
                        selected, first_target = name, row["xyz"]
                size = next(s["size"] for s, _ in scene.parts if s["id"] == name)
                pose = f["poses"][name]
                centre = _box_center(pose, size[2])
                pose["xyz"][0] += row["xyz"][0] - centre[0]
                pose["xyz"][1] += row["xyz"][1] - centre[1]
            f["poses"][selected]["xyz"][0] += dx * np.cos(heading)
            f["poses"][selected]["xyz"][1] += dx * np.sin(heading)

        add("boundary_inside_6mm", True, lambda f: construction_boundary(f, 0.0059))
        add(
            "boundary_outside_6mm",
            False,
            lambda f: construction_boundary(f, 0.0061),
        )

        def translate_structure(f, dy):
            required, _ = _required_rows(scene, mission, f["poses"])
            remaining = {k for k in f["poses"] if k.startswith("cube")}
            used = []
            for row in required:
                name = row["id"]
                if name.startswith("cube"):
                    name = min(
                        remaining,
                        key=lambda k: np.linalg.norm(
                            _cube_center(f["poses"][k])
                            - np.asarray(row["xyz"])
                            - [0, 0, d.CUBE / 2]
                        ),
                    )
                    remaining.remove(name)
                used.append(name)
                f["poses"][name]["xyz"][1] += dy
            for c in f["contacts"] + f["interval_contacts"]:
                if c["a"] in used or c["b"] in used:
                    c["xyz"][1] += dy

        # Centre the actual Y footprint within the mat. This remains a
        # positive even when the real assembly started near a mat edge.
        def inside_translation(f):
            selected = [
                k
                for k in f["poses"]
                if not k.startswith("cube") and k in {r["id"] for r in rows}
            ]
            # All unused cubes are outside the mat, so the used cube set
            # can be selected without imposing the old 3 mm target band.
            for k, pose in f["poses"].items():
                if k.startswith("cube") and any(
                    np.linalg.norm(
                        _cube_center(pose)
                        - np.asarray(r["xyz"])
                        - [0, 0, d.CUBE / 2]
                    )
                    <= 0.008
                    for r in rows
                    if r["id"].startswith("cube")
                ):
                    selected.append(k)
            bounds = []
            for k in set(selected):
                size = next(s["size"] for s, _ in scene.parts if s["id"] == k)
                q = f["poses"][k]["quat"]
                R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
                half = (np.abs(R) @ (np.asarray(size) / 2))[1]
                y = _box_center(f["poses"][k], size[2])[1]
                bounds.extend([y - half, y + half])
            delta = (
                scene.table["build_frame"]["origin"][1]
                - (min(bounds) + max(bounds)) / 2
            )
            translate_structure(f, float(np.clip(delta, -0.003, 0.003)))

        add("translated_structure_inside_mat", True, inside_translation)
        add(
            "translated_structure_outside_mat",
            False,
            lambda f: translate_structure(f, 0.080),
        )
        add(
            "interpenetrating_at_judgement",
            False,
            lambda f: f.__setitem__("penetration", 0.0011),
        )
        add(
            "random_object_position",
            False,
            lambda f: f["poses"][pid].__setitem__("xyz", [0.3, -0.3, 0.2]),
        )
        add("missing_selected_piece", False, lambda f: f["poses"].pop(pid))
        add(
            "initial_scene_shortcut",
            False,
            lambda f: f.__setitem__("poses", copy.deepcopy(state["initial"]["poses"])),
        )
        other = next(c for c in d.COLORS if c != pid)

        def wrong_colour(f):
            for key in ("poses", "velocities", "interval_motion"):
                f[key][pid], f[key][other] = f[key][other], f[key][pid]
            for c in f["contacts"] + f["interval_contacts"]:
                for key in ("a", "b"):
                    if c[key] == pid:
                        c[key] = other
                    elif c[key] == other:
                        c[key] = pid

        add("wrong_colour", False, wrong_colour)
        unused = next((c for c in d.COLORS if c not in {r["id"] for r in rows}), None)
        if unused:
            add(
                "knocked_unused_piece",
                False,
                lambda f: f["poses"][unused].__setitem__(
                    "quat", [0.7071067811865476, 0.7071067811865476, 0.0, 0.0]
                ),
            )
            add(
                "extra_piece_on_build",
                False,
                lambda f: f["poses"][unused].__setitem__(
                    "xyz", [*state["scene"]["table"]["build_frame"]["origin"], 0.0]
                ),
            )
        add("truncated_rollout", False, truncate=True)
        add("missing_interval_contacts", False, lambda f: f.pop("interval_contacts"))
        add(
            "infinite_contact_force",
            False,
            lambda f: f["interval_contacts"][0].__setitem__("force", float("inf")),
        )
        add(
            "hidden_robot_bracing",
            False,
            lambda f: f["interval_contacts"].append(
                dict(
                    a="gripper",
                    b=pid,
                    xyz=target,
                    normal=[0, 0, 1],
                    force=0.1,
                    distance=0.0,
                )
            ),
        )
        if mt in ("bridge", "castle"):
            from .evaluator import _box_center

            flat_id = pid if mt == "bridge" else "lintel"
            height = d.BEAM[2] if mt == "bridge" else d.LINTEL[2]

            def flat_face(f):
                pose = f["poses"][flat_id]
                centre = _box_center(pose, height)
                q = pose["quat"]
                matrix = Rotation.from_quat([*q[1:], q[0]]).as_matrix() @ np.diag(
                    [1, -1, -1]
                )
                q = Rotation.from_matrix(matrix).as_quat()
                pose["quat"] = [q[3], *q[:3]]
                pose["xyz"] = (centre - matrix @ np.array([0, 0, height / 2])).tolist()

            add("legal_flat_face_turn", True, flat_face)
        cube_row = next((r for r in rows if r["id"].startswith("cube")), None)
        if cube_row:
            from .evaluator import _pose_close, _cube_center

            cube = next(
                k
                for k, p in state["frame"]["poses"].items()
                if k.startswith("cube")
                and _pose_close(
                    p,
                    cube_row["xyz"],
                    cube=True,
                    xy_tol=0.006,
                    z_tol=0.004,
                    angle_tol=np.deg2rad(8),
                    target_yaw=heading,
                    per_axis_tilt=True,
                )
            )
            turn = Rotation.from_euler("x", np.pi / 2).as_matrix()

            def cube_face(f, translate=True):
                pose = f["poses"][cube]
                centre = _cube_center(pose)
                q = pose["quat"]
                matrix = Rotation.from_quat([*q[1:], q[0]]).as_matrix() @ turn
                q = Rotation.from_matrix(matrix).as_quat()
                pose["quat"] = [q[3], *q[:3]]
                if translate:
                    pose["xyz"] = (
                        centre - matrix @ np.array([0, 0, d.CUBE / 2])
                    ).tolist()

            add("legal_cube_face_turn", True, cube_face)
            add("cube_frame_turn_moves_geometry", False, lambda f: cube_face(f, False))
        supported = next((r for r in rows if len(r["supports"]) == 2), None)
        if supported:
            # The lintel / coloured beam must keep BOTH its supports.
            upper = supported["id"]
            lower = supported["supports"][0]
            # Neutral cube serials may differ from oracle cells: choose the
            # actual support pair in the measured contacts.
            candidates = sorted(
                {
                    c["b"] if c["a"] == upper else c["a"]
                    for c in state["frame"]["interval_contacts"]
                    if upper in (c["a"], c["b"])
                    and any(p.startswith("cube") for p in (c["a"], c["b"]))
                    and abs(c["xyz"][2] - supported["xyz"][2]) < 0.001
                }
            )
            if candidates:
                lower = candidates[0]
                add(
                    "one_end_only",
                    False,
                    lambda f: f.__setitem__(
                        "interval_contacts",
                        [
                            c
                            for c in f["interval_contacts"]
                            if {c["a"], c["b"]} != {upper, lower}
                        ],
                    ),
                )
    false_accepts = sum(not r["expected"] and r["actual"] for r in records)
    false_rejects = sum(r["expected"] and not r["actual"] for r in records)
    result = dict(
        evaluation_binding=_evaluation_binding(require_budget),
        base_sha256=base_sha,
        adversaries_sha256=hashlib.sha256(
            (out / "adversaries.jsonl.gz").read_bytes()
        ).hexdigest(),
        cases=records,
        false_accepts=false_accepts,
        false_rejects=false_rejects,
        negatives=sum(not r["expected"] for r in records),
        positives=sum(r["expected"] for r in records),
        scope="synthetic adversarial mutations of a real simulator rollout; not policy statistics",
    )
    (out / "gate.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def replay_adversaries(out, *, require_budget=None):
    """Independently reconstruct saved complete logs and repeat every verdict."""
    from vifbench.core.test_case import Task
    from vifbench.envs.tabletop import Trajectory

    out = Path(out)
    base_path = out / "oracle.json.gz"
    with gzip.open(base_path, "rt") as stream:
        base = json.load(stream)
    digest = hashlib.sha256(base_path.read_bytes()).hexdigest()
    manifest = json.loads((out / "gate.json").read_text())
    binding = manifest["evaluation_binding"]
    if require_budget is None:
        require_budget = binding["require_budget"]
    if binding != _evaluation_binding(require_budget):
        raise ValueError("adversary evaluator source, runtime or budget mode changed")
    if (
        digest != manifest["base_sha256"]
        or hashlib.sha256((out / "adversaries.jsonl.gz").read_bytes()).hexdigest()
        != manifest["adversaries_sha256"]
    ):
        raise ValueError("adversary evidence changed")
    expected = [c["category"] for c in manifest["cases"]]
    if not expected:
        raise ValueError("empty adversary roster")
    seen = []
    results = []
    cases = []
    with gzip.open(out / "adversaries.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            seen.append(row["case"]["category"])
            cases.append(row["case"])
            if row["base_sha256"] != digest:
                raise ValueError("adversarial base log changed")
            # The evaluator only reads frames. Isolate the containers receiving
            # replacements without copying the unchanged simulator prefix.
            trajectory = dict(base["trajectory"])
            trajectory["tool_extra"] = dict(trajectory["tool_extra"])
            frames = trajectory["tool_extra"]["block_frames"][: row["frame_count"]]
            for i, frame in row["frame_updates"].items():
                frames[int(i)] = frame
            trajectory["tool_extra"]["block_frames"] = frames
            state = dict(base["final_state"])
            state["frame"] = row["final_frame"]
            result = BlockBuildEvaluator(require_budget=require_budget).score(
                Trajectory(**trajectory), state, Task.from_dict(base["task"])
            )
            results.append(result.success == row["case"]["actual"])
    if seen != expected:
        raise ValueError("incomplete adversary roster")
    if cases != manifest["cases"]:
        raise ValueError("adversary labels or reported verdicts changed")
    counts = dict(
        false_accepts=sum(not r["expected"] and r["actual"] for r in cases),
        false_rejects=sum(r["expected"] and not r["actual"] for r in cases),
        positives=sum(r["expected"] for r in cases),
        negatives=sum(not r["expected"] for r in cases),
    )
    if any(manifest[name] != value for name, value in counts.items()):
        raise ValueError("adversary reported counts changed")
    return dict(cases=len(results), exact=all(results))
