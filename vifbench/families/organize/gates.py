"""Adversarial state-log fixtures, separate from the contact-oracle gate.

These exercise final-result semantics and history validation. They do not claim
that a physical adversary was run. The CI report labels them synthetic.
"""

import copy
import numpy as np
from .geometry import target_positions, object_bounds
from .evaluator import OrganizeEvaluator


def correct_states(task):
    targets = target_positions(task.test_scene, task.mission)
    state = dict(
        objects=[
            dict(
                id=n,
                pos=list(p),
                rotation=np.eye(3).tolist(),
                linear_speed=0.0,
                angular_speed=0.0,
            )
            for n, p in targets.items()
        ],
        fixture_origin=task.test_scene.table["fixture_origin"],
        fixture_rotation=np.diag([-1.0, -1.0, 1.0]).tolist(),
        gripper_released=True,
        finger_object_contact=False,
        robot_object_contact=False,
    )
    return [dict(copy.deepcopy(state), time=i * 0.05) for i in range(12)]


def evaluator_gate(case):
    ev = OrganizeEvaluator()
    fp = fn = neg = pos = 0
    failures = []
    fixture_count = 0

    def check(label, states, expected):
        nonlocal fp, fn, neg, pos, fixture_count
        fixture_count += 1
        for task, want in zip(case.tasks, expected):
            got = bool(ev.score(states, states[-1], task).success)
            if want:
                pos += 1
                fn += int(not got)
            else:
                neg += 1
                fp += int(got)
            if want != got:
                failures.append(
                    dict(
                        fixture=label,
                        want=want,
                        got=got,
                        assignment=task.mission["assignment"],
                    )
                )

    for i, t in enumerate(case.tasks):
        expected = [i == j for j in range(3)]
        good = correct_states(t)
        check(f"correct_{i}", good, expected)
        perturbed = copy.deepcopy(good)
        for s in perturbed:
            for o in s["objects"]:
                o["pos"][0] += 0.0002
        check(f"perturbed_correct_{i}", perturbed, expected)
        retry = [
            dict(copy.deepcopy(good[0]), time=-0.10),
            dict(copy.deepcopy(good[0]), time=-0.05),
        ] + copy.deepcopy(good)
        retry[0]["objects"][0]["pos"][0] += 1.0
        check(f"retry_{i}", retry, expected)
        for label in (
            "undone",
            "knocked",
            "missing",
            "duplicate",
            "held",
            "palm_contact",
            "moving",
            "short",
            "gap",
            "boundary",
            "random",
            "rotation",
        ):
            states = copy.deepcopy(good)
            if label in ("undone", "knocked", "random"):
                states[-1]["objects"][0]["pos"][0] += 1.0
            if label == "missing":
                states[-1]["objects"].pop()
            if label == "duplicate":
                states[-1]["objects"][0]["id"] = states[-1]["objects"][1]["id"]
            if label == "held":
                states[-1]["finger_object_contact"] = True
            if label == "palm_contact":
                states[-1]["robot_object_contact"] = True
            if label == "moving":
                states[-1]["objects"][0]["angular_speed"] = 0.051
            if label == "short":
                states = states[-5:]
            if label == "gap":
                states.pop(5)
            if label == "rotation":
                states[-1]["objects"][0]["rotation"] = np.zeros((3, 3)).tolist()
            if label == "boundary":
                o = states[-1]["objects"][0]
                dest = t.mission["assignment"][o["id"]]
                f = next(f for f in t.test_scene.table["fixtures"] if f["id"] == dest)
                if t.mission["mission_type"] == "desk_zones":
                    lo, hi = object_bounds(
                        o,
                        t.mission["mission_type"],
                        [*f["origin"], 0],
                        np.diag([-1.0, -1.0, 1.0]),
                    )
                    # Reading-frame left edge crossed by 0.1 mm.
                    o["pos"][0] += lo[0] - f["rect"][0] + 0.0001
                else:
                    lo, hi = object_bounds(o, t.mission["mission_type"])
                    edge = f["xy"][0] + (
                        f["usable_radius"]
                        if "usable_radius" in f
                        else f["inner_half"][0]
                    )
                    o["pos"][0] += edge + 0.0001 - hi[0]
            check(f"{label}_{i}", states, [False] * 3)
    return dict(
        kind="synthetic_state_logs",
        fixtures=fixture_count,
        positive_judgments=pos,
        negative_judgments=neg,
        false_accepts=fp,
        false_rejects=fn,
        failures=failures,
    )
