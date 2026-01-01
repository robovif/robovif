"""Continuous lamp missions supported by recorded physical oracle commands.

The archive supplies reachability witnesses, not a lattice of held-out units.
Draw a height and beam direction, reject the union of training success regions,
then require a recorded command whose measured outcome fulfills the new goal.
Generation never starts a simulator. The frozen training manifest reconstructs
source training references; it does not certify external kept episode files.
"""
from __future__ import annotations

import copy
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .common import (HEAD_OWN_SCORE_FLOOR, axis_from_azimuth_elevation,
                     head_azimuth_elevation, head_d0, head_pose, head_tau)

MANIFEST_PATH = Path(__file__).with_name("training_source_manifest.json")
SAMPLER_VERSION = "continuous_head_v1"
CASE_COUNTS = {"validation": 30, "heldout_scene": 50, "heldout_mission": 50}
SEED_STARTS = {"train": 10000, "validation": 10600,
               "heldout_scene": 11000, "heldout_mission": 12000}


@lru_cache(maxsize=2)
def source_library(profile: str) -> dict[str, Any]:
    from .shape import GOALBANK_PATHS, _load_goalbank

    path = GOALBANK_PATHS[profile]
    manifest = json.loads(MANIFEST_PATH.read_text())["profiles"][profile]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["bank_sha256"]:
        raise ValueError("lamp training source changed; rebuild and audit its manifest")
    bank = _load_goalbank(str(path))
    records, heights, axes = [], [], []
    for seed, row in sorted(bank["test_cases"].items(), key=lambda item: int(item[0])):
        for index, entry in enumerate(row["tasks"]):
            record = copy.deepcopy(entry)
            record["source_reference"] = [int(seed), index]
            h, axis = head_pose(record["achieved_deg"])
            records.append(record)
            heights.append(h)
            axes.append(axis)
    by_reference = {tuple(row["source_reference"]): row for row in records}
    training = [by_reference[tuple(ref)] for ref in manifest["source_references"]]
    training_goals = [row["goal_head"] for row in training]
    return {
        "records": records, "heights": np.asarray(heights),
        "axes": np.asarray(axes), "training": training,
        "training_heights": np.asarray([g["height_mm"] for g in training_goals]),
        "training_axes": np.asarray([axis_from_azimuth_elevation(
            g["azimuth_deg"], g["elevation_deg"]) for g in training_goals]),
        "bank_sha256": digest,
    }


def outside_training(goal: dict[str, float], profile: str) -> bool:
    """Outside each trained goal's 30 mm AND 15 degree success region.

    At least one scored component must exceed tolerance for EACH training
    goal. Requiring both would incorrectly discard height-only or beam-only
    mission changes. Exact tolerance boundaries remain training-near.
    """
    library = source_library(profile)
    tau_h, tau_b = head_tau(profile)
    axis = np.asarray(axis_from_azimuth_elevation(
        goal["azimuth_deg"], goal["elevation_deg"]))
    near = ((np.abs(library["training_heights"] - goal["height_mm"]) <= tau_h + 1e-9)
            & (library["training_axes"] @ axis >= np.cos(np.radians(tau_b)) - 1e-12))
    from vifbench.families import furniture_reservation as reservation
    if reservation.enabled():
        near &= np.asarray([reservation.lamp_allowed(row['goal_head'], profile, 'train')
                            for row in library['training']], dtype=bool)
    return not bool(near.any())


def _compatible(a: dict[str, Any], b: dict[str, Any], profile: str) -> bool:
    from .common import head_distinguishable, head_errors

    ha, aa = head_pose(a["achieved_deg"])
    hb, ab = head_pose(b["achieved_deg"])
    ga, gb = a["goal_head"], b["goal_head"]
    goal_errors = head_errors(ga["height_mm"], axis_from_azimuth_elevation(
        ga["azimuth_deg"], ga["elevation_deg"]), gb)
    # Closed success regions can share their boundary at exactly 2 tau.
    disjoint = max(err / tau for err, tau in zip(goal_errors, head_tau(profile))) > 2.0 + 1e-9
    return (disjoint
            and head_distinguishable(ha, aa, b["goal_head"], profile)
            and head_distinguishable(hb, ab, a["goal_head"], profile))


def sample_entries(seed: int, profile: str, mode: str, *, attempt: int = 0) -> list[dict[str, Any]]:
    """K=3 exclusive missions; new scenes reuse exact trained goals.

    Held-out draws are continuous: uniform height over the archive's vertical
    extent (with 10 mm padding), uniform planar angle on easy, uniform sphere
    direction on hard. Conditioning on a measured oracle witness bounds this
    release's supported reachable domain. There is no finite held-out pool.
    """
    library = source_library(profile)
    rng = np.random.default_rng(np.random.SeedSequence([199, int(seed),
        0 if profile == "easy" else 1, int(attempt)]))
    selected: list[dict[str, Any]] = []
    training = library['training']
    from vifbench.families import furniture_reservation as reservation
    reserved = reservation.enabled()
    if reserved:
        training = [entry for entry in training
                    if reservation.lamp_allowed(entry['goal_head'], profile, 'train')]
    if mode in ('validation', 'heldout_scene'):
        from vifbench.families.recorded_goals import goals, lamp_key
        covered = goals('desk_lamp', profile)
        training = [entry for entry in training if lamp_key(entry['goal_head']) in covered]
        if len(training) < 3:
            raise ValueError('fewer than three recorded lamp goals')
    tau_h, tau_b = head_tau(profile)
    floors = np.asarray(head_d0(profile))
    for _ in range(30000):
        if mode != "heldout_mission":
            entry = copy.deepcopy(training[int(rng.integers(len(training)))])
        else:
            height = float(rng.uniform(library["heights"].min() - 10.0,
                                       library["heights"].max() + 10.0))
            if profile == "easy":
                angle = float(rng.uniform(-np.pi, np.pi))
                axis = np.array([np.cos(angle), 0.0, np.sin(angle)])
            else:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
            azimuth, elevation = head_azimuth_elevation(axis)
            goal = {"height_mm": height, "azimuth_deg": azimuth,
                    "elevation_deg": elevation}
            if reserved and not reservation.lamp_allowed(goal, profile, mode):
                continue
            if not outside_training(goal, profile):
                continue
            uh = np.abs(library["heights"] - height) / tau_h
            ub = np.degrees(np.arccos(np.clip(library["axes"] @ axis, -1.0, 1.0))) / tau_b
            scores = np.exp(-np.sum(np.maximum(
                np.column_stack((uh, ub)) - floors, 0.0) ** 2, axis=1) / 4.0)
            admissible = (np.maximum(uh, ub) <= 1.0 - 1e-9) & (scores >= HEAD_OWN_SCORE_FLOOR)
            if not admissible.any():
                continue
            # Best recorded witness; archive order breaks ties deterministically.
            witness = int(np.argmax(np.where(admissible, scores, -1.0)))
            entry = copy.deepcopy(library["records"][witness])
            entry["goal_head"] = goal
            entry["goal_sampling"] = SAMPLER_VERSION
        if all(_compatible(entry, other, profile) for other in selected):
            selected.append(entry)
        if len(selected) == 3:
            return selected
    raise RuntimeError(f"lamp cannot sample exclusive {mode} missions: {profile}, seed {seed}")


def training_counts(profile: str) -> dict[str, Any]:
    library = source_library(profile)
    goals = [row["goal_head"] for row in library["training"]]
    semantic = {(g["height_mm"],
                 0.0 if abs(g["elevation_deg"]) == 90.0 else g["azimuth_deg"],
                 g["elevation_deg"]) for g in goals}
    return {"source_training_entries": len(goals), "distinct_training_missions": len(semantic),
            "raw_goal_triples": len({json.dumps(g, sort_keys=True) for g in goals}),
            "bank_sha256": library["bank_sha256"],
            "external_kept_episode_audit": False}
