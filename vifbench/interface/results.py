"""Append-only rollout results and the training-seed report."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from typing import Mapping

SCHEMA = "vif.results.v1"
OUTCOMES = ("success", "confusion", "fail")


def _siblings(group):
    """K for a "family/subfamily/split" group or a "family/subfamily" key."""
    from .suite import siblings

    parts = group.split("/")
    return siblings("/".join(parts[:2]))


def outcome_of(fulfilled, sibling):
    if fulfilled is None:
        return None
    if len(fulfilled) < 2 or type(sibling) is not int or not 0 <= sibling < len(fulfilled):
        raise ValueError("outcome requires one result per sibling (K >= 2) and a sibling index below K")
    return "success" if fulfilled[sibling] else "confusion" if any(fulfilled) else "fail"


def _canonical(value):
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def digest(value):
    payload = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rollout_row(*, key, split, scene_seed, case_uid, sibling, rollout_seed,
                training_seed, status, outcome, fulfilled, progress, controls_used,
                step_budget, policy_decisions=0, case_source="frozen", clip_sha256=None,
                initial_state_sha256=None, final_state_sha256=None, trace_sha256=None,
                versions=None, wall_s=0.0, policy_s=0.0, **optional_fields):
    family, subfamily = key.split("/", 1)
    if outcome is not None and outcome not in OUTCOMES:
        raise ValueError(f"unknown rollout outcome: {outcome!r}")
    row = dict(schema=SCHEMA, key=key, family=family, subfamily=subfamily,
               split=split, scene_seed=int(scene_seed), case_uid=case_uid,
               sibling=int(sibling), rollout_seed=int(rollout_seed),
               training_seed=training_seed, status=status, outcome=outcome,
               fulfilled=fulfilled, progress=progress, controls_used=int(controls_used),
               step_budget=int(step_budget), policy_decisions=policy_decisions,
               case_source=case_source, clip_sha256=clip_sha256,
               initial_state_sha256=initial_state_sha256,
               final_state_sha256=final_state_sha256, trace_sha256=trace_sha256,
               versions={**(versions or {}), "schema": SCHEMA},
               wall_s=float(wall_s), policy_s=float(policy_s))
    row.update({key: value for key, value in optional_fields.items() if value is not None})
    return row


def append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _group(row):
    key = row.get("key") or f"{row['family']}/{row['subfamily']}"
    return f"{key}/{row['split']}"


def _latest(rows):
    latest = {}
    for row in rows:
        identity = (_group(row), row["scene_seed"], row["sibling"], row["rollout_seed"])
        if identity not in latest or latest[identity].get("outcome") is None:
            latest[identity] = row
    return list(latest.values())


def _aggregate(rows, scheduled, k=3):
    scored = [row for row in rows if row.get("outcome") is not None]
    counts = Counter(row["outcome"] for row in scored)
    unknown = set(counts) - set(OUTCOMES)
    if unknown:
        raise ValueError(f"unknown rollout outcomes: {sorted(unknown)}")
    unscored = Counter(row.get("status", "unknown") for row in rows if row.get("outcome") is None)
    missing = max(0, scheduled - len(rows))
    if missing:
        unscored["not_run"] += missing
    progress = [float(row["progress"]) for row in scored if row.get("progress") is not None]
    triples = defaultdict(dict)
    sources = {}
    for row in rows:
        case_id = row.get("case_uid") or row["scene_seed"]
        triples[(case_id, row["rollout_seed"])][row["sibling"]] = row.get("outcome")
        sources[case_id] = row.get("case_source", "unknown")
    complete_triples = [triple for triple in triples.values()
                        if set(triple) == set(range(k)) and all(triple.values())]
    strict = (sum(all(outcome == "success" for outcome in triple.values())
                  for triple in complete_triples) / len(complete_triples)) if complete_triples else None
    return dict(scheduled=scheduled, scored=len(scored), unscored=sum(unscored.values()),
                unscored_by_status=dict(sorted(unscored.items())),
                **{outcome: counts[outcome] for outcome in OUTCOMES},
                **{f"{outcome}_rate": counts[outcome] / len(scored) if scored else None
                   for outcome in OUTCOMES},
                mean_progress=mean(progress) if progress else None, n_progress=len(progress),
                appendix={"strict": strict, "n_strict": len(complete_triples)},
                case_sources=dict(Counter(sources.values())))


def summarize(rows, scheduled, *, selection_partial=False):
    rows = _latest(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[_group(row)].append(row)
    if isinstance(scheduled, Mapping):
        scheduled_by_group = {key: int(value) for key, value in scheduled.items()}
        if set(groups) - set(scheduled_by_group):
            raise ValueError("rollout results contain an unscheduled subfamily or split")
        total = sum(scheduled_by_group.values())
    else:
        total = int(scheduled)
        scheduled_by_group = {key: len(value) for key, value in groups.items()}
        if len(groups) == 1:
            scheduled_by_group[next(iter(groups))] = total
    if total < len(rows) or any(value < len(groups[key]) for key, value in scheduled_by_group.items()):
        raise ValueError("results exceed the scheduled rollout count")
    by_key_split = {key: _aggregate(groups[key], value, _siblings(key))
                    for key, value in scheduled_by_group.items()}
    scored = sum(row.get("outcome") is not None for row in rows)
    complete = scored == total
    splits = {key.rsplit("/", 1)[-1] for key in scheduled_by_group}
    initial_state_mismatches = sum(row.get("initial_state_match") is False for row in rows)
    render_contract_mismatches = sum(row.get("render_contract_match") is False for row in rows)
    uncertified = sum(row.get("certified_runtime") is False for row in rows)
    return dict(schema=SCHEMA, scheduled=total, scored=scored, unscored=total - scored,
                complete=complete,
                headline_eligible=(complete and bool(rows) and not selection_partial
                                   and initial_state_mismatches == render_contract_mismatches == uncertified == 0
                                   and not splits.intersection(("train", "validation"))
                                   and all(row.get("case_source") == "frozen" for row in rows)),
                initial_state_mismatches=initial_state_mismatches,
                render_contract_mismatches=render_contract_mismatches,
                uncertified_runtime_rollouts=uncertified,
                selection_partial=bool(selection_partial), by_key_split=by_key_split)


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _policy_name(run):
    policy = run.get("policy") or run.get("policy_identity") or {}
    if isinstance(policy, str):
        return policy
    if not isinstance(policy, Mapping):
        raise ValueError("run.json has an invalid policy identity")
    model = policy.get("model")
    name = policy.get("name") or (model.get("name") if isinstance(model, Mapping) else None)
    if not name:
        raise ValueError("run.json is missing the policy name")
    return name


def _case_sets(run):
    plan = run.get("plan")
    if not isinstance(plan, Mapping) or not plan:
        raise ValueError("run.json is missing per-subfamily case sets")
    result = {}
    for key, entry in plan.items():
        seeds = entry.get("seeds") if isinstance(entry, Mapping) else entry
        if (not isinstance(seeds, list) or any(type(seed) is not int or seed < 0 for seed in seeds)
                or len(seeds) != len(set(seeds))):
            raise ValueError(f"invalid case set for {key}")
        result[key] = sorted(seeds)
    return result


def _row_case_sets(rows):
    result = defaultdict(set)
    for row in rows:
        try:
            result[_group(row)].add((row["scene_seed"], row["case_uid"],
                                    row["sibling"], row["clip_sha256"]))
        except (KeyError, TypeError) as exc:
            raise ValueError("rollouts.jsonl has an invalid test case identity") from exc
    return dict(result)


def _report_identity(run, rows):
    versions = run.get("versions", {})
    if (not isinstance(versions, Mapping) or "code" not in versions
            or "render_contract" not in versions or "rollout_seeds" not in run):
        raise ValueError("run.json is missing code, render contract or rollout seeds")
    seeds = run["rollout_seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("run.json has invalid rollout seeds")
    return (_policy_name(run), _case_sets(run), versions, run.get("condition"),
            run.get("seed_rule"), seeds, _row_case_sets(rows))


def report(dirs, allow_incomplete=False):
    if not dirs:
        raise ValueError("at least one result directory is required")
    loaded = []
    for directory in dirs:
        root = Path(directory)
        with (root / "rollouts.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        loaded.append((_read(root / "run.json"), _read(root / "summary.json"), rows))
    baseline = _report_identity(loaded[0][0], loaded[0][2])
    training_seeds = [run.get("training_seed") for run, _, _ in loaded]
    if any(type(seed) is not int or seed < 0 for seed in training_seeds):
        raise ValueError("result directories must have nonnegative integer training_seed values")
    draft_reasons = []
    if len(training_seeds) != 3 or len(set(training_seeds)) != 3:
        draft_reasons.append("expected exactly three distinct training seeds; "
                             f"got {len(set(training_seeds))} in {len(training_seeds)} directories")
    for run, summary, rows in loaded:
        if _report_identity(run, rows) != baseline:
            raise ValueError("cannot mix policy names, case identities, versions, conditions, "
                             "seed rules or rollout seeds")
        if set(summary.get("by_key_split", {})) != set(baseline[1]):
            raise ValueError("summary subfamilies and splits differ from the run plan")
        expected = {key: len(seeds) * _siblings(key) * len(run["rollout_seeds"])
                    for key, seeds in baseline[1].items()}
        if summary.get("scheduled") != sum(expected.values()):
            raise ValueError("summary scheduled count differs from the run plan")
        for key, group in summary["by_key_split"].items():
            if (group.get("scheduled") != expected[key]
                    or any(type(group.get(name)) is not int or group[name] < 0
                           for name in ("scored", "unscored"))
                    or group["scored"] + group["unscored"] != expected[key]):
                raise ValueError(f"summary rollout counts differ from the run plan for {key}")
        if any(summary.get(name) != sum(group[name] for group in summary["by_key_split"].values())
               for name in ("scored", "unscored")):
            raise ValueError("summary total rollout counts differ from its subfamilies and splits")
    if any(not summary.get("headline_eligible", False) for _, summary, _ in loaded):
        draft_reasons.append("one or more summaries are not headline eligible")
    if any(not summary.get("complete", False) or any(group["unscored"]
           for group in summary["by_key_split"].values()) for _, summary, _ in loaded):
        draft_reasons.append("one or more result directories have incomplete results")
    if draft_reasons and not allow_incomplete:
        raise ValueError("; ".join(draft_reasons) + "; requires allow_incomplete=True")
    main, appendix = {}, {}
    for key in baseline[1]:
        per_seed = []
        for run, summary, _ in loaded:
            group = summary["by_key_split"][key]
            per_seed.append({"training_seed": run["training_seed"], **group})
        main[key] = {}
        for target, source in (("success", "success_rate"), ("confusion", "confusion_rate"),
                               ("fail", "fail_rate"), ("progress", "mean_progress")):
            values = [group[source] for group in per_seed if group.get(source) is not None]
            main[key][target] = round(100 * mean(values), 1) if values else None
        appendix[key] = {"per_seed": per_seed}
    result = dict(schema=SCHEMA, policy=baseline[0], by_key_split=main,
                  appendix={"training_seeds": training_seeds, "by_key_split": appendix})
    if draft_reasons:
        result.update(draft=True, draft_reasons=draft_reasons)
    return result
