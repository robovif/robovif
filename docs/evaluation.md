# Evaluation protocol and metrics

## What a policy sees

At test time a policy receives the video instruction of its sibling (the whole clip, 224 x 224 RGB at 20 fps) once
per rollout, then at each decision the front camera image (224 x 224 RGB, made from the rendered frame the way the
subfamily's training data was made) and the 24-D robot state. It never receives the mission, the case id, the sibling
index, the environment seed, object poses, the oracle or the evaluator's output.
There is no wrist camera. The exact contract is in [interface.md](interface.md).

## Rollouts

- A rollout starts from the test environment's initial state with a fresh policy state; nothing may carry over between
  rollouts, siblings or test cases.
- Every rollout runs exactly the subfamily's **step budget** of 20 Hz controls. There is no early end: when the
  policy stops (`stop_at`), the remaining controls hold zero deltas with the last gripper command. The budget is
  3 x the 95th percentile of the oracle's length over the subfamily's admitted test cases, at least 300; the
  siblings of a case share it.
- Simulated time advances only when a control is applied; it stands still while the policy computes.
- After the budget the evaluator judges the final state, together with checks over the whole rollout where the
  mission needs them. End-state checks (released, settled or at rest, returned to the holder or mat, Jump Start's
  1 mm clamp contact depth) are recorded with the judgement but do not count: a rollout that completes every required unit with no wrong action and no invalidity succeeds even if one of them fails.
- A physically invalid rollout (penetration beyond the limit, numerical blow-up) or an invalid action (wrong shape,
  non-finite values, values beyond +-1.5) ends there and is scored **fail**. Finite values inside +-1.5 are clipped
  to +-1.

## Outcomes

The evaluator returns, for each sibling, whether the rollout fulfills that sibling's mission. Siblings
are mutually exclusive, so each scored rollout has exactly one outcome:

- **success**: it fulfills its own (instructed) mission: every required unit done, no wrong action, not invalid;
- **confusion**: it fulfills a sibling's mission instead;
- **fail**: it fulfills none of them.

**Unscored** rollouts are those the evaluator could not judge: a crash of the harness, a wall-clock timeout (180 s
per policy request, 10,800 s per rollout under `vif-eval`), a transport error or a policy-side exception. They are
rerun from reset or reported apart, never counted as fails. A scored rollout is never rerun.

## Metrics

| Metric | Definition | Where |
|---|---|---|
| success rate | share of scored rollouts with outcome success | headline |
| confusion rate | share with outcome confusion | beside it |
| fail rate | share with outcome fail; success + confusion + fail = 1 | beside it |
| progress | `completed / (required + wrong actions + invalidity)` for the instructed mission, in [0, 1], where invalidity counts at most 1; 1.0 exactly when the rollout succeeds, 0 for an empty rollout | beside it |
| strict | share of test cases whose rollouts (one per sibling, same rollout seed) all succeed | appendix |
| confusion matrix | K x K per test case: row = instructed sibling, column = fulfilled sibling | optional |

Progress per family: touch, the presses that are right and in order before the first error; organize, objects in
their assigned places; bridge, castle and train_cargo, pieces correctly placed and supported; pour, cups filled in
order in the requested manner; coloring, requested regions painted with the requested shade; route, stones passed on
the right side, in order; circling, targets completed in order; Jump Start, clamps placed correctly in order before
the first error; the four furniture families, the family evaluator's own score (bookcase positions with half credit
one hole off, box cells net of breakage, paper graded per cutout, lamp a continuous closeness).

A policy that ignores the instruction can fulfill at most one fixed sibling of each case: its success rate is bounded
by 1/K (the blind bound), 1/3 everywhere except 1/2 in Jump Start basic. This bound is stated, not run.

## Quick and full evaluation

- **Full eval**, per subfamily: the first 50 test cases of each reported split (held-out environment, held-out
  mission, and unseen combination where the subfamily has it; Jump Start's held-out splits have 100 cases, of which
  the first 50 are used) x K siblings x 3 rollout seeds. Intervals: Wilson over rollouts, bootstrap over
  test cases, computed from `rollouts.jsonl` (`vif-eval` and `vif-eval-report` do not compute them yet).
- **Quick eval** (`vif-eval --quick`): the first 10 test cases of the held-out environment and held-out mission
  splits, one rollout seed (60 rollouts per subfamily, 40 in Jump Start basic). It is a fixed subset of the full eval.
- The validation split selects checkpoints and is never reported. The held-out mission split is never used to select
  anything.

For a policy whose output does not depend on the rollout seed (for example zero-noise sampling that ignores the seed),
the three rollout seeds repeat the same rollout under OSMesa rendering; such a run may use one rollout seed per
training seed. A server declares this with `deterministic: true` in its `/health` reply, and `run.json` records it.
A policy that samples with the seed (such as `examples.random_policy:RandomPolicy`) does not qualify.

## Reporting

`vif-eval` writes `run.json` (command, policy identity, case plan, versions, render backend, kernel settings,
hardware), an append-only `rollouts.jsonl` (one row per rollout, schema `vif.results.v1`) and `summary.json` (per
subfamily and split: success, confusion and fail rates, mean progress, counts, unscored rollouts).

Reported cells are the mean over **three training seeds**, as percentages, with mean progress, confusion and fail
beside the success rate; the spread across training seeds goes to the appendix. `vif-eval-report` computes them:

```bash
vif-eval-report results/seed0 results/seed1 results/seed2 --json results/table.json
```

It refuses runs whose policy names, cases, clips or code versions differ, fewer than three training seeds, and runs
that are not headline-eligible (for example generated rather than frozen test cases, or rows from an uncertified
runtime); `--allow-incomplete` prints the
same table marked as a draft. It compares policy names, not their arguments: give each configuration its own name.

## Access rules

Allowed for training: the released training and validation datasets ([data.md](data.md)), including pairing clean
training episodes of the same mission as one's own training technique (say so). Not allowed at test time: weight
updates, reward, the oracle, privileged simulator state, the mission sentence (`mission_text`) or anything in the
frozen test-case files beyond what the harness delivers. Methods that train on oracle-derived labels (for example
subtask annotations) are reported apart and labelled privileged. The training data carry no step structure (no step
boundaries, targets, contact or grasp events, phase labels or evaluator timings); a method that segments its data does
so from the public signals or with its own models, and says so.
