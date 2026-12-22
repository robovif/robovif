# Evaluation protocol and metrics

## What a policy sees

At test time a policy receives the video instruction of its sibling (the whole clip, 224 x 224 RGB at 20 fps) once
per rollout, then at each decision the front camera image (224 x 224 RGB, made from the rendered frame the way the
family's training data was made) and the 24-D robot state. It never receives the mission, the case id, the sibling
index, the environment seed, object poses, the oracle or the evaluator's output.
There is no wrist camera. The exact contract is in [interface.md](interface.md).

## Rollouts

- A rollout starts from the test environment's initial state with a fresh policy state; nothing may carry over between
  rollouts, siblings or test cases.
- Every rollout runs exactly the family's **step budget** of 20 Hz controls. There is no early end: when the
  policy stops (`stop_at`), the remaining controls hold zero deltas with the last gripper command. The budget is
  3 x the 95th percentile of the oracle's length over the family's admitted test cases, at least 300; the
  siblings of a case share it.
- Simulated time advances only when a control is applied; it stands still while the policy computes.
- After the budget the evaluator judges the final state, together with trajectory checks where the mission requires
  them. Non-critical end-state checks (such as final resting settle or returning a tool to its holder or mat) are
  recorded with the judgement without failing a rollout that completes every required unit with no wrong action and no
  physics invalidity. Releasing all placed parts is required for success on `bookcase_shelves`, `box_modules`, and
  `paper_cut`; dropping the wand in Wandwork is a process failure; and contact penetration beyond the 20 mm
  policy-evaluation limit is physics-invalid.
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
per policy request, 10,800 s per rollout under `robovif-eval`), a transport error or a policy-side exception. They are
rerun from reset or reported apart, never counted as fails. A scored rollout is never rerun.

## Metrics

The arXiv paper's main tables report **Success rate** and **Progress** (scaled 0–100%). The evaluation harness
(`robovif-eval` and `robovif-eval-report`) additionally logs sibling cross-scoring diagnostics (`confusion_rate`,
`fail_rate`, and `appendix.strict`) for deeper error analysis.

| Metric | Definition | Scope |
|---|---|---|
| success rate | share of scored rollouts with outcome success | paper main tables & harness summary |
| progress | `completed / (required + wrong actions + invalidity)` for the instructed mission, in [0, 1], where invalidity counts at most 1 (except `bookcase_shelves`, `box_modules`, `desk_lamp`, and `paper_cut`, which use their family evaluator's score in `[0, 1]`); 1.0 exactly when the rollout succeeds, 0 for an empty rollout | paper main tables & harness summary |
| confusion rate | share with outcome confusion | harness diagnostic (`robovif-eval` / `robovif-eval-report`) |
| fail rate | share with outcome fail; success + confusion + fail = 1 | harness diagnostic (`robovif-eval` / `robovif-eval-report`) |
| strict | share of test cases whose rollouts (one per sibling, same rollout seed) all succeed | harness diagnostic (`appendix.strict` in `robovif-eval-report`) |
| confusion matrix | K x K per test case: row = instructed sibling, column = fulfilled sibling | optional diagnostic (computable from `rollouts.jsonl`) |

Progress per family group: touch, the presses that are right and in order before the first error; `organize/copy_placement`, objects in their assigned receptacles; `organize/desk_zones`, objects moved into their assigned zones (excluding objects already starting in their assigned zone from the progress denominator); bridge, castle and train_cargo, pieces correctly placed and supported; pour, cups filled in order in the requested manner; coloring, requested regions painted with the requested shade; route, stones passed on the right side, in order; circling, targets completed in order; Jump Start, clamps placed correctly in order before the first error; `bookcase_shelves`, `box_modules`, `desk_lamp`, and `paper_cut`, each family evaluator's own score in `[0, 1]` (bookcase positions with half credit one hole off, box cells net of breakage, paper graded per cutout, lamp a continuous closeness).

A policy that ignores the instruction can fulfill at most one fixed sibling of each case: its success rate is bounded
by 1/K (the blind bound), 1/3 everywhere except 1/2 in Jump Start basic. This bound is stated, not run.

## Quick and full evaluation

- **Full eval (recommended multi-seed harness protocol)**, per family: the first 50 test cases of each reported split
  (held-out environment, held-out mission, and unseen combination where the family has it; Jump Start's held-out splits
  have 100 cases, of which the first 50 are used) x K siblings x 3 rollout seeds across 3 training seeds. Intervals:
  Wilson over rollouts, bootstrap over test cases, computed from `rollouts.jsonl` (`robovif-eval` and
  `robovif-eval-report` do not compute them yet).
- **Paper protocol note:** The arXiv paper's main tables report **Success rate** and **Progress** using **1 training
  seed × 1 rollout seed** (`50 × K = 150` rollouts per split; `100` for `jump_start/basic`) evaluated at the **last
  saved checkpoint**. To aggregate 1-seed runs with `robovif-eval-report`, pass `--allow-incomplete`.
- **Quick eval** (`robovif-eval --quick`): the first 10 test cases of the held-out environment and held-out mission
  splits, one rollout seed (60 rollouts per family, 40 in Jump Start basic). It is a fixed subset of the full eval.
- The validation split selects checkpoints and is never reported. The held-out mission split is never used to select
  anything.

For a policy whose output does not depend on the rollout seed (for example zero-noise sampling that ignores the seed),
the three rollout seeds repeat the same rollout under OSMesa rendering; such a run may use one rollout seed per
training seed. A server declares this with `deterministic: true` in its `/health` reply, and `run.json` records it.
A policy that samples with the seed (such as `examples.random_policy:RandomPolicy`) does not qualify.

## Reporting

`robovif-eval` writes `run.json` (command, policy identity, case plan, versions, render backend, kernel settings,
hardware), an append-only `rollouts.jsonl` (one row per rollout, schema `vif.results.v1`) and `summary.json` (per
family and split: success, confusion and fail rates, mean progress, counts, unscored rollouts).

Under the harness's **recommended multi-seed reporting protocol**, `robovif-eval-report` (alias `vif-eval-report`)
averages **three training seeds** (× three rollout seeds) as percentages, outputting success rate and mean progress
alongside harness diagnostics (`confusion_rate`, `fail_rate`, per-seed spread, and `appendix.strict` in `--json`
output):

```bash
robovif-eval-report results/seed0 results/seed1 results/seed2 --json results/table.json
```

It refuses runs whose policy names, cases, clips or code versions differ, any count other than three distinct training
seeds, and runs built from generated rather than frozen test cases or an uncertified runtime; `--allow-incomplete`
prints the same table marked as a draft (and is used when aggregating 1-seed runs matching the arXiv paper's protocol).
It compares policy names, not their arguments: give each configuration its own name.

## Access rules

Allowed for training: the released training and validation datasets ([data.md](data.md)), including pairing clean
training episodes of the same mission as one's own training technique (say so). Not allowed at test time: weight
updates, reward, the oracle, privileged simulator state, the mission sentence (`mission_text`) or anything in the
frozen test-case files beyond what the harness delivers. Methods that train on oracle-derived labels (for example
subtask annotations) are reported apart and labelled privileged. The training data carry no step structure (no step
boundaries, targets, contact or grasp events, phase labels or evaluator timings); a method that segments its data does
so from the public signals or with its own models, and says so.
