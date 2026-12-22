# Glossary

| Term | Meaning |
|---|---|
| family group | One of the twelve kinds of operation, with its own environment generator, missions and evaluator: `touch_in_order`, `organize`, `pour_manner`, `coloring`, `block_build`, `train_cargo`, `wandwork`, `jump_start`, `bookcase_shelves`, `box_modules`, `desk_lamp`, `paper_cut`. Code module paths stay `vifbench/families/<group>/`. |
| family | One version of a family group's operation or one of its difficulty levels; one row of the results tables. Twelve family groups give 22 families (Pour Manner and Train Cargo are one family each), each with a key such as `touch_in_order/object` or `bookcase_shelves/advanced`. |
| mission | What to do, independent of the environment: "press the cat, then the frog, then the duck". Objects are named by identity, never by position (except in Touch Spatial). |
| difficulty level | The basic or the advanced setting of a family group that has two, such as Bookcase Shelves basic and Bookcase Shelves advanced. |
| environment | One sampled layout: which objects, where, in which initial state, in which room. Generated from an environment seed. Code calls it a scene (`Scene`, `test_scene`, `heldout_scene`). |
| task | A mission in an environment. |
| test case | One test environment with K sibling missions it admits: K = 3, except K = 2 in Jump Start basic. Each sibling has its own video instruction; every rollout is judged against all of them. |
| sibling | Another mission of the same test case. Siblings are mutually exclusive: no rollout can fulfill two. |
| test environment | The environment the policy acts in. |
| instruction environment | The environment in which a video instruction is recorded; generated separately from the test environment. |
| video instruction | A video of a mission being carried out by the executing robot in an instruction environment; the only way the mission is given in the main benchmark. Never a training target. |
| oracle | A scripted solver with privileged access to the simulator. It records the training episodes and video instructions and checks that every test case can be solved. Never available to a policy. |
| admitted test case | A case the oracle can solve in all its siblings and whose siblings are exclusive. |
| evaluator (judge) | The program that decides whether a rollout fulfills a mission, from the simulator state over the whole rollout. |
| rollout | One execution of a task by the evaluated policy. |
| fulfills | A rollout fulfills a mission when the mission's success criterion holds over the rollout. |
| outcome | Exactly one of success (fulfills its own mission), confusion (fulfills a sibling's mission instead) or fail (none). The paper reports success rate and progress; confusion and fail are additional harness diagnostics. |
| progress | `completed / (required + wrong actions + invalidity)` for the instructed mission, in [0, 1] (except `bookcase_shelves`, `box_modules`, `desk_lamp`, and `paper_cut`, which use their family evaluator's score in `[0, 1]`); 1 exactly for a success. |
| strict | The share of test cases whose rollouts, one per sibling, all succeed (harness diagnostic logged under `appendix.strict` by `robovif-eval-report`). |
| unscored rollout | A rollout that could not be judged (crash, timeout, transport error). Rerun or reported apart, never a fail. |
| step budget | The fixed number of 20 Hz controls every rollout of a family runs: 3 x the 95th percentile of the oracle's length, at least 300. |
| settled, released | At rest at judgement time; no finger touches a movable object during the final settle, whatever the finger opening. Recorded end-state checks; they do not decide success ([evaluation.md](evaluation.md)). |
| held-out unit | Something kept out of training, such as a toy or an ordered pair of pieces. A mission that contains one is a held-out mission. |
| training-eligible | A mission without a held-out unit. |
| unseen combination | A training-eligible mission deliberately left out of training. |
| split | train, validation, heldout_scene (held-out environment), unseen_combination, heldout_mission; see [splits.md](splits.md). |
| environment seed | The number that generates a test case's environments (code: scene seed). |
| rollout seed | The repeat index when a policy runs several times on the same test case. |
| training seed | The seed of a training run of the evaluated method; `robovif-eval-report`'s recommended multi-seed protocol averages three, while the arXiv paper's main tables evaluate 1 training seed × 1 rollout seed. |
| result mission | A mission whose required outcome can be read from the final image alone. |
| process mission | A mission that needs the course of the video: a sequence mission (order or manner of actions) or an unknown-dynamics mission (how something is operated). |
| training example | A training episode together with its paired video instruction. |
| DART | Small injected perturbations during recording, with the oracle's recovery; about half of the training episodes of most families. |
| render contract | A version number that binds rendered media to the code and assets that rendered them. |
| vif-full | The main benchmark: every mission given as a video instruction by the executing robot. |
| vif-language-vs-video | A side benchmark in which the mission is given as one ordinary-language sentence (`mission_text`) instead of the video. |
| executing robot | The robot the policy controls: a Franka Panda with a parallel-jaw gripper, a suction cup (Bookcase Shelves, Paper Cut) or a pointer ball (Desk Lamp). |
| blind bound | The best success rate an instruction-blind method can reach: 1/K, that is 1/3 (1/2 in Jump Start basic). |
| policy view | How a family's 224 x 224 policy frame is made from the rendered frame, as in its training data: a native 224 x 224 render (`center_crop`), or the whole 640 x 512 frame resized (`full_frame_area`, `full_frame_box`). |
| certified runtime | The image built from `env/Dockerfile`, in which the step budgets were measured. Results from elsewhere are stamped `certified_runtime: false`. |
