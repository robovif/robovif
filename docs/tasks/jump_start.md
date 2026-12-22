# Jump Start (basic and advanced)

Keys `jump_start/basic` and `jump_start/advanced` (level variable `VIF_JUMP_START_LEVEL=easy|hard`, set by
`robovif-eval`). Class: process, sequence.

**Read from the video:** which car is flat and which is the donor. The roles show only in the order in which the
four cable clamps go onto the battery posts, because the final placement is the same for either assignment.
**Do:** take each spring clamp from its holder and clamp it onto the right post, in the right order.

**Environment.** Two (basic) or three (advanced) model cars with identical batteries are parked side by side, each in
its own body colour, with a pair of jumper cables whose red and black clamps rest in holders. The clamps are free
bodies with passive spring jaws that hold by real contact. The cars are rearranged between the instruction environment
and the test environment.

**Mission.** An ordered pair of cars (flat, donor). With two cars only two missions exist, so a basic test case has
K = 2 siblings; an advanced test case has K = 3.

**Success.** The clamps go on in the jump-start order: red on the flat car's plus post, red on the donor's plus
post, black on the donor's minus post, black on the flat car's minus post. The evaluator reads native contacts at
every 2 ms physics step; a clamp touching a wrong post, a clamp removed once placed, or a wrong order fails. At the
end every clamp sits on its post gripped by both jaws of its own spring and the gripper holds nothing. A contact gap
shorter than 100 ms is not a removal. **Progress:** the clamps placed correctly in order before the first error, as a
fraction of the four.

**Held out.** Six body colours; the three colour pairs among the first three colours never appear together in
training. A basic held-out mission uses one of those pairs; an advanced held-out mission uses those three colours.
Held-out environments use two parking templates that training never uses.

**Splits (basic)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10899 | 900 |
| validation | 10900-10944 | 45 |
| heldout_scene | 20000-20099 | 100 |
| unseen_combination | none |  |
| heldout_mission | 30000-30099 | 100 |

**Splits (advanced)** (environment seeds, inclusive):

| Split | Seeds | Cases |
|---|---|---:|
| train | 10000-10599 | 600 |
| validation | 10900-10929 | 30 |
| heldout_scene | 20000-20099 | 100 |
| unseen_combination | none |  |
| heldout_mission | 30000-30099 | 100 |

**Step budget:** 2,688 controls (basic), 2,733 controls (advanced).

**Policy view.** This family group renders 640 x 512; the policy frame is the whole frame resized to 224 x 224 with
`cv2.INTER_AREA`, as in its training data.

**Code.** `vifbench/families/jump_start/` (generator, oracle, evaluator, split, `budgets.py`).
