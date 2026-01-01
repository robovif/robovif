# Families and subfamilies

One page per subfamily, or per family where its basic and advanced subfamilies share a page. Every page follows the
same outline: what the policy must read from the video and do, the environments, the success criterion, what is held
out, the splits, the step budget and where the code lives. Terms are defined in the [glossary](../glossary.md); the
split windows are collected in [splits.md](../splits.md).

| Page | Keys | Class | Budget (controls) | K |
|---|---|---|---:|---:|
| [Touch Object](touch_object.md) | `touch_in_order/object` | process, sequence | 884 | 3 |
| [Touch Spatial](touch_spatial.md) | `touch_in_order/spatial` | process, sequence | 860 | 3 |
| [Organize, copy the placement](organize_copy_placement.md) | `organize/copy_placement` | result | 2,085 | 3 |
| [Organize, desk zones](organize_desk_zones.md) | `organize/desk_zones` | result | 2,735 | 3 |
| [Pour Manner](pour_manner.md) | `pour_manner/pour_tea` | process, sequence | 2,175 | 3 |
| [Coloring](coloring.md) | `coloring/basic`, `coloring/advanced` | result | 864, 1,455 | 3 |
| [Block Build, bridge](block_build_bridge.md) | `block_build/bridge` | result | 4,255 | 3 |
| [Block Build, castle](block_build_castle.md) | `block_build/castle` | result | 3,786 | 3 |
| [Train Cargo](train_cargo.md) | `train_cargo/load` | process, sequence | 1,641 | 3 |
| [Wandwork, route](wandwork_route.md) | `wandwork/route` | process, unknown dynamics | 708 | 3 |
| [Wandwork, circling](wandwork_circling.md) | `wandwork/circling` | process, unknown dynamics | 2,711 | 3 |
| [Jump Start](jump_start.md) | `jump_start/basic`, `jump_start/advanced` | process, sequence | 2,688, 2,733 | 2, 3 |
| [Bookcase Shelves](bookcase_shelves.md) | `bookcase_shelves/basic`, `bookcase_shelves/advanced` | result | 1,518, 2,430 | 3 |
| [Box Modules](box_modules.md) | `box_modules/basic`, `box_modules/advanced` | result | 1,669, 2,335 | 3 |
| [Desk Lamp](desk_lamp.md) | `desk_lamp/basic`, `desk_lamp/advanced` | result | 1,566, 1,344 | 3 |
| [Paper Cut](paper_cut.md) | `paper_cut/basic`, `paper_cut/advanced` | result | 1,952, 3,429 | 3 |

**Common to all.** A Franka Panda arm acts in a MuJoCo 3.3.2 environment seen by one fixed camera per family. The
tabletop families share one camera (elevation 40 degrees, azimuth 75.5 degrees, vertical field of view 45 degrees);
each furniture family (Bookcase Shelves, Box Modules, Desk Lamp, Paper Cut) has its own room and camera. The robot
holds a parallel-jaw gripper, except in Bookcase Shelves and Paper Cut (a suction cup) and Desk Lamp (a pointer ball). The policy receives
a 224 x 224 RGB image and a 24-D state at 20 Hz and sends 7-D actions (see [interface.md](../interface.md)); how each
subfamily's 224 x 224 frame is made is stated on its page. Objects are named by identity (what they are), never by
position, except in Touch Spatial, where position is the point. The video instruction is recorded by the same robot
in its own instruction environment, which differs from the test environment.

**Process and result.** A *result* mission is fully shown by its final state: the last frame of the video is enough
to tell which mission is meant. A *process* mission is not: the order or manner of the actions (a *sequence*
mission), or how something in the world is operated (*unknown dynamics*), can only be read from the course of the
video.

**Shared rules.** Every rollout runs the full step budget of its subfamily; the siblings of a test case share it, so
the budget says nothing about which sibling was instructed. The final state is judged, together with checks over
the whole rollout where the mission needs them. Each page lists its evaluator's checks, including end-state checks
such as "released" (no finger touches a movable object during the final settle) or "at rest". End-state checks (released, settled or at rest, returned to the holder or mat, Jump Start's 1 mm clamp contact depth) are recorded with the judgement but do not count: a rollout that completes every required unit with no wrong action and no invalidity succeeds even if one of them fails.

**Families not in this release.** Shared code still names a few retired families in branches that the 22
subfamilies never reach; those families are not part of the package.
