"""Print one test case from its scene seed: objects, sibling missions, step budget; optionally render the clips.

    python examples/show_case.py touch_in_order/object heldout_scene 11000 [--render]

Without --render nothing is simulated. With it, each sibling's video instruction is rendered live by running the
oracle in its instruction scene (minutes per clip on one CPU core) and its frame count is printed. The missions are
printed for people reading this output; a main-benchmark policy never receives them.
"""
from __future__ import annotations

import argparse
import json

from vifbench.interface import suite


def describe(mission: dict) -> str:
    toys, order = mission.get("toys"), mission.get("order")
    if isinstance(toys, dict) and isinstance(order, list):
        return "press " + ", ".join(str(toys.get(part, part)) for part in order)
    if isinstance(order, list):
        return "press the toys at " + ", ".join(map(str, order))
    return json.dumps(mission, default=str, sort_keys=True)[:300]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("key", choices=sorted(suite.SUBFAMILIES))
    parser.add_argument("split", choices=("train", "validation", "heldout_scene", "heldout_mission",
                                          "unseen_combination"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--render", action="store_true", help="render the video instructions live")
    args = parser.parse_args()
    from vifbench.eval import runner

    with suite.environment(args.key):
        case = suite.generate_case(args.key, args.split, args.seed)
        budget, source = runner._oracle_budget(case, 0, "robot", control_rate=True)
    objects = []
    for part in getattr(case.test_scene, "parts", None) or []:
        spec = part[0] if isinstance(part, (tuple, list)) else part
        if isinstance(spec, dict):
            objects.append(spec.get("toy") or spec.get("kind") or spec.get("id"))
    print(json.dumps({"key": args.key, "split": args.split, "scene_seed": args.seed, "case_uid": case.uid,
                      "step_budget": budget, "budget_source": source, "objects": objects}, indent=1, default=str))
    frames = [None] * case.k
    if args.render:
        from vifbench.interface import cases
        rendered = cases.generated_case(args.key, args.split, args.seed, "video")
        frames = [len(clip) for clip in rendered.clips]
    for index, task in enumerate(case.tasks):
        clip = f" ({frames[index]} frames)" if frames[index] is not None else ""
        print(f"sibling {index}: {describe(task.mission)}{clip}")


if __name__ == "__main__":
    main()
