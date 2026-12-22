"""Text + video additive test_cases (c4a): split record, certificate, ablation instructions.

In a text+video c4a test_case the family is the union of two halves. The video
carries one half and the text carries the other; neither alone is enough.
TestCases are a 2 x 2 design (K = 4): two values of the video half crossed with
two values of the text half. Tasks that share a video value have
byte-identical video sources (instruction scenes, scripts, demonstrator), and
tasks that share a text value have byte-identical text, so

* video alone fits exactly 2 tasks,
* text alone fits exactly 2 tasks,
* video + text fits exactly 1 task.

A 2 x 2 is the smallest design where every task satisfies all three counts:
"fits" is an equivalence (same channel content), and with K = 3 at least one
task would own a channel value alone.

``certify_text_video`` recomputes the three counts from the test_case itself. The
family supplies three small functions: how to read the video half back out of
a task's demo script, the bank of every text the test scene admits (so the
text half is read back by exact lookup, and a template that maps two halves to
one string is caught), and how the two halves compose into the task's family.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Iterable, Mapping

from .axes import c1_text, c2_video, c4a_additive
from .test_case import TestCase, Task
from .instruction import Instruction
from .scene import canonical_json


C4A_TEXT_VIDEO = "text_video"
ABLATION_MODES = ("video_only", "text_only")

DecodeVideo = Callable[[TestCase, Task], Any]
TextBank = Callable[[TestCase], Iterable[tuple[Any, str]]]
Compose = Callable[[TestCase, Any, Any], Mapping[str, Any]]


def is_text_video_test_case(test_case: Any) -> bool:
    tasks = list(getattr(test_case, "tasks", None) or [])
    if not tasks:
        return False
    for task in tasks:
        spec = getattr(task, "instruction_spec", None)
        if getattr(getattr(task, "cell", None), "c", None) != c4a_additive:
            return False
        if not isinstance(spec, Mapping) or not isinstance(spec.get("c4a"), Mapping):
            return False
        if spec["c4a"].get("variant") != C4A_TEXT_VIDEO:
            return False
    return True


def video_fingerprint(task: Task) -> str:
    """Everything the rendered instruction video is a function of."""

    spec = task.instruction_spec
    return canonical_json(
        {
            "a": task.cell.a,
            "instruction_scenes": spec.get("instruction_scenes"),
            "scripts": spec.get("scripts"),
        }
    )


def split_record(
    *,
    video_factor: str,
    text_factor: str,
    video_value: Any,
    text_value: Any,
    **extra: Any,
) -> dict[str, Any]:
    """The private ``instruction_spec["c4a"]`` record a generator writes."""

    return {
        "variant": C4A_TEXT_VIDEO,
        "video_factor": video_factor,
        "text_factor": text_factor,
        "video_value": copy.deepcopy(video_value),
        "text_value": copy.deepcopy(text_value),
        **copy.deepcopy(extra),
    }


def certify_text_video(
    test_case: TestCase,
    *,
    decode_video: DecodeVideo,
    text_bank: TextBank,
    compose: Compose,
) -> dict[str, Any]:
    """Recompute, per task, how many tasks each channel alone fits.

    ``video_fit``: tasks whose video sources are byte-identical to this
    task's (a video-only reader cannot tell them apart).
    ``text_fit``: tasks whose text is byte-identical to this task's.
    ``joint_fit``: tasks whose family equals the composition of the two
    halves read back out of this task's video and text.

    Also checked: the halves read back agree with the generator's private
    record; equal halves come with byte-identical channel content and
    different halves with different content (so a channel carries nothing
    beyond its half); the text bank never renders two halves to one string.
    """

    reasons: list[str] = []
    tasks = list(test_case.tasks)
    k = len(tasks)

    lookup: dict[str, Any] = {}
    ambiguous_texts: set[str] = set()
    bank_size = 0
    for value, text in text_bank(test_case):
        bank_size += 1
        if text in lookup and canonical_json(lookup[text]) != canonical_json(value):
            ambiguous_texts.add(text)
        lookup.setdefault(text, value)
    if ambiguous_texts:
        reasons.append(
            f"text bank renders {len(ambiguous_texts)} string(s) for two different text halves"
        )

    video_keys: list[str | None] = []
    text_keys: list[str | None] = []
    composed: list[str | None] = []
    targets: list[str] = []
    video_bytes: list[str] = []
    text_bytes: list[str | None] = []
    for index, task in enumerate(tasks):
        record = task.instruction_spec.get("c4a")
        if task.cell.c != c4a_additive:
            reasons.append(f"task {index} is not a c4a task")
        if not isinstance(record, Mapping) or record.get("variant") != C4A_TEXT_VIDEO:
            reasons.append(f"task {index} has no text_video c4a record")
            record = {}
        targets.append(canonical_json({key: task.mission[key] for key in test_case.varying_mission_keys}))
        video_bytes.append(video_fingerprint(task))
        text = task.instruction_spec.get("text")
        text_bytes.append(text if isinstance(text, str) else None)

        try:
            video_value = decode_video(test_case, task)
            video_key = canonical_json(video_value)
        except (KeyError, TypeError, ValueError) as exc:
            reasons.append(f"task {index} video does not decode: {exc}")
            video_value, video_key = None, None
        if video_key is not None and "video_value" in record:
            if canonical_json(record["video_value"]) != video_key:
                reasons.append(f"task {index} video half differs from its record")

        text_value, text_key = None, None
        if not isinstance(text, str) or not text.strip():
            reasons.append(f"task {index} has no text")
        elif text in ambiguous_texts:
            reasons.append(f"task {index} text is ambiguous in the bank")
        elif text not in lookup:
            reasons.append(f"task {index} text is not in the scene's text bank")
        else:
            text_value = lookup[text]
            text_key = canonical_json(text_value)
            if "text_value" in record and canonical_json(record["text_value"]) != text_key:
                reasons.append(f"task {index} text half differs from its record")

        composed_key = None
        if video_key is not None and text_key is not None:
            try:
                composed_key = canonical_json(dict(compose(test_case, video_value, text_value)))
            except (KeyError, TypeError, ValueError) as exc:
                reasons.append(f"task {index} halves do not compose: {exc}")
        video_keys.append(video_key)
        text_keys.append(text_key)
        composed.append(composed_key)

    for left in range(k):
        for right in range(left + 1, k):
            same_video = video_keys[left] is not None and video_keys[left] == video_keys[right]
            if same_video != (video_bytes[left] == video_bytes[right]):
                reasons.append(
                    f"tasks {left},{right}: video bytes and decoded video half disagree"
                )
            same_text = text_keys[left] is not None and text_keys[left] == text_keys[right]
            if same_text != (text_bytes[left] is not None and text_bytes[left] == text_bytes[right]):
                reasons.append(
                    f"tasks {left},{right}: text bytes and decoded text half disagree"
                )

    # "Fits" is judged on what a reader receives: tasks whose channel
    # content is byte-identical cannot be told apart by that channel alone.
    rows = []
    for index in range(k):
        video_fit = [j for j in range(k) if video_bytes[j] == video_bytes[index]]
        text_fit = [
            j for j in range(k) if text_bytes[index] is not None and text_bytes[j] == text_bytes[index]
        ]
        joint_fit = [j for j in range(k) if composed[index] is not None and targets[j] == composed[index]]
        rows.append(
            {
                "task": index,
                "video_fit": len(video_fit),
                "text_fit": len(text_fit),
                "joint_fit": len(joint_fit),
                "joint_is_self": joint_fit == [index],
            }
        )
        if len(video_fit) < 2:
            reasons.append(f"task {index}: video alone fits {len(video_fit)} task(s), needs >= 2")
        if len(text_fit) < 2:
            reasons.append(f"task {index}: text alone fits {len(text_fit)} task(s), needs >= 2")
        if joint_fit != [index]:
            reasons.append(f"task {index}: video + text fits tasks {joint_fit}, needs exactly itself")

    video_classes = len(set(video_bytes))
    text_classes = len({text for text in text_bytes if text is not None})
    return {
        "variant": C4A_TEXT_VIDEO,
        "k": k,
        "tasks": rows,
        "video_fit_min": min((row["video_fit"] for row in rows), default=0),
        "text_fit_min": min((row["text_fit"] for row in rows), default=0),
        "joint_fit_max": max((row["joint_fit"] for row in rows), default=0),
        "text_bank_size": bank_size,
        # A policy that reads one channel produces the same rollout for every
        # task sharing that channel's content; with exclusive tasks it can
        # succeed on at most one per class.
        "video_only_task_ceiling": video_classes / k if k else 0.0,
        "text_only_task_ceiling": text_classes / k if k else 0.0,
        "ok": not reasons,
        "reasons": sorted(set(reasons)),
    }


LANDINGS = ("own", "same_video_sibling", "same_text_sibling", "diagonal", "several", "nobody")

# Where each reading of a c4a instruction lands (WP3b pre-registration). A
# "guessed" half is right or wrong, so the reading lands on one of two tasks.
READING_LANDINGS = {
    "both_halves": ("own",),
    "video_half_text_guessed": ("own", "same_video_sibling"),
    "text_half_video_guessed": ("own", "same_text_sibling"),
    "both_guessed": ("own", "same_video_sibling", "same_text_sibling", "diagonal"),
    "one_half_literally": ("nobody",),
}


def landing_roles(test_case: TestCase) -> list[dict[str, int]]:
    """Per task: the sibling sharing its video, the one sharing its text, and the diagonal one."""

    tasks = list(test_case.tasks)
    videos = [video_fingerprint(task) for task in tasks]
    texts = [task.instruction_spec.get("text") for task in tasks]
    roles = []
    for index in range(len(tasks)):
        same_video = [j for j in range(len(tasks)) if j != index and videos[j] == videos[index]]
        same_text = [j for j in range(len(tasks)) if j != index and texts[j] == texts[index]]
        diagonal = [
            j for j in range(len(tasks)) if j != index and j not in same_video and j not in same_text
        ]
        if len(same_video) != 1 or len(same_text) != 1 or len(diagonal) != 1:
            raise ValueError("landing roles need a certified 2 x 2 text + video c4a test_case")
        roles.append(
            {"same_video_sibling": same_video[0], "same_text_sibling": same_text[0], "diagonal": diagonal[0]}
        )
    return roles


def classify_landing(test_case: TestCase, task_index: int, successes: Iterable[bool]) -> str:
    """Name where one rollout landed, from its success against every task's target."""

    hits = [index for index, success in enumerate(successes) if success]
    if not hits:
        return "nobody"
    if len(hits) > 1:
        return "several"
    if hits[0] == task_index:
        return "own"
    roles = landing_roles(test_case)[task_index]
    return next(role for role, index in roles.items() if index == hits[0])


def require_certified(certificate: Mapping[str, Any]) -> None:
    if not certificate.get("ok"):
        raise RuntimeError(
            "c4a test_case is not certified: " + "; ".join(certificate.get("reasons", []))
        )


def ablate_instruction(instruction: Instruction, mode: str) -> Instruction:
    """One half of a text+video c4a instruction, as a valid c2 or c1 instruction.

    ``video_only`` drops the text (a c2 instruction); ``text_only`` drops the video
    (a c1 instruction). Used to show that each half alone does not fix the family.
    """

    if mode not in ABLATION_MODES:
        raise ValueError(f"ablation mode must be one of {ABLATION_MODES}")
    if instruction.c != c4a_additive or instruction.images or not instruction.text or not instruction.videos:
        raise ValueError("ablation instructions are defined only for text+video c4a instructions")
    meta = {**copy.deepcopy(instruction.meta), "c4a_ablation": mode, "source_c": c4a_additive}
    if mode == "video_only":
        return Instruction(videos=list(instruction.videos), images=[], text=None, meta=meta, c=c2_video)
    return Instruction(videos=[], images=[], text=instruction.text, meta=meta, c=c1_text)


def ablate_view(view: Mapping[str, Any], mode: str) -> dict[str, Any]:
    """The same ablation on a policy-facing instruction view."""

    if mode not in ABLATION_MODES:
        raise ValueError(f"ablation mode must be one of {ABLATION_MODES}")
    if (view.get("c") != c4a_additive or view.get("images")
            or not view.get("text") or not view.get("videos")):
        raise ValueError("ablation views are defined only for text+video c4a instructions")
    if mode == "video_only":
        return {"c": c2_video, "videos": list(view.get("videos", ())), "images": [], "text": None}
    return {"c": c1_text, "videos": [], "images": [], "text": view.get("text")}


__all__ = [
    "ABLATION_MODES",
    "C4A_TEXT_VIDEO",
    "LANDINGS",
    "READING_LANDINGS",
    "ablate_instruction",
    "ablate_view",
    "certify_text_video",
    "classify_landing",
    "is_text_video_test_case",
    "landing_roles",
    "require_certified",
    "split_record",
    "video_fingerprint",
]
