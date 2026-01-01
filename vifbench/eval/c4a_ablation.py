"""Run any policy on one half of a text + video c4a instruction.

``video_only`` hands the policy the c4a video without its text (a c2 view);
``text_only`` hands it the text without the video (a c1 view). TestCases, tasks
and scoring are unchanged, so the result is directly comparable with the full
c4a run on the same seeds. Tasks that share a channel's content get the same
ablated view, so with exclusive tasks a policy succeeds on at most one
task per shared view in expectation (half the test_case in the 2 x 2 design);
whole-test_case bounds are in the chance-line table of docs/C4A_ADDITIVE.md.
"""

from __future__ import annotations

from typing import Any, Mapping

from vifbench.core.c4a import ABLATION_MODES, ablate_view

from .api import policy_protocol


def _ablated_policy_input(policy_input: Mapping[str, Any], mode: str) -> dict[str, Any]:
    return {**dict(policy_input), "instruction": ablate_view(policy_input["instruction"], mode)}


class _Ablation:
    # The runner binds private rollout labels only to its own exact reference
    # types, so a wrapped oracle would silently become a different policy.
    cheating = False

    def __init__(self, inner: Any, mode: str) -> None:
        if mode not in ABLATION_MODES:
            raise ValueError(f"c4a ablation must be one of {ABLATION_MODES}")
        self._inner = inner
        self.mode = mode

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_inner", "mode"):
            raise AttributeError(name)
        return getattr(self._inner, name)

    @property
    def requires_pixels(self) -> bool:
        # A text-only run never shows the video, so the runner need not render it.
        if self.mode == "text_only":
            return False
        return bool(getattr(self._inner, "requires_pixels", True))

    def __repr__(self) -> str:
        return f"C4aAblation({self.mode}, {self._inner!r})"


class _StepAblation(_Ablation):
    def reset(self, policy_input: Mapping[str, Any]) -> None:
        self._inner.reset(_ablated_policy_input(policy_input, self.mode))

    def act(self, obs: Mapping[str, Any]) -> Any:
        return self._inner.act(obs)


class _PlanAblation(_Ablation):
    def plan(self, policy_input: Mapping[str, Any], env: Any) -> Any:
        return self._inner.plan(_ablated_policy_input(policy_input, self.mode), env)


def c4a_ablation_policy(inner: Any, mode: str) -> Any:
    """Wrap ``inner`` so it sees only the ``mode`` half of each c4a instruction."""

    from .mllm_planner import MLLMPlannerCeilingPolicy
    from .reference import OracleAdapter, RandomTaskPolicy

    if type(inner) in (OracleAdapter, RandomTaskPolicy, MLLMPlannerCeilingPolicy):
        raise ValueError("the oracle, random and ceiling references read private labels; ablating them is meaningless")
    if policy_protocol(inner) == "step":
        return _StepAblation(inner, mode)
    return _PlanAblation(inner, mode)


__all__ = ["c4a_ablation_policy"]
