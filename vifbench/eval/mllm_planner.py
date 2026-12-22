"""Placeholder for the multimodal-model planner baseline.

The planner baseline (a multimodal model reads the video instruction and writes short step commands for a
language-conditioned policy) is not part of this release. The evaluation harness only compares policy types against
these classes, so the names stay importable; constructing either one raises.
"""
from __future__ import annotations

_MESSAGE = "the multimodal-model planner baseline is not part of this release"


class MLLMPlannerPolicy:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MESSAGE)


class MLLMPlannerCeilingPolicy(MLLMPlannerPolicy):
    pass
