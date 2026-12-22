from __future__ import annotations


import pytest
from vifbench.eval.reference import HeuristicVideoReader
from vifbench.eval.runner import run_cells


@pytest.mark.xfail(
    reason="appearance classifier under the shadowed lighting: achromatic "
    "and same-hue kind ties unresolved",
    strict=False,
)
def test_video_reader_pixel_solvability_and_text_blind_asymmetry():
    # At 640x512 each seed renders three ~17 s clips per cell. Five seeds
    # retain a multi-layout regression without making this diagnostic dominate
    # the full simulator suite.
    c2 = run_cells(
        "touch_in_order",
        ["a3.b1.c2.d2"],
        5,
        0,
        HeuristicVideoReader(),
    )["aggregate"]
    assert c2["strict"] > 0.5

    c4c = run_cells(
        "touch_in_order",
        ["a3.b1.c4c.d2"],
        5,
        0,
        HeuristicVideoReader(),
    )["aggregate"]
    assert c4c["strict"] <= 0.1
    assert c4c["factor_metrics"]["followed_uncorrected_default"] > 0.0
