import os

import pytest

# Rendering in tests uses OSMesa, the deterministic CPU backend.
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

# Tests copied from the development tree that exercise parts which are not in this release. They are kept in their
# files so the files stay byte-comparable with their source; each is skipped with its reason.
_NOT_IN_RELEASE = {
    "families outside the public suite": (
        "winding_trace", "fastener_press",
        "test_tabletop_splits.py::test_environment_variable_selects_the_split",
        "test_tabletop_splits.py::test_unknown_split_names_are_refused",
        "test_tabletop_splits.py::test_winding_heldout_test_cases_contain_the_final_exit_under_heldout_unit",
    ),
    "a recorded proposal file of the development tree": (
        "test_motion_initial_escape.py::test_standalone_verified_proposal_cost_reaches_evidence_without_execution",
    ),
    "a native-plant test helper that depends on a furniture family": (
        "test_eval_contact_mode.py::test_native_public_replay_agreement_between_modes",
        "test_eval_contact_mode.py::test_evaluation_preserves_the_measured_50mm_tool_step_guard",
    ),
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        for reason, patterns in _NOT_IN_RELEASE.items():
            if any(pattern in item.nodeid for pattern in patterns):
                item.add_marker(pytest.mark.skip(reason=f"needs {reason}, not part of this release"))
                break
