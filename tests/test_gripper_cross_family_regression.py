"""Shared gripper regression; native block_build has its own qualification."""
import pytest
from vifbench.eval.reference import OracleAdapter
from vifbench.eval.runner import run_test_case
from vifbench.families.organize import generate_test_case as generate_organize_test_case


@pytest.mark.remote_mujoco
def test_shared_gripper_run_test_case_oracle_diagonal(
) -> None:
    test_case = generate_organize_test_case(10000, "a1.b1.c1.d7", end_effector="gripper")

    report = run_test_case(
        test_case,
        policy=OracleAdapter(),
        execution_backend="robot",
    )

    assert report["success_rate"] == pytest.approx(1.0)
    assert all(
        report["confusion_matrix"][index][index]
        for index in range(test_case.k)
    )
