"""Internal runner policy protocols (not the external policy interface).

External policies and adapters should implement the public ``vifbench.interface``
contract (``Policy``, ``Instruction``, ``Observation``, ``ActionChunk``; see
``docs/interface.md`` and ``docs/AGENT_QUICKSTART.md``). ``vifbench.interface.bridge``
adapts public policies to this internal step protocol for ``vifbench.eval.runner``.

Policies are structural (duck-typed); they do not need to inherit from these
protocols.  The runner passes exactly two policy-input keys:
``instruction`` (an instruction ``policy_view``) and ``test_obs`` (the first
environment observation).
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable


PolicyInput = Mapping[str, Any]
Observation = Mapping[str, Any]
Action = dict[str, Any]


@runtime_checkable
class PolicyProtocol(Protocol):
    """A policy called once at reset and once per environment action."""

    def reset(self, policy_input: PolicyInput) -> None:
        """Start an rollout from public instruction and target observation."""

    def act(self, obs: Observation) -> Action:
        """Return an action, optionally including ``{"done": True}``."""


@runtime_checkable
class PlanningPolicyProtocol(Protocol):
    """Adapter contract for a policy that interacts with a restricted env."""

    def plan(self, policy_input: PolicyInput, env: Any) -> Any:
        """Interact through ``env``; the return value is never scored."""


def policy_protocol(policy: Any) -> str:
    """Identify the supported duck-typed protocol, preferring reset/act."""

    if callable(getattr(policy, "reset", None)) and callable(
        getattr(policy, "act", None)
    ):
        return "step"
    if callable(getattr(policy, "plan", None)):
        return "plan"
    raise TypeError(
        "policy must expose reset(policy_input) + act(obs), "
        "or plan(policy_input, env)"
    )




__all__ = [
    "Action",
    "PolicyInput",
    "Observation",
    "PlanningPolicyProtocol",
    "PolicyProtocol",
    "policy_protocol",
]
