"""Shared oracle execution signals."""


class OracleIncompletableError(RuntimeError):
    """A family-declared bounded oracle failure for one physical realization."""


class PhysicalActionIncompletableError(OracleIncompletableError):
    """A execution_backend-declared physical action bound reached during an oracle run."""


__all__ = ["OracleIncompletableError", "PhysicalActionIncompletableError"]
