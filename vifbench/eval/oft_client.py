"""Evaluation client for the native OpenVLA-OFT policy server.

``Pi05ClientPolicy`` cannot be reused unchanged against this server, for two
reasons that both corrupt the recorded outcome rather than merely failing:

* Its transport raises ``Pi05TransportError`` for any reply carrying an
  ``error`` key.  The OFT server answers a non-finite model action with a typed
  ``model_action_invalid`` reply that carries one.  That is a *scorable model
  failure* (``action_invalid``); routing it to ``transport_error`` files it as
  infrastructure instead, which blocks the cohort's performance estimate.
* Its ``server_identity`` requires ``resolved_checkpoint``.  The OFT health
  contract binds ``checkpoint_sha256`` and the manifest digest instead, so the
  generic check rejects a healthy server.

The c1-only instruction restriction is already enforced by the base ``reset``
and is not repeated here.

This client therefore owns transport classification and health binding, and
inherits everything else -- observation validation, action-chunk validation and
clipping, the buffer, and the seed derivation -- unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import socket
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from vifbench.eval.vla_client import (
    Pi05ActionInvalid,
    Pi05ClientPolicy,
    Pi05ServerContractError,
    Pi05TransportError,
    _transport_failure,
)

#: Health fields the OFT serving contract binds.  Field names are taken from a
#: recorded live payload (``tests/data/oft_health_20260911.json``), not from
#: prose: an earlier version of this list guessed ``manifest_sha256`` and the
#: real contract says ``serving_manifest_sha256``, which silently cost one
#: evaluation its identity binding.
#:
#: The four lineage digests are the point of the check.  Without them a score
#: cannot be attributed to a particular checkpoint and training run.
REQUIRED_HEALTH_FIELDS = (
    "checkpoint_sha256",
    "serving_manifest_sha256",
    "training_plan_sha256",
    "training_receipt_sha256",
    "statistics_sha256",
    "completed_training_updates",
    "normalization_key",
    "n_action_steps",
    "state_dim",
    "image_shape",
    "model_failure_protocol",
)

#: The failure protocol this client's transport classification is written
#: against.  A server speaking a different protocol must be refused rather than
#: have its replies guessed at.
EXPECTED_FAILURE_PROTOCOL = "native_model_action_invalid_v1"

#: The observation shape the server validates on its side.  Declared here so a
#: mismatch is a named client-side error instead of a 422 round trip.
EXPECTED_IMAGE_SHAPE = [3, 512, 640]
EXPECTED_STATE_DIM = 9
EXPECTED_ACTION_DIM = 7


class OFTModelActionInvalid(Pi05ActionInvalid):
    """The server ran the model and the model produced an unusable action.

    Carries the raw native actions the server reported so the rollout's
    evidence can record what the model actually emitted.
    """

    def __init__(self, message: str, raw_native_actions: Any = None) -> None:
        super().__init__(message)
        self.raw_native_actions = raw_native_actions


def _classify(path: str, payload: Mapping[str, Any]) -> None:
    """Raise the typed error the server's ``error_kind`` denotes.

    Returns normally when the payload carries no error kind.
    """

    kind = payload.get("error_kind")
    if kind is None:
        if "error" in payload:
            raise Pi05ServerContractError(
                f"OFT server {path} reported an error without error_kind: "
                f"{payload['error']}"
            )
        return
    detail = payload.get("error", "unspecified")
    if kind == "model_action_invalid":
        raise OFTModelActionInvalid(
            f"OFT model action invalid: {detail}",
            raw_native_actions=payload.get("raw_native_actions"),
        )
    if kind == "request_error":
        raise Pi05ServerContractError(
            f"OFT server {path} rejected the request: {detail}"
        )
    if kind == "infrastructure_error":
        raise Pi05TransportError(f"OFT server {path} failed: {detail}")
    raise Pi05ServerContractError(
        f"OFT server {path} returned unknown error_kind {kind!r}: {detail}"
    )


def _oft_post_json(
    server_url: str,
    path: str,
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    """POST and classify, preserving the typed kind on error responses.

    The generic helper discards the body of an HTTP error, which is exactly
    where this server states what kind of failure it was.
    """

    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = Request(
        f"{server_url.rstrip('/')}{path}",
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
    except HTTPError as exc:
        raw = exc.read()
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise Pi05TransportError(
                f"OFT server {path} returned HTTP {exc.code} with an "
                f"undecodable body"
            ) from exc
        if isinstance(decoded, dict):
            _classify(path, decoded)
        raise Pi05TransportError(
            f"OFT server {path} returned HTTP {exc.code}: {decoded}"
        ) from exc
    except URLError as exc:
        raise _transport_failure(path, exc) from exc
    except (TimeoutError, socket.timeout, OSError) as exc:
        raise _transport_failure(path, exc) from exc
    try:
        result = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Pi05TransportError(
            f"OFT server {path} returned invalid JSON"
        ) from exc
    if not isinstance(result, dict):
        raise Pi05ServerContractError(
            f"OFT server {path} response must be an object"
        )
    _classify(path, result)
    return result


class OFTNativeClientPolicy(Pi05ClientPolicy):
    """Act-protocol policy for the native OFT server's C1 text contract."""

    def __init__(self, server_url: str, **kwargs: Any) -> None:
        kwargs.setdefault('replan_every', None)
        super().__init__(server_url, **kwargs)
        self._model_action_invalid = 0
        self._raw_invalid_actions: list[Any] = []
        self._evidence_errors: list[str] = []

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            if self._transport is not None:
                result = self._transport(path, payload)
                if not isinstance(result, dict):
                    raise Pi05ServerContractError(
                        f"OFT server {path} response must be an object"
                    )
                _classify(path, result)
                return result
            return _oft_post_json(self.server_url, path, payload, self.timeout)
        except OFTModelActionInvalid as exc:
            self._model_action_invalid += 1
            self._raw_invalid_actions.append(exc.raw_native_actions)
            raise
        except Pi05TransportError:
            raise
        except (TimeoutError, socket.timeout, OSError) as exc:
            raise _transport_failure(path, exc) from exc

    def server_identity(self) -> dict[str, Any]:
        """Bind the OFT health contract, not the pi0.5 one."""

        request = Request(f"{self.server_url}/health", method="GET")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                health = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise Pi05TransportError(
                f"OFT server /health returned HTTP {exc.code}"
            ) from exc
        except URLError as exc:
            raise _transport_failure("/health", exc) from exc
        except (TimeoutError, socket.timeout, OSError) as exc:
            raise _transport_failure("/health", exc) from exc
        except json.JSONDecodeError as exc:
            raise Pi05TransportError(
                "OFT server /health returned invalid JSON"
            ) from exc
        if not isinstance(health, dict):
            raise Pi05ServerContractError(
                "OFT server /health response must be an object"
            )
        missing = [
            field for field in REQUIRED_HEALTH_FIELDS if not health.get(field)
        ]
        if missing:
            raise Pi05ServerContractError(
                f"OFT server health is missing {', '.join(missing)}"
            )
        if health.get("action_dim") != EXPECTED_ACTION_DIM:
            raise Pi05ServerContractError(
                f"OFT server action_dim {health.get('action_dim')} is not "
                f"{EXPECTED_ACTION_DIM}"
            )
        if health["model_failure_protocol"] != EXPECTED_FAILURE_PROTOCOL:
            raise Pi05ServerContractError(
                f"OFT server speaks {health['model_failure_protocol']}; this "
                f"client classifies {EXPECTED_FAILURE_PROTOCOL} replies"
            )
        if health["state_dim"] != EXPECTED_STATE_DIM:
            raise Pi05ServerContractError(
                f"OFT server state_dim {health['state_dim']} is not "
                f"{EXPECTED_STATE_DIM}"
            )
        if list(health["image_shape"]) != EXPECTED_IMAGE_SHAPE:
            raise Pi05ServerContractError(
                f"OFT server image_shape {health['image_shape']} is not "
                f"{EXPECTED_IMAGE_SHAPE}"
            )
        return dict(health)

    def diagnostics(self) -> dict[str, Any]:
        result = super().diagnostics()
        result.update(
            {
                "model_action_invalid": self._model_action_invalid,
                "raw_invalid_actions": list(self._raw_invalid_actions),
                "evidence_errors": list(self._evidence_errors),
            }
        )
        return result


__all__ = [
    "OFTModelActionInvalid",
    "OFTNativeClientPolicy",
    "EXPECTED_FAILURE_PROTOCOL",
    "REQUIRED_HEALTH_FIELDS",
]
