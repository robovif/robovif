"""HTTP client policy for chunked pi0.5 control-rate evaluation."""

from __future__ import annotations

from vifbench.proprioception import PROPRIO_STATE_DIM, PROPRIO_SCHEMA_ID

import base64
import copy
import hashlib
import io
import json
import math
from multiprocessing import shared_memory
import os
import queue
import socket
import struct
import threading
import time
import weakref
from collections import deque
from collections.abc import Mapping
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from vifbench.core.axes import c1_text
from vifbench.envs.robot_observation import (
    CONTROL_STATE_DIM,
    OSC_ACTION_BOUNDS_SOURCE,
    OSC_ACTION_DIM,
    OSC_ACTION_HIGH,
    OSC_ACTION_LOW,
)


class Pi05TransportError(RuntimeError):
    """Typed pi0.5 transport/server-contract failure."""

    vif_status = "transport_error"


class Pi05TransportTimeout(Pi05TransportError):
    """Typed pi0.5 transport timeout."""

    vif_status = "transport_timeout"


class Pi05ServerContractError(Pi05TransportError):
    """Typed malformed or incompatible server response."""

    vif_status = "server_contract_error"


class Pi05ActionInvalid(ValueError):
    """Typed pi0.5 action-value rejection."""

    vif_status = "action_invalid"


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    reason = getattr(exc, "reason", None)
    return isinstance(reason, BaseException) and _is_timeout_error(reason)


def _transport_failure(path: str, exc: BaseException) -> Pi05TransportError:
    if _is_timeout_error(exc):
        return Pi05TransportTimeout(
            f"pi0.5 server {path} timed out: {exc}"
        )
    return Pi05TransportError(f"pi0.5 server {path} request failed: {exc}")


IMAGE_TRANSPORT_ENV = "VIFBENCH_VLA_IMAGE_TRANSPORT"
IMAGE_TRANSPORT_PNG_B64 = "png_b64"
IMAGE_TRANSPORT_SHM = "shm"
IMAGE_TRANSPORT_RAW_BINARY = "raw_binary"
VALID_IMAGE_TRANSPORTS = (
    IMAGE_TRANSPORT_PNG_B64,
    IMAGE_TRANSPORT_SHM,
    IMAGE_TRANSPORT_RAW_BINARY,
)
BINARY_FRAME_MAGIC = b"VIFB"
BINARY_FRAME_VERSION = 1
BINARY_CONTENT_TYPE = "application/octet-stream"


def _resolve_image_transport(image_transport: str | None) -> str:
    if image_transport is None:
        raw = os.environ.get(IMAGE_TRANSPORT_ENV, "").strip().lower()
        mode = raw or IMAGE_TRANSPORT_PNG_B64
    else:
        if not isinstance(image_transport, str):
            raise ValueError("image_transport must be a string or None")
        mode = image_transport.strip().lower()
    if mode not in VALID_IMAGE_TRANSPORTS:
        raise ValueError(
            f"image_transport must be one of {VALID_IMAGE_TRANSPORTS}, got {mode!r}"
        )
    return mode


def _cleanup_shm(shm: shared_memory.SharedMemory) -> None:
    try:
        shm.close()
    except Exception:
        pass
    try:
        shm.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass


class SharedMemoryFrameChannel:
    """Reusable local POSIX shared-memory buffer for zero-compression RGB frames."""

    _SEQ_LOCK = threading.Lock()
    _SEQ = 0

    def __init__(self, *, name_prefix: str = "vif_rgb") -> None:
        self._name_prefix = str(name_prefix)
        self._shm: shared_memory.SharedMemory | None = None
        self._finalizer: weakref.finalize | None = None
        self._frame_seq = 0

    @classmethod
    def _next_name(cls, prefix: str) -> str:
        with cls._SEQ_LOCK:
            cls._SEQ += 1
            seq = cls._SEQ
        # Keep POSIX shm names short (<= 31 chars for cross-platform safety).
        return f"{prefix}_{os.getpid()}_{seq:x}"

    def _ensure_buffer(self, nbytes: int) -> shared_memory.SharedMemory:
        if self._shm is not None and self._shm.size >= nbytes:
            return self._shm
        self.close()
        shm = shared_memory.SharedMemory(
            name=self._next_name(self._name_prefix),
            create=True,
            size=max(1, int(nbytes)),
        )
        self._shm = shm
        self._finalizer = weakref.finalize(self, _cleanup_shm, shm)
        return shm

    def write(self, image: np.ndarray) -> dict[str, Any]:
        array = np.ascontiguousarray(image)
        if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
            raise ValueError("shared_memory frame must be HWC RGB uint8")
        nbytes = int(array.nbytes)
        shm = self._ensure_buffer(nbytes)
        dest = np.ndarray(array.shape, dtype=np.uint8, buffer=shm.buf[:nbytes])
        np.copyto(dest, array)
        self._frame_seq += 1
        return {
            "name": shm.name,
            "shape": [int(array.shape[0]), int(array.shape[1]), 3],
            "dtype": "uint8",
            "nbytes": nbytes,
            "seq": self._frame_seq,
        }

    @staticmethod
    def read(descriptor: Mapping[str, Any], *, copy: bool = True) -> np.ndarray:
        if not isinstance(descriptor, Mapping):
            raise ValueError("image_shm descriptor must be a mapping")
        name = descriptor.get("name")
        shape = descriptor.get("shape")
        dtype = descriptor.get("dtype", "uint8")
        nbytes = descriptor.get("nbytes")
        if not isinstance(name, str) or not name:
            raise ValueError("image_shm.name must be a non-empty string")
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 3
            or any(not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 for dim in shape)
            or int(shape[2]) != 3
        ):
            raise ValueError(f"image_shm.shape must be [H, W, 3], got {shape!r}")
        if dtype != "uint8":
            raise ValueError(f"image_shm.dtype must be 'uint8', got {dtype!r}")
        expected_nbytes = int(shape[0]) * int(shape[1]) * 3
        if nbytes is not None and int(nbytes) != expected_nbytes:
            raise ValueError(
                f"image_shm.nbytes mismatch: {nbytes} != {expected_nbytes}"
            )
        shm = shared_memory.SharedMemory(name=name, create=False)
        try:
            view = np.ndarray(
                (int(shape[0]), int(shape[1]), 3),
                dtype=np.uint8,
                buffer=shm.buf[:expected_nbytes],
            )
            return np.array(view, dtype=np.uint8, copy=True) if copy else view
        finally:
            shm.close()

    def close(self) -> None:
        finalizer = self._finalizer
        self._finalizer = None
        self._shm = None
        if finalizer is not None:
            finalizer()

    def __enter__(self) -> SharedMemoryFrameChannel:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


def _extract_raw_image(
    item: Mapping[str, Any],
    raw_chunks: list[bytes],
    offset: int,
) -> tuple[dict[str, Any], int]:
    cleaned = dict(item)
    raw = cleaned.pop("image_raw", None)
    if raw is not None:
        arr = np.ascontiguousarray(raw)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError("image_raw must be HWC RGB uint8")
        raw_bytes = arr.tobytes()
        nbytes = len(raw_bytes)
        cleaned["image_raw_meta"] = {
            "offset": offset,
            "nbytes": nbytes,
            "shape": [int(arr.shape[0]), int(arr.shape[1]), 3],
            "dtype": "uint8",
        }
        raw_chunks.append(raw_bytes)
        offset += nbytes
    return cleaned, offset


def encode_binary_payload(payload: Mapping[str, Any]) -> bytes:
    """Encode an /act or /act_batch payload with zero-compression raw RGB bytes."""
    raw_chunks: list[bytes] = []
    offset = 0
    if isinstance(payload.get("requests"), list):
        header_dict = dict(payload)
        encoded_requests: list[dict[str, Any]] = []
        for req in payload["requests"]:
            if not isinstance(req, Mapping):
                raise ValueError("requests items must be mappings")
            cleaned, offset = _extract_raw_image(req, raw_chunks, offset)
            encoded_requests.append(cleaned)
        header_dict["requests"] = encoded_requests
    else:
        header_dict, offset = _extract_raw_image(payload, raw_chunks, offset)
    header_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    prefix = BINARY_FRAME_MAGIC + struct.pack(
        ">BI", BINARY_FRAME_VERSION, len(header_bytes)
    )
    if not raw_chunks:
        return prefix + header_bytes
    return b"".join((prefix, header_bytes, *raw_chunks))


def _attach_raw_image(item: dict[str, Any], data_view: memoryview) -> dict[str, Any]:
    meta = item.pop("image_raw_meta", None)
    if meta is not None:
        if not isinstance(meta, Mapping):
            raise ValueError("image_raw_meta must be an object")
        offset = int(meta["offset"])
        nbytes = int(meta["nbytes"])
        shape = tuple(int(dim) for dim in meta["shape"])
        if len(shape) != 3 or shape[2] != 3 or any(dim <= 0 for dim in shape):
            raise ValueError(f"invalid image_raw_meta shape: {shape!r}")
        if meta.get("dtype", "uint8") != "uint8":
            raise ValueError(f"unsupported image_raw_meta dtype: {meta.get('dtype')!r}")
        expected = shape[0] * shape[1] * 3
        if nbytes != expected or offset < 0 or offset + nbytes > len(data_view):
            raise ValueError("image_raw_meta slice out of bounds")
        item["image_raw"] = (
            np.frombuffer(data_view[offset : offset + nbytes], dtype=np.uint8)
            .reshape(shape)
            .copy()
        )
    return item


def decode_binary_payload(blob: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Decode a binary observation payload created by ``encode_binary_payload``."""
    view = memoryview(blob)
    if len(view) < 9 or view[:4].tobytes() != BINARY_FRAME_MAGIC:
        raise ValueError("invalid binary frame magic")
    version, header_len = struct.unpack(">BI", view[4:9])
    if version != BINARY_FRAME_VERSION:
        raise ValueError(f"unsupported binary frame version: {version}")
    if 9 + header_len > len(view):
        raise ValueError("truncated binary frame header")
    header = json.loads(bytes(view[9 : 9 + header_len]).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("binary frame header must be a JSON object")
    data_view = view[9 + header_len :]
    if isinstance(header.get("requests"), list):
        header["requests"] = [
            _attach_raw_image(dict(req), data_view)
            for req in header["requests"]
        ]
    else:
        header = _attach_raw_image(header, data_view)
    return header


def decode_observation_image(payload: Mapping[str, Any]) -> np.ndarray:
    """Decode an RGB uint8 HWC frame from shm, raw binary, or legacy PNG+b64."""
    if "image_shm" in payload and payload["image_shm"] is not None:
        return SharedMemoryFrameChannel.read(payload["image_shm"], copy=True)
    if "image_raw" in payload and payload["image_raw"] is not None:
        arr = np.ascontiguousarray(payload["image_raw"])
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(f"image_raw must be HWC RGB uint8, got {arr.shape} {arr.dtype}")
        return arr
    png_b64 = payload.get("image_png_b64")
    if isinstance(png_b64, str) and png_b64:
        from PIL import Image

        raw = base64.b64decode(png_b64, validate=True)
        with Image.open(io.BytesIO(raw)) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"decoded PNG image has invalid shape {rgb.shape}")
        return np.ascontiguousarray(rgb)
    raise ValueError("observation payload missing image_shm, image_raw, or image_png_b64")


def _payload_has_raw_image(payload: Mapping[str, Any]) -> bool:
    if "image_raw" in payload:
        return True
    requests = payload.get("requests")
    if isinstance(requests, list):
        return any(isinstance(req, Mapping) and "image_raw" in req for req in requests)
    return False


def _post_binary(
    server_url: str,
    path: str,
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    encoded = encode_binary_payload(payload)
    request = Request(
        f"{server_url.rstrip('/')}{path}",
        data=encoded,
        headers={"Content-Type": BINARY_CONTENT_TYPE},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise Pi05TransportError(
            f"pi0.5 server {path} returned HTTP {exc.code}: {detail}"
        ) from exc
    except URLError as exc:
        raise _transport_failure(path, exc) from exc
    except (TimeoutError, socket.timeout, OSError) as exc:
        raise _transport_failure(path, exc) from exc
    except json.JSONDecodeError as exc:
        raise Pi05TransportError(
            f"pi0.5 server {path} returned invalid JSON"
        ) from exc
    if not isinstance(result, dict):
        raise Pi05ServerContractError(
            f"pi0.5 server {path} response must be an object"
        )
    if "error" in result:
        raise Pi05TransportError(f"pi0.5 server error: {result['error']}")
    return result


def _post_json(
    server_url: str,
    path: str,
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = Request(
        f"{server_url.rstrip('/')}{path}",
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise Pi05TransportError(
            f"pi0.5 server {path} returned HTTP {exc.code}: {detail}"
        ) from exc
    except URLError as exc:
        raise _transport_failure(path, exc) from exc
    except (TimeoutError, socket.timeout, OSError) as exc:
        raise _transport_failure(path, exc) from exc
    except json.JSONDecodeError as exc:
        raise Pi05TransportError(
            f"pi0.5 server {path} returned invalid JSON"
        ) from exc
    if not isinstance(result, dict):
        raise Pi05ServerContractError(
            f"pi0.5 server {path} response must be an object"
        )
    if "error" in result:
        raise Pi05TransportError(f"pi0.5 server error: {result['error']}")
    return result


def _get_json(server_url: str, path: str, timeout: float) -> dict[str, Any]:
    request = Request(f"{server_url.rstrip('/')}{path}", method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise Pi05TransportError(
            f"pi0.5 server {path} returned HTTP {exc.code}: {detail}"
        ) from exc
    except URLError as exc:
        raise _transport_failure(path, exc) from exc
    except (TimeoutError, socket.timeout, OSError) as exc:
        raise _transport_failure(path, exc) from exc
    except json.JSONDecodeError as exc:
        raise Pi05TransportError(
            f"pi0.5 server {path} returned invalid JSON"
        ) from exc
    if not isinstance(result, dict):
        raise Pi05ServerContractError(
            f"pi0.5 server {path} response must be an object"
        )
    if "error" in result:
        raise Pi05TransportError(f"pi0.5 server error: {result['error']}")
    return result


# A regression policy routinely overshoots a saturated channel (the gripper
# command comes back as -1.02, not -1.0).  Values inside this band around the
# declared bounds are clipped and counted; anything beyond it is a genuine
# invalid action.
ACTION_CLIP_TOLERANCE = 0.25


def _validate_action_chunk(chunk: np.ndarray) -> tuple[np.ndarray, int]:
    """Return the chunk clipped to the declared bounds and the clipped count."""

    if chunk.ndim != 2 or chunk.shape[1] != OSC_ACTION_DIM:
        raise Pi05ActionInvalid(
            f"pi0.5 actions must have shape (n, {OSC_ACTION_DIM})"
        )
    if not np.isfinite(chunk).all():
        raise Pi05ActionInvalid("pi0.5 actions must contain finite values")
    low = OSC_ACTION_LOW.reshape(1, OSC_ACTION_DIM)
    high = OSC_ACTION_HIGH.reshape(1, OSC_ACTION_DIM)
    band = ACTION_CLIP_TOLERANCE * (high - low)
    outside = (chunk < low - band) | (chunk > high + band)
    if np.any(outside):
        row, column = np.argwhere(outside)[0]
        value = float(chunk[int(row), int(column)])
        raise Pi05ActionInvalid(
            f"pi0.5 action[{int(row)}][{int(column)}]={value:g} is outside "
            f"declared bounds [{float(OSC_ACTION_LOW[int(column)]):g}, "
            f"{float(OSC_ACTION_HIGH[int(column)]):g}] (tolerance "
            f"{ACTION_CLIP_TOLERANCE:g} of range) from "
            f"{OSC_ACTION_BOUNDS_SOURCE}"
        )
    clipped = np.clip(chunk, low, high)
    clipped_count = int(np.count_nonzero(clipped != chunk))
    return clipped.astype(chunk.dtype, copy=False), clipped_count


def _array_to_png_b64(array: np.ndarray) -> str:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(
        buffer,
        format="PNG",
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _resize_rgb(image: np.ndarray, image_size: tuple[int, int] | None) -> np.ndarray:
    if image_size is None:
        return np.ascontiguousarray(image)
    width, height = image_size
    if image.shape[1] == width and image.shape[0] == height:
        return np.ascontiguousarray(image)
    from PIL import Image

    resized = Image.fromarray(np.ascontiguousarray(image)).resize(
        (width, height),
        resample=Image.Resampling.BILINEAR,
    )
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


_BATCH_REQUEST_ID_LOCK = threading.Lock()
_BATCH_REQUEST_ID_SEQUENCE = 0


def _next_batch_request_id(transport_nonce: str) -> str:
    global _BATCH_REQUEST_ID_SEQUENCE
    with _BATCH_REQUEST_ID_LOCK:
        _BATCH_REQUEST_ID_SEQUENCE += 1
        sequence = _BATCH_REQUEST_ID_SEQUENCE
    return f"{os.getpid()}:{sequence}:{transport_nonce}"


def seeded_batch_effective_seed(
    root_seeds: list[int],
    task_ids: list[str],
) -> int:
    """Return the stable seed for one explicitly composed seeded batch."""

    digest = hashlib.sha256(
        json.dumps(
            {
                "schema": "vifbench.pi05.batch_seed.v1",
                "root_seeds": sorted({int(value) for value in root_seeds}),
                "task_ids": sorted(str(value) for value in task_ids),
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") % (2**63)


class BatchedPi05Transport:
    """Worker-side synchronous transport backed by the parent's batch queue."""

    def __init__(
        self,
        request_queue: Any,
        response_queue: Any,
        response_index: int,
        *,
        timeout: float,
        batch_mode: str = "greedy",
        test_case_id: str | None = None,
        task_index: int | None = None,
        test_case_size: int | None = None,
        root_seed: int | None = None,
        task_id: str | None = None,
    ) -> None:
        if batch_mode not in {"test_case", "greedy"}:
            raise ValueError("batch_mode must be 'test_case' or 'greedy'")
        if batch_mode == "test_case":
            if not isinstance(test_case_id, str) or not test_case_id:
                raise ValueError("test_case batching requires test_case_id")
            if (
                not isinstance(task_index, int)
                or isinstance(task_index, bool)
                or task_index < 0
            ):
                raise ValueError("test_case batching requires task_index >= 0")
            if (
                not isinstance(test_case_size, int)
                or isinstance(test_case_size, bool)
                or test_case_size <= 0
                or task_index >= test_case_size
            ):
                raise ValueError("test_case batching requires a valid test_case_size")
        self.request_queue = request_queue
        self.response_queue = response_queue
        self.response_index = int(response_index)
        self.timeout = float(timeout)
        self.batch_mode = batch_mode
        self.test_case_id = test_case_id
        self.task_index = task_index
        self.test_case_size = test_case_size
        self.root_seed = root_seed
        self.task_id = task_id
        self._request_round = 0
        self._closed = False
        self._nonce = f"{id(self):x}:{time.monotonic_ns():x}"

    def __call__(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path != "/act":
            raise RuntimeError(f"batch transport does not support {path}")
        request_id = _next_batch_request_id(self._nonce)
        if self.batch_mode == "test_case":
            self.request_queue.put(
                (
                    "request",
                    self.response_index,
                    request_id,
                    payload,
                    self.test_case_id,
                    self.task_index,
                    self.test_case_size,
                    self._request_round,
                    self.root_seed,
                    self.task_id,
                )
            )
            self._request_round += 1
        else:
            self.request_queue.put((self.response_index, request_id, payload))
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise Pi05TransportTimeout(
                    f"pi0.5 batched request timed out after {self.timeout:g}s"
                )
            try:
                response_id, result = self.response_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise Pi05TransportTimeout(
                    f"pi0.5 batched request timed out after {self.timeout:g}s"
                ) from exc
            if response_id == request_id:
                break
        if not isinstance(result, dict):
            raise Pi05ServerContractError(
                "pi0.5 batch broker response must be an object"
            )
        failure = result.get("__vif_failure__")
        if isinstance(failure, Mapping):
            status = str(failure.get("status", "transport_error"))
            message = str(failure.get("message", "pi0.5 batch request failed"))
            if status == Pi05TransportTimeout.vif_status:
                raise Pi05TransportTimeout(message)
            if status == Pi05ServerContractError.vif_status:
                raise Pi05ServerContractError(message)
            raise Pi05TransportError(message)
        if "error" in result:
            raise Pi05TransportError(f"pi0.5 server error: {result['error']}")
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.batch_mode == "test_case":
            self.request_queue.put(
                (
                    "done",
                    self.test_case_id,
                    self.task_index,
                    self.test_case_size,
                    self._request_round,
                    self.root_seed,
                    self.task_id,
                )
            )


class Pi05BatchBroker:
    """Collect worker requests and forward one batched HTTP request."""

    _STOP = "__VIFBENCH_BATCH_STOP__"

    def __init__(
        self,
        request_queue: Any,
        response_queues: list[Any],
        *,
        server_url: str,
        timeout: float,
        upstream_transport: Callable[
            [str, dict[str, Any]], dict[str, Any]
        ]
        | None = None,
        max_batch: int,
        batch_window: float = 0.005,
        batch_mode: str = "greedy",
    ) -> None:
        if max_batch <= 0:
            raise ValueError("max_batch must be positive")
        if batch_window < 0.0:
            raise ValueError("batch_window must be non-negative")
        if batch_mode not in {"test_case", "greedy"}:
            raise ValueError("batch_mode must be 'test_case' or 'greedy'")
        self.request_queue = request_queue
        self.response_queues = response_queues
        self.server_url = server_url.rstrip("/")
        self.timeout = float(timeout)
        self.upstream_transport = upstream_transport
        self.max_batch = int(max_batch)
        self.batch_window = float(batch_window)
        self.batch_mode = batch_mode
        self.observations = 0
        self.batches = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("batch broker already started")
        self._thread = threading.Thread(
            target=self._serve,
            name="pi05-batch-broker",
            daemon=True,
        )
        self._thread.start()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.upstream_transport is not None:
            try:
                result = self.upstream_transport(path, payload)
            except Pi05TransportError:
                raise
            except (TimeoutError, socket.timeout, OSError) as exc:
                raise _transport_failure(path, exc) from exc
            if not isinstance(result, dict):
                raise Pi05ServerContractError(
                    "pi0.5 batch response must be an object"
                )
            if "error" in result:
                raise Pi05TransportError(f"pi0.5 server error: {result['error']}")
            return result
        if _payload_has_raw_image(payload):
            return _post_binary(
                self.server_url,
                path,
                payload,
                self.timeout,
            )
        return _post_json(
            self.server_url,
            path,
            payload,
            self.timeout,
        )

    def _reply(
        self,
        response_index: int,
        request_id: str,
        response: dict[str, Any],
    ) -> None:
        self.response_queues[response_index].put((request_id, response))

    @staticmethod
    def _failure_response(
        error: BaseException,
        *,
        batch_error: BaseException | None = None,
    ) -> dict[str, Any]:
        status = getattr(error, "vif_status", None)
        if not isinstance(status, str):
            status = Pi05TransportError.vif_status
        prefix = ""
        if batch_error is not None:
            prefix = (
                f"batch {type(batch_error).__name__}: {batch_error}; "
                "fallback "
            )
        return {
            "__vif_failure__": {
                "status": status,
                "type": type(error).__name__,
                "message": f"{prefix}{type(error).__name__}: {error}",
            }
        }

    def _serve_greedy(self) -> None:
        stopping = False
        while not stopping:
            item = self.request_queue.get()
            if item == self._STOP:
                break
            pending = [item]
            deadline = time.monotonic() + self.batch_window
            while len(pending) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                try:
                    candidate = self.request_queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if candidate == self._STOP:
                    stopping = True
                    break
                pending.append(candidate)
            requests = [
                payload for _response_index, _request_id, payload in pending
            ]
            try:
                response = self._post("/act_batch", {"requests": requests})
                results = response.get("results")
                if not isinstance(results, list) or len(results) != len(pending):
                    raise Pi05ServerContractError(
                        "pi0.5 /act_batch response requires one result per request"
                    )
            except Exception as batch_error:
                results = []
                for request in requests:
                    try:
                        results.append(self._post("/act", request))
                    except Exception as exc:
                        results.append(
                            self._failure_response(
                                exc,
                                batch_error=batch_error,
                            )
                        )
            for (
                response_index,
                request_id,
                _payload,
            ), result in zip(pending, results):
                if not isinstance(result, dict):
                    result = self._failure_response(
                        Pi05ServerContractError(
                            "batch result must be an object"
                        )
                    )
                self._reply(response_index, request_id, result)
            self.observations += len(pending)
            self.batches += 1

    @staticmethod
    def _test_case_dummy_payload(
        template: Mapping[str, Any],
        *,
        root_seed: int | None,
        task_id: str | None,
        request_round: int,
    ) -> dict[str, Any]:
        payload = dict(template)
        payload["reset"] = False
        if root_seed is not None:
            payload["seed_root"] = int(root_seed)
        if task_id is not None:
            payload["seed_task_id"] = str(task_id)
        if "seed" in payload:
            payload["seed"] = int(
                (
                    int(payload["seed"])
                    - int(payload.get("__vif_batch_round__", request_round))
                    + request_round
                )
                % (2**63)
            )
        payload.pop("__vif_batch_round__", None)
        return payload

    def _serve_grouped(self) -> None:
        test_cases: dict[str, dict[str, Any]] = {}
        stopping = False
        while not stopping:
            item = self.request_queue.get()
            if item == self._STOP:
                break
            if not isinstance(item, tuple) or not item:
                continue
            kind = item[0]
            if kind == "request" and len(item) == 10:
                (
                    _kind,
                    response_index,
                    request_id,
                    payload,
                    test_case_id,
                    task_index,
                    test_case_size,
                    request_round,
                    root_seed,
                    task_id,
                ) = item
                state = test_cases.setdefault(
                    str(test_case_id),
                    {
                        "size": int(test_case_size),
                        "requests": {},
                        "done_round": {},
                        "last_payload": {},
                        "root_seeds": {},
                        "task_ids": {},
                    },
                )
                if int(test_case_size) != state["size"]:
                    raise Pi05ServerContractError(
                        "test_case batch size changed during evaluation"
                    )
                round_requests = state["requests"].setdefault(
                    int(request_round), {}
                )
                if int(task_index) in round_requests:
                    raise Pi05ServerContractError(
                        "duplicate test_case batch task request"
                    )
                tagged_payload = dict(payload)
                tagged_payload["__vif_batch_round__"] = int(request_round)
                round_requests[int(task_index)] = (
                    int(response_index),
                    str(request_id),
                    tagged_payload,
                )
                state["last_payload"][int(task_index)] = tagged_payload
                state["root_seeds"][int(task_index)] = root_seed
                state["task_ids"][int(task_index)] = task_id
            elif kind == "done" and len(item) == 7:
                (
                    _kind,
                    test_case_id,
                    task_index,
                    test_case_size,
                    request_round,
                    root_seed,
                    task_id,
                ) = item
                state = test_cases.setdefault(
                    str(test_case_id),
                    {
                        "size": int(test_case_size),
                        "requests": {},
                        "done_round": {},
                        "last_payload": {},
                        "root_seeds": {},
                        "task_ids": {},
                    },
                )
                state["done_round"][int(task_index)] = int(request_round)
                state["root_seeds"][int(task_index)] = root_seed
                state["task_ids"][int(task_index)] = task_id
            else:
                raise Pi05ServerContractError(
                    "invalid grouped batch broker queue item"
                )

            for current_test_case_id in sorted(tuple(test_cases)):
                state = test_cases[current_test_case_id]
                size = int(state["size"])
                for request_round in sorted(tuple(state["requests"])):
                    pending = state["requests"][request_round]
                    ready = all(
                        task_index in pending
                        or state["done_round"].get(task_index, request_round + 1)
                        <= request_round
                        for task_index in range(size)
                    )
                    if not ready:
                        continue
                    templates = [
                        payload
                        for _response_index, _request_id, payload in pending.values()
                    ] or list(state["last_payload"].values())
                    if not templates:
                        continue
                    requests: list[dict[str, Any]] = []
                    live: list[tuple[int, int, str] | None] = []
                    for task_index in range(size):
                        if task_index in pending:
                            response_index, request_id, payload = pending[task_index]
                            request_payload = dict(payload)
                            request_payload.pop("__vif_batch_round__", None)
                            requests.append(request_payload)
                            live.append(
                                (task_index, response_index, request_id)
                            )
                            continue
                        template = state["last_payload"].get(
                            task_index, templates[0]
                        )
                        if "image_shm" in template:
                            # Finished sibling may have closed/unlinked its shm buffer;
                            # borrow a live blocked sibling's descriptor for the dummy slot.
                            template = templates[0]
                        requests.append(
                            self._test_case_dummy_payload(
                                template,
                                root_seed=state["root_seeds"].get(task_index),
                                task_id=state["task_ids"].get(task_index),
                                request_round=request_round,
                            )
                        )
                        live.append(None)
                    try:
                        response = self._post(
                            "/act_batch",
                            {"requests": requests},
                        )
                        results = response.get("results")
                        if (
                            not isinstance(results, list)
                            or len(results) != size
                        ):
                            raise Pi05ServerContractError(
                                "pi0.5 /act_batch response requires one "
                                "result per test_case task"
                            )
                    except Exception as batch_error:
                        results = []
                        for request in requests:
                            try:
                                fallback = self._post("/act", request)
                                fallback = dict(fallback)
                                fallback["batch_fallback"] = True
                                results.append(fallback)
                            except Exception as exc:
                                results.append(
                                    self._failure_response(
                                        exc,
                                        batch_error=batch_error,
                                    )
                                )
                    for target, result in zip(live, results):
                        if target is None:
                            continue
                        _task_index, response_index, request_id = target
                        if not isinstance(result, dict):
                            result = self._failure_response(
                                Pi05ServerContractError(
                                    "batch result must be an object"
                                )
                            )
                        self._reply(response_index, request_id, result)
                    self.observations += len(pending)
                    self.batches += 1
                    del state["requests"][request_round]
                if (
                    len(state["done_round"]) == size
                    and not state["requests"]
                ):
                    del test_cases[current_test_case_id]

    def _serve(self) -> None:
        if self.batch_mode == "test_case":
            self._serve_grouped()
        else:
            self._serve_greedy()

    def close(self) -> None:
        if self._thread is None:
            return
        self.request_queue.put(self._STOP)
        self._thread.join(timeout=max(self.timeout, 1.0))
        if self._thread.is_alive():
            raise Pi05TransportTimeout("pi0.5 batch broker did not stop")
        self._thread = None


class Pi05ClientPolicy:
    """Act-protocol policy that buffers native pi0.5 action chunks."""

    requires_pixels = True
    control_rate_budget = True

    def __init__(
        self,
        server_url: str,
        *,
        timeout: float = 120.0,
        chunk_budget: int = 512,
        replan_every: int | None = 10,
        image_size: tuple[int, int] | None = None,
        transport: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        image_transport: str | None = None,
    ) -> None:
        if not isinstance(server_url, str) or not server_url.strip():
            raise ValueError("server_url must be a non-empty URL")
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout <= 0.0
        ):
            raise ValueError("timeout must be finite and positive")
        if (
            not isinstance(chunk_budget, int)
            or isinstance(chunk_budget, bool)
            or chunk_budget <= 0
        ):
            raise ValueError("chunk_budget must be a positive integer")
        if replan_every is not None and (
            not isinstance(replan_every, int)
            or isinstance(replan_every, bool)
            or replan_every <= 0
        ):
            raise ValueError("replan_every must be a positive integer or None")
        if image_size is not None:
            if (
                not isinstance(image_size, tuple)
                or len(image_size) != 2
                or any(
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value <= 0
                    for value in image_size
                )
            ):
                raise ValueError("image_size must be a (width, height) tuple")
        self.server_url = server_url.rstrip("/")
        self.timeout = float(timeout)
        self.chunk_budget = int(chunk_budget)
        self.replan_every = replan_every
        self.image_size = image_size
        self.image_transport = _resolve_image_transport(image_transport)
        self._transport = transport
        self._shm_channel: SharedMemoryFrameChannel | None = None
        self._actions: deque[list[float]] = deque()
        self._chunks_requested = 0
        self._actions_emitted = 0
        self._server_chunk_lengths: list[int] = []
        self._executed_chunk_lengths: list[int] = []
        self._clipped_action_values = 0
        self._done_after_buffer = False
        self._pending_reset = True
        self._reset = False
        self._instruction_text: str | None = None
        self._rollout_seed: int | None = None
        self._rollout_root_seed: int | None = None
        self._rollout_task_id: str | None = None
        self._server_effective_seeds: list[int | None] = []
        self._server_batch_fallbacks: list[bool] = []

    def set_rollout_seed(
        self,
        seed: int,
        *,
        root_seed: int | None = None,
        task_id: str | None = None,
    ) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("rollout seed must be a non-negative integer")
        if root_seed is not None and (
            not isinstance(root_seed, int)
            or isinstance(root_seed, bool)
            or root_seed < 0
        ):
            raise ValueError("root seed must be a non-negative integer")
        if task_id is not None and (
            not isinstance(task_id, str) or not task_id
        ):
            raise ValueError("task_id must be a non-empty string")
        self._rollout_seed = int(seed)
        self._rollout_root_seed = None if root_seed is None else int(root_seed)
        self._rollout_task_id = task_id

    def close(self) -> None:
        if self._shm_channel is not None:
            self._shm_channel.close()
            self._shm_channel = None

    def __enter__(self) -> Pi05ClientPolicy:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_shm_channel"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._shm_channel = None

    def __deepcopy__(self, memo: dict[int, Any]) -> Pi05ClientPolicy:
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            if key == "_shm_channel":
                setattr(clone, key, None)
            else:
                setattr(clone, key, copy.deepcopy(value, memo))
        return clone

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            if self._transport is not None:
                result = self._transport(path, payload)
            elif _payload_has_raw_image(payload):
                result = _post_binary(
                    self.server_url,
                    path,
                    payload,
                    self.timeout,
                )
            else:
                result = _post_json(
                    self.server_url,
                    path,
                    payload,
                    self.timeout,
                )
        except Pi05TransportError:
            raise
        except (TimeoutError, socket.timeout, OSError) as exc:
            raise _transport_failure(path, exc) from exc
        if not isinstance(result, dict):
            raise Pi05ServerContractError(
                f"pi0.5 server {path} response must be an object"
            )
        if "error" in result:
            raise Pi05TransportError(f"pi0.5 server error: {result['error']}")
        return result

    def reset(self, policy_input: Mapping[str, Any]) -> None:
        instruction_view = policy_input.get("instruction")
        if not isinstance(instruction_view, Mapping):
            raise ValueError("policy input has no instruction view")
        if instruction_view.get("c") != c1_text:
            raise ValueError("pi0.5 sends text only and supports only c1 instructions")
        instruction = instruction_view.get("text")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("pi0.5 evaluation requires c1 instruction text")
        self._actions.clear()
        self._chunks_requested = 0
        self._actions_emitted = 0
        self._server_chunk_lengths.clear()
        self._executed_chunk_lengths.clear()
        self._server_effective_seeds.clear()
        self._clipped_action_values = 0
        self._server_batch_fallbacks.clear()
        self._done_after_buffer = False
        self._pending_reset = True
        self._reset = True
        self._instruction_text = instruction

    def _observation_payload(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        if self._instruction_text is None:
            raise RuntimeError("Pi05ClientPolicy.reset did not store instruction text")
        if "image" not in obs or "state" not in obs:
            raise ValueError("pi0.5 observation requires image and state")
        image = np.asarray(obs["image"])
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("pi0.5 image must be HWC RGB uint8")
        image = _resize_rgb(image, self.image_size)
        state = np.asarray(obs["state"], dtype=np.float32)
        width = getattr(self, "_server_state_dim", None)
        if width != PROPRIO_STATE_DIM and state.shape == (PROPRIO_STATE_DIM,):
            # Servers that do not declare the 24-D state schema are 9-D checkpoints; send the prefix.
            state = state[:CONTROL_STATE_DIM]
        if state.shape not in ((CONTROL_STATE_DIM,), (PROPRIO_STATE_DIM,)) or not np.isfinite(state).all():
            raise ValueError(
                "pi0.5 state must be finite state9 or state24"
            )
        payload: dict[str, Any] = {
            "state": [float(value) for value in state],
            "instruction_text": self._instruction_text,
            "reset": bool(self._pending_reset),
        }
        if self.image_transport == IMAGE_TRANSPORT_SHM:
            if self._shm_channel is None:
                self._shm_channel = SharedMemoryFrameChannel()
            payload["image_shm"] = self._shm_channel.write(image)
        elif self.image_transport == IMAGE_TRANSPORT_RAW_BINARY:
            payload["image_raw"] = np.ascontiguousarray(image, dtype=np.uint8)
        else:
            payload["image_png_b64"] = _array_to_png_b64(image)
        if self._rollout_seed is not None:
            payload["seed"] = int(
                (self._rollout_seed + self._chunks_requested) % (2**63)
            )
            if self._rollout_root_seed is not None:
                payload["seed_root"] = self._rollout_root_seed
            if self._rollout_task_id is not None:
                payload["seed_task_id"] = self._rollout_task_id
        return payload

    def _request_chunk(self, obs: Mapping[str, Any]) -> None:
        response = self._post("/act", self._observation_payload(obs))
        self._pending_reset = False
        effective_seed = response.get("effective_seed")
        if effective_seed is not None:
            if (
                not isinstance(effective_seed, int)
                or isinstance(effective_seed, bool)
                or effective_seed < 0
            ):
                raise Pi05ServerContractError(
                    "pi0.5 server response.effective_seed must be a non-negative int"
                )
        self._server_effective_seeds.append(effective_seed)
        self._server_batch_fallbacks.append(
            bool(response.get("batch_fallback", False))
        )
        done = response.get("done", False)
        if not isinstance(done, bool):
            raise Pi05ServerContractError(
                "pi0.5 server response.done must be bool"
            )
        raw_chunk = response.get("actions", response.get("action_chunk"))
        if not isinstance(raw_chunk, list):
            raise Pi05ServerContractError(
                "pi0.5 server response requires actions"
            )
        try:
            chunk = np.asarray(raw_chunk, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise Pi05ActionInvalid("pi0.5 actions must be a numeric matrix") from exc
        if chunk.shape == (0,):
            chunk = np.empty((0, OSC_ACTION_DIM), dtype=np.float32)
        chunk, clipped_count = _validate_action_chunk(chunk)
        self._clipped_action_values += clipped_count
        if not len(chunk) and not done:
            raise Pi05TransportError(
                "pi0.5 server returned an empty non-terminal chunk"
            )
        self._server_chunk_lengths.append(int(len(chunk)))
        chunk = chunk[: self.execution_horizon(len(chunk))]
        self._executed_chunk_lengths.append(int(len(chunk)))
        self._actions.extend([float(value) for value in action] for action in chunk)
        self._chunks_requested += 1
        self._done_after_buffer = done

    def act(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        if not self._reset:
            raise RuntimeError("Pi05ClientPolicy.act called before reset")
        if not self._actions:
            if self._done_after_buffer or self._chunks_requested >= self.chunk_budget:
                return {"done": True}
            self._request_chunk(obs)
        if self._actions:
            self._actions_emitted += 1
            return {"osc": self._actions.popleft()}
        return {"done": True}

    def diagnostics(self) -> dict[str, Any]:
        """Return detached chunk/request counters for audit artifacts."""

        return {
            "chunks_requested": self._chunks_requested,
            "actions_emitted": self._actions_emitted,
            "buffered_actions": len(self._actions),
            "server_chunk_lengths": list(self._server_chunk_lengths),
            "executed_chunk_lengths": list(self._executed_chunk_lengths),
            "clipped_action_values": self._clipped_action_values,
            "chunk_budget": self.chunk_budget,
            "replan_every": self.replan_every,
            "execute_controls": self.replan_every,
            "image_size": None
            if self.image_size is None
            else list(self.image_size),
            "image_transport": self.image_transport,
            "rollout_seed": self._rollout_seed,
            "rollout_root_seed": self._rollout_root_seed,
            "rollout_task_id": self._rollout_task_id,
            "server_effective_seeds": list(self._server_effective_seeds),
            "server_batch_fallbacks": list(self._server_batch_fallbacks),
        }

    def execution_horizon(self, server_chunk_steps: int) -> int:
        """Return how many actions this client will consume from a server chunk."""

        if (
            not isinstance(server_chunk_steps, int)
            or isinstance(server_chunk_steps, bool)
            or server_chunk_steps < 0
        ):
            raise ValueError("server_chunk_steps must be a nonnegative integer")
        if self.replan_every is None:
            return server_chunk_steps
        return min(server_chunk_steps, self.replan_every)

    @property
    def clipped_action_values(self) -> int:
        """Action values clipped into the declared bounds since the last reset."""

        return self._clipped_action_values

    def server_identity(self) -> dict[str, Any]:
        """Return stable health fields used to invalidate resume sidecars."""

        health = _get_json(self.server_url, "/health", self.timeout)
        if not health.get("resolved_checkpoint"):
            raise Pi05ServerContractError(
                "pi0.5 server health has no resolved checkpoint"
            )
        width = health.get("state_dim", CONTROL_STATE_DIM)
        if width not in (CONTROL_STATE_DIM, PROPRIO_STATE_DIM):
            raise Pi05ServerContractError("unsupported policy state width")
        if width == PROPRIO_STATE_DIM and health.get("state_schema") != PROPRIO_SCHEMA_ID:
            raise Pi05ServerContractError("server must declare the state schema")
        self._server_state_dim = width
        return dict(health)


__all__ = [
    "BINARY_CONTENT_TYPE",
    "BINARY_FRAME_MAGIC",
    "BINARY_FRAME_VERSION",
    "BatchedPi05Transport",
    "IMAGE_TRANSPORT_ENV",
    "IMAGE_TRANSPORT_PNG_B64",
    "IMAGE_TRANSPORT_RAW_BINARY",
    "IMAGE_TRANSPORT_SHM",
    "Pi05ActionInvalid",
    "Pi05BatchBroker",
    "Pi05ClientPolicy",
    "Pi05ServerContractError",
    "Pi05TransportError",
    "Pi05TransportTimeout",
    "SharedMemoryFrameChannel",
    "VALID_IMAGE_TRANSPORTS",
    "decode_binary_payload",
    "decode_observation_image",
    "encode_binary_payload",
    "seeded_batch_effective_seed",
]
