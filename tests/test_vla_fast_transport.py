"""Unit tests for Tier A4 zero-compression raw binary and shared_memory VLA frame transport."""

from __future__ import annotations

import copy
import json
import pickle
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest

from vifbench.core.axes import c1_text
from vifbench.eval.vla_client import (
    BINARY_CONTENT_TYPE,
    IMAGE_TRANSPORT_ENV,
    IMAGE_TRANSPORT_PNG_B64,
    IMAGE_TRANSPORT_RAW_BINARY,
    IMAGE_TRANSPORT_SHM,
    BatchedPi05Transport,
    Pi05BatchBroker,
    Pi05ClientPolicy,
    SharedMemoryFrameChannel,
    decode_binary_payload,
    decode_observation_image,
    encode_binary_payload,
)


def _sample_rgb(seed: int, height: int = 512, width: int = 640) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def _policy_input(text: str = "pick up the red block") -> dict[str, Any]:
    return {"instruction": {"c": c1_text, "text": text}}


class _LocalBinaryAndShmHTTP:
    """Minimal HTTP server accepting legacy JSON, shm JSON, and raw binary framing."""

    def __init__(self) -> None:
        self.received_images: list[np.ndarray] = []
        self.received_paths: list[str] = []
        self.received_content_types: list[str] = []
        self.url = ""
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _LocalBinaryAndShmHTTP:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                raw = self.rfile.read(length)
                ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                owner.received_paths.append(self.path)
                owner.received_content_types.append(ctype)
                if ctype == BINARY_CONTENT_TYPE or raw[:4] == b"VIFB":
                    payload = decode_binary_payload(raw)
                else:
                    payload = json.loads(raw.decode("utf-8"))

                action = [[0.01, -0.01, 0.0, 0.0, 0.0, 0.0, 0.5]] * 4
                if self.path == "/act_batch":
                    results = []
                    for item in payload["requests"]:
                        owner.received_images.append(decode_observation_image(item))
                        results.append({"actions": action, "done": False})
                    resp: dict[str, Any] = {"results": results}
                else:
                    owner.received_images.append(decode_observation_image(payload))
                    resp = {"actions": action, "done": False}
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError as exc:
            pytest.skip(f"local HTTP sockets unavailable: {exc}")
        port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        assert self._server is not None
        assert self._thread is not None
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def test_shared_memory_frame_channel_roundtrip_and_resize():
    small = _sample_rgb(1, 224, 224)
    large = _sample_rgb(2, 512, 640)
    with SharedMemoryFrameChannel() as channel:
        desc1 = channel.write(small)
        assert desc1["shape"] == [224, 224, 3]
        assert desc1["nbytes"] == 224 * 224 * 3
        out1 = SharedMemoryFrameChannel.read(desc1)
        assert np.array_equal(out1, small)

        # Growing to a larger frame allocates a larger buffer and remains bit-identical.
        desc2 = channel.write(large)
        assert desc2["shape"] == [512, 640, 3]
        assert desc2["name"] != desc1["name"]
        out2 = SharedMemoryFrameChannel.read(desc2)
        assert np.array_equal(out2, large)

        # Shrinking reuses the existing larger shm buffer without reallocating.
        desc3 = channel.write(small)
        assert desc3["name"] == desc2["name"]
        out3 = SharedMemoryFrameChannel.read(desc3)
        assert np.array_equal(out3, small)


def test_binary_payload_roundtrip_single_and_batch():
    img_a = _sample_rgb(10, 224, 224)
    img_b = _sample_rgb(11, 512, 640)
    single = {
        "image_raw": img_a,
        "state": [0.1] * 9,
        "instruction_text": "move block",
        "reset": True,
    }
    blob = encode_binary_payload(single)
    decoded = decode_binary_payload(blob)
    assert decoded["instruction_text"] == "move block"
    assert decoded["reset"] is True
    assert np.array_equal(decoded["image_raw"], img_a)
    assert np.array_equal(decode_observation_image(decoded), img_a)

    batch = {
        "requests": [
            {"image_raw": img_a, "state": [0.0] * 9, "instruction_text": "a", "reset": True},
            {"image_raw": img_b, "state": [1.0] * 9, "instruction_text": "b", "reset": False},
        ]
    }
    decoded_batch = decode_binary_payload(encode_binary_payload(batch))
    assert len(decoded_batch["requests"]) == 2
    assert np.array_equal(decoded_batch["requests"][0]["image_raw"], img_a)
    assert np.array_equal(decoded_batch["requests"][1]["image_raw"], img_b)

    with pytest.raises(ValueError, match="magic"):
        decode_binary_payload(b"BAD!12345")


@pytest.mark.parametrize(
    "mode",
    [IMAGE_TRANSPORT_PNG_B64, IMAGE_TRANSPORT_SHM, IMAGE_TRANSPORT_RAW_BINARY],
)
def test_client_policy_http_roundtrip_all_modes(mode):
    frame = _sample_rgb(21, 224, 224)
    state = np.linspace(-0.5, 0.5, 9, dtype=np.float32)
    with _LocalBinaryAndShmHTTP() as server:
        with Pi05ClientPolicy(server.url, image_transport=mode, replan_every=4) as policy:
            policy.reset(_policy_input())
            out = policy.act({"image": frame, "state": state})
            assert "osc" in out
            assert policy.diagnostics()["image_transport"] == mode
        assert len(server.received_images) == 1
        assert np.array_equal(server.received_images[0], frame)
        if mode == IMAGE_TRANSPORT_RAW_BINARY:
            assert server.received_content_types == [BINARY_CONTENT_TYPE]
        else:
            assert server.received_content_types == ["application/json"]


def test_env_var_selects_image_transport_and_deepcopy_detaches_shm(monkeypatch):
    monkeypatch.setenv(IMAGE_TRANSPORT_ENV, IMAGE_TRANSPORT_SHM)
    frame = _sample_rgb(33, 64, 80)
    with Pi05ClientPolicy("http://127.0.0.1:1") as policy:
        assert policy.image_transport == IMAGE_TRANSPORT_SHM
        policy.reset(_policy_input())
        payload = policy._observation_payload({"image": frame, "state": np.zeros(9, dtype=np.float32)})
        assert "image_shm" in payload
        assert policy._shm_channel is not None

        cloned = copy.deepcopy(policy)
        assert cloned._shm_channel is None
        unpickled = pickle.loads(pickle.dumps(policy))
        assert unpickled._shm_channel is None


@pytest.mark.parametrize("mode", [IMAGE_TRANSPORT_SHM, IMAGE_TRANSPORT_RAW_BINARY])
def test_batch_broker_and_grouped_workers_roundtrip(mode):
    frames = [_sample_rgb(40 + i, 128, 160) for i in range(3)]
    state = np.zeros(9, dtype=np.float32)
    with _LocalBinaryAndShmHTTP() as server:
        req_q: queue.Queue[Any] = queue.Queue()
        resp_qs = [queue.Queue() for _ in range(3)]
        broker = Pi05BatchBroker(
            req_q,
            resp_qs,
            server_url=server.url,
            timeout=5.0,
            max_batch=3,
            batch_mode="test_case",
        )
        broker.start()
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            transport = BatchedPi05Transport(
                req_q,
                resp_qs[idx],
                idx,
                timeout=5.0,
                batch_mode="test_case",
                test_case_id="tc_1",
                task_index=idx,
                test_case_size=3,
                root_seed=0,
                task_id=f"task_{idx}",
            )
            try:
                with Pi05ClientPolicy(
                    server.url,
                    transport=transport,
                    image_transport=mode,
                    replan_every=1,
                ) as policy:
                    policy.reset(_policy_input(f"task {idx}"))
                    # Task 0 finishes after 1 chunk; tasks 1 and 2 request a 2nd chunk
                    # (exercising grouped dummy-slot padding when task 0 has closed shm).
                    rounds = 1 if idx == 0 else 2
                    for _ in range(rounds):
                        out = policy.act({"image": frames[idx], "state": state})
                        assert "osc" in out
            except BaseException as exc:
                errors.append(exc)
            finally:
                transport.close()

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        broker.close()

        assert not errors, errors
        assert server.received_paths == ["/act_batch", "/act_batch"]
        assert len(server.received_images) == 6
        # Round 0: exact frames[0], frames[1], frames[2]
        for i in range(3):
            assert np.array_equal(server.received_images[i], frames[i])
        # Round 1: slots 1 & 2 match frames[1], frames[2]; slot 0 dummy borrowed live sibling frame
        assert np.array_equal(server.received_images[4], frames[1])
        assert np.array_equal(server.received_images[5], frames[2])
