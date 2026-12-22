"""Public policy transport checks without simulator dependencies."""
from contextlib import contextmanager
import base64
import hashlib
import http.client
import io
import json
import socket
import threading
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import pytest

from vifbench.interface.contracts import (
    ActionChunk, Instruction, Observation, PolicyOutputInvalid, STATE_SCHEMA, validate_chunk,
)
from vifbench.interface.reference import HoldPolicy, RecordedActions
from vifbench.interface.remote import (
    PROTOCOL, ContractMismatch, RemoteError, RemotePolicy, RemoteTimeout, load_factory, make_server,
)
from vifbench.interface.sampling import uniform_indices


@contextmanager
def running_server(factory=HoldPolicy, handler=None, **kwargs):
    server = make_server(factory, port=0, **kwargs)
    if handler is not None:
        server.RequestHandlerClass = handler(server.RequestHandlerClass)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


def request(url, path, body=None, method="POST", *, raw=None, headers=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body, allow_nan=False).encode())
    req = urllib.request.Request(url + path, data=data, headers=headers or {}, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(req, timeout=2)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        raw = response.read()
        return response.code, json.loads(raw) if raw else None


def upload_clip(url, frames):
    raw = frames.tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    status, _ = request(url, f"/clips/{digest}", method="PUT", raw=raw,
                        headers={"X-VIF-Shape": ",".join(map(str, frames.shape))})
    return digest, status


def instruction(frames=None, **kwargs):
    if frames is None:
        frames = np.arange(2 * 224 * 224 * 3, dtype=np.uint8).reshape(2, 224, 224, 3)
    return Instruction(frames, step_budget=100, action_contract={"tool": "hold"}, **kwargs)


def observation(image=None, state=None, index=0):
    image = np.zeros((224, 224, 3), np.uint8) if image is None else image
    state = np.zeros(24, np.float32) if state is None else state
    return Observation(image, state, index, 100 - index, command_memory={"private": "never send"})


class RecordingOpener:
    def __init__(self, opener):
        self.opener, self.requests = opener, []

    def open(self, req, *args, **kwargs):
        self.requests.append((req.get_method(), req.full_url, req.data))
        return self.opener.open(req, *args, **kwargs)

    def bodies(self, path):
        return [json.loads(data) for method, url, data in self.requests
                if method == "POST" and url.endswith(path)]


def record(client):
    client.opener = RecordingOpener(client.opener)
    return client.opener


def test_health_handshake_and_proxy_environment(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    model = {"name": "scripted", "checkpoint_sha256": "a" * 64, "step": 12}
    with running_server(model=model, deterministic=True, max_chunk=32, max_sessions=3) as (_, url):
        status, health = request(url, "/health", method="GET")
        assert status == 200
        assert health == {
            "protocol": PROTOCOL, "model": model,
            "capabilities": {"state_schema": STATE_SCHEMA, "max_chunk": 32,
                             "max_sessions": 3, "deterministic": True},
        }
        client = RemotePolicy(url)
        assert client.identity == health
        assert RemotePolicy(url, health=health).identity == health
        client.close()


@pytest.mark.parametrize("field,value", [("protocol", "vif-policy/0"), ("state_schema", "other")])
def test_incompatible_health_is_refused(field, value):
    def wrong_health(base):
        class Handler(base):
            def do_GET(self):
                health = {"protocol": PROTOCOL, "capabilities": {"state_schema": STATE_SCHEMA}}
                if field == "protocol":
                    health[field] = value
                else:
                    health["capabilities"][field] = value
                self.reply(200, health)
        return Handler

    with running_server(handler=wrong_health) as (_, url):
        with pytest.raises(ContractMismatch) as caught:
            RemotePolicy(url)
        assert caught.value.vif_status == "server_contract_error"


def test_clip_uploaded_once_for_two_sessions():
    puts = []

    def count_puts(base):
        class Handler(base):
            def do_PUT(self):
                puts.append(self.path)
                super().do_PUT()
        return Handler

    clip = instruction()
    digest = hashlib.sha256(clip.frames.tobytes()).hexdigest()
    with running_server(handler=count_puts) as (_, url):
        clients = [RemotePolicy(url), RemotePolicy(url)]
        try:
            for client in clients:
                client.reset(clip, 7)
            assert clients[0].session != clients[1].session
            assert puts == [f"/clips/{digest}"]
            assert request(url, f"/clips/{digest}", method="HEAD")[0] == 200
        finally:
            for client in clients:
                client.close()


@pytest.mark.parametrize("problem", ["path", "shape", "dimensions", "length", "hash"])
def test_clip_upload_validation(problem):
    raw = np.zeros((1, 224, 224, 3), np.uint8).tobytes()
    digest, shape = hashlib.sha256(raw).hexdigest(), "1,224,224,3"
    if problem == "path":
        digest, raw = "A" * 64, b"x"
    elif problem == "shape":
        shape, raw = "0,224,224,3", b"x"
    elif problem == "dimensions":
        shape, raw = "1,223,224,3", b"x"
    elif problem == "length":
        raw = b"x"
    else:
        digest = "0" * 64
    with running_server() as (_, url):
        status, body = request(url, f"/clips/{digest}", method="PUT", raw=raw,
                               headers={"X-VIF-Shape": shape})
        assert status == 400 and "error" in body
        if problem == "path":
            assert request(url, f"/clips/{digest}", method="HEAD")[0] == 400


def test_clip_lru_and_live_session_pinning():
    clips = [np.full((1, 224, 224, 3), value, np.uint8) for value in range(4)]
    with running_server(clip_cache_bytes=2 * clips[0].nbytes) as (_, url):
        first, status = upload_clip(url, clips[0])
        assert status == 200
        second, status = upload_clip(url, clips[1])
        assert status == 200
        assert request(url, f"/clips/{first}", method="HEAD")[0] == 200
        third, status = upload_clip(url, clips[2])
        assert status == 200
        assert request(url, f"/clips/{second}", method="HEAD")[0] == 404
        clients = [RemotePolicy(url) for _ in range(3)]
        try:
            for client, clip in zip(clients, [clips[0], clips[0], clips[2]]):
                client.reset(instruction(clip), 0)
            assert upload_clip(url, clips[3])[1] == 400
            clients[0].close()
            assert upload_clip(url, clips[3])[1] == 400
            assert request(url, f"/clips/{first}", method="HEAD")[0] == 200
            assert request(url, f"/clips/{third}", method="HEAD")[0] == 200
            clients[1].close()
            fourth, status = upload_clip(url, clips[3])
            assert status == 200
            assert request(url, f"/clips/{first}", method="HEAD")[0] == 404
            assert request(url, f"/clips/{third}", method="HEAD")[0] == 200
            assert request(url, f"/clips/{fourth}", method="HEAD")[0] == 200
        finally:
            for client in clients:
                client.close()


def test_json_and_clip_body_limits():
    frame_bytes = 224 * 224 * 3
    with running_server(clip_cache_bytes=frame_bytes - 1) as (server, url):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        try:
            connection.putrequest("POST", "/reset")
            connection.putheader("Content-Length", str(16 * 1024**2 + 1))
            connection.endheaders()
            response = connection.getresponse()
            assert response.status == 400
            assert "error" in json.loads(response.read())
        finally:
            connection.close()
        assert request(url, "/reset", raw=b'{"session":NaN}')[0] == 400
        status, _ = request(url, "/clips/" + "0" * 64, method="PUT", raw=b"x",
                            headers={"X-VIF-Shape": "1,224,224,3"})
        assert status == 400


@pytest.mark.parametrize("length", [0, 5, 6])
def test_recorded_actions_match_in_process_byte_for_byte(tmp_path, length):
    clip = instruction()
    digest = hashlib.sha256(clip.frames.tobytes()).hexdigest()
    rows = np.random.default_rng(12).uniform(-0.9, 0.9, (length, 7)).astype(np.float32)
    table = tmp_path / "actions.npz"
    np.savez(table, **{digest: rows})
    factory = lambda: RecordedActions(table, chunk=4, execute=3)
    direct = factory()

    class Camera:
        reads = 0

        def __array__(self, dtype=None, copy=None):
            self.reads += 1
            return np.zeros((224, 224, 3), np.uint8)

    camera = Camera()
    with running_server(factory) as (_, url):
        client = RemotePolicy(url)
        try:
            direct.reset(clip, 9)
            client.reset(clip, 9)
            for decision in range(4):
                expected = direct.act(observation(camera))
                actual = client.act(observation())
                assert actual.actions.dtype == np.float32
                assert actual.actions.shape == expected.actions.shape
                assert actual.actions.tobytes() == expected.actions.tobytes()
                assert (actual.execute, actual.stop_at) == (expected.execute, expected.stop_at)
                available = max(0, length - decision * 3)
                assert actual.stop_at == (available if available < 3 else None)
            assert camera.reads == 4
        finally:
            client.close()


def test_image_state_and_clip_arrive_exactly():
    policies = []

    class Capture(HoldPolicy):
        def reset(self, instruction, seed):
            self.instruction, self.seed = instruction, seed

        def act(self, obs):
            self.image, self.state = obs.image.copy(), obs.state.copy()
            self.control_index, self.remaining = obs.control_index, obs.remaining
            return super().act(obs)

    def factory():
        policy = Capture()
        policies.append(policy)
        return policy

    image = np.random.default_rng(4).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    state = np.linspace(-1, 1, 24, dtype=np.float32)
    state[:6] = [0.1, -0.1, 1e-30, -0.0, np.nextafter(np.float32(0), np.float32(1)), 1e20]
    clip = instruction()
    with running_server(factory) as (_, url):
        client = RemotePolicy(url)
        try:
            client.reset(clip, 123)
            client.act(observation(image, state, 17))
            received = policies[0]
            assert received.image.tobytes() == image.tobytes()
            assert received.state.tobytes() == state.tobytes()
            assert (received.control_index, received.remaining) == (17, 83)
            assert received.instruction.frames.tobytes() == clip.frames.tobytes()
            assert not received.instruction.frames.flags.writeable
            np.testing.assert_array_equal(received.instruction.timestamps_s, clip.timestamps_s)
            assert received.seed == 123
            assert client.policy_seconds > 0
        finally:
            client.close()


def test_only_allowlisted_public_keys_are_sent():
    action_contract = {"bounds": np.array([0.1, 0.2], np.float32), "nested": {"step": np.int64(2)}}
    clip = Instruction(instruction().frames, 100, action_contract)
    with running_server() as (_, url):
        client = RemotePolicy(url)
        recorded = record(client)
        try:
            client.reset(clip, 3)
            client.act(observation())
            client.act(observation(index=1))
            reset, = recorded.bodies("/reset")
            assert set(reset) == {"session", "clip_sha256", "shape", "fps", "step_budget",
                                  "control_dt", "action_contract", "state_schema", "seed"}
            assert reset["shape"] == list(clip.frames.shape)
            assert reset["action_contract"] == {"bounds": action_contract["bounds"].tolist(),
                                                 "nested": {"step": 2}}
            acts = recorded.bodies("/act")
            for body in acts:
                assert set(body) == {"session", "request_id", "control_index", "remaining", "front_png", "state"}
            assert [body["request_id"] for body in acts] == [1, 2]
            assert acts[0]["front_png"] == acts[1]["front_png"]
            client.close()
            client.reset(Instruction(None, 100, action_contract, text="press the cat"), 4)
            text_reset = recorded.bodies("/reset")[-1]
            assert set(text_reset) == {"session", "text", "step_budget", "control_dt",
                                       "action_contract", "state_schema", "seed"}
            assert text_reset["text"] == "press the cat"
        finally:
            client.close()


@pytest.mark.parametrize("problem", ["empty", "base64", "not_png", "jpeg", "size"])
def test_act_requires_valid_base64_224_pixel_png(problem):
    if problem == "empty":
        image = ""
    elif problem == "base64":
        image = "%%%"
    elif problem == "not_png":
        image = base64.b64encode(b"not an image").decode()
    else:
        buffer = io.BytesIO()
        Image.new("RGB", (223, 224) if problem == "size" else (224, 224)).save(
            buffer, format="JPEG" if problem == "jpeg" else "PNG")
        image = base64.b64encode(buffer.getvalue()).decode()
    with running_server() as (_, url):
        client = RemotePolicy(url)
        recorded = record(client)
        try:
            client.reset(instruction(), 0)
            client.act(observation())
            body, = recorded.bodies("/act")
            body.update(request_id=2, front_png=image)
            assert request(url, "/act", body)[0] == 400
            client.act(observation(index=1))
        finally:
            client.close()


@pytest.mark.parametrize("chunk", [
    ActionChunk(np.full((1, 7), np.nan, np.float32), 1),
    ActionChunk(np.zeros(7, np.float32), 1),
    ActionChunk(np.zeros((1, 7), np.float32), 0),
    ActionChunk(np.zeros((1, 7), np.float32), 1, 2),
    ActionChunk(np.full((1, 7), 2.0, np.float32), 1),
], ids=["nan", "shape", "execute_zero", "stop_past_execute", "out_of_range"])
def test_invalid_policy_output_is_scored_failure(chunk):
    class Invalid(HoldPolicy):
        def act(self, obs):
            return chunk

    with running_server(Invalid) as (_, url):
        client = RemotePolicy(url)
        try:
            client.reset(instruction(), 0)
            with pytest.raises(PolicyOutputInvalid) as caught:
                client.act(observation())
            assert caught.value.vif_status == "action_invalid"
        finally:
            client.close()


def test_tolerated_values_remain_unclipped_on_wire():
    class Tolerated(HoldPolicy):
        def act(self, obs):
            return ActionChunk(np.full((1, 7), 1.2, np.float32), 1)

    with running_server(Tolerated) as (_, url):
        client = RemotePolicy(url)
        try:
            client.reset(instruction(), 0)
            chunk = client.act(observation())
            np.testing.assert_array_equal(chunk.actions, np.full((1, 7), 1.2, np.float32))
            clipped, count, stop_at = validate_chunk(chunk)
            np.testing.assert_array_equal(clipped, np.ones((1, 7), np.float32))
            assert count == 7 and stop_at is None
        finally:
            client.close()


def test_policy_exception_is_transport_error_without_retry():
    calls = []

    class Broken(HoldPolicy):
        def act(self, obs):
            calls.append(1)
            raise RuntimeError("policy failed")

    with running_server(Broken) as (_, url):
        client = RemotePolicy(url)
        try:
            client.reset(instruction(), 0)
            with pytest.raises(RemoteError) as caught:
                client.act(observation())
            assert caught.value.vif_status == "transport_error"
            assert calls == [1]
        finally:
            client.close()


def test_dead_server_is_transport_error():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        with pytest.raises(RemoteError) as caught:
            RemotePolicy(f"http://127.0.0.1:{port}", timeout=0.1)
    assert caught.value.vif_status == "transport_error"


def test_slow_policy_is_transport_timeout_without_retry():
    entered, release = threading.Event(), threading.Event()
    calls = []

    class Slow(HoldPolicy):
        def act(self, obs):
            calls.append(1)
            entered.set()
            release.wait(timeout=2)
            return super().act(obs)

    with running_server(Slow) as (_, url):
        client = RemotePolicy(url)
        try:
            client.reset(instruction(), 0)
            client.timeout = 0.02
            with pytest.raises(RemoteTimeout) as caught:
                client.act(observation())
            assert caught.value.vif_status == "transport_timeout"
            assert entered.wait(timeout=1)
            assert calls == [1]
            assert client.policy_seconds > 0
        finally:
            release.set()
            client.timeout = 2
            client.close()


def test_request_order_duplicate_session_and_session_isolation():
    policies = []

    class Counter(HoldPolicy):
        def reset(self, instruction, seed):
            self.count, self.closed = 0, 0

        def act(self, obs):
            self.count += 1
            return ActionChunk(np.full((1, 7), self.count / 10, np.float32), 1)

        def close(self):
            self.closed += 1

    def factory():
        policy = Counter()
        policies.append(policy)
        return policy

    with running_server(factory) as (_, url):
        first, second = RemotePolicy(url), RemotePolicy(url)
        recorded = record(first)
        try:
            first.reset(instruction(), 0)
            second.reset(instruction(), 0)
            reset, = recorded.bodies("/reset")
            assert request(url, "/reset", reset)[0] == 400
            first_chunk = first.act(observation())
            act, = recorded.bodies("/act")
            for request_id in [1, 0, -1, 3]:
                assert request(url, "/act", {**act, "request_id": request_id})[0] == 409
            second_chunk = second.act(observation())
            np.testing.assert_array_equal(first_chunk.actions, second_chunk.actions)
            first_chunk = first.act(observation(index=1))
            second_chunk = second.act(observation(index=1))
            np.testing.assert_array_equal(first_chunk.actions, np.full((1, 7), 0.2, np.float32))
            np.testing.assert_array_equal(first_chunk.actions, second_chunk.actions)
            assert len(policies) == 2
            session = first.session
            first.close()
            first.close()
            assert request(url, "/close", {"session": session}) == (200, {"ok": True})
            assert policies[0].closed == 1
        finally:
            first.close()
            second.close()


@pytest.mark.parametrize("body,error", [
    (b"not JSON", RemoteError),
    (b"{}", PolicyOutputInvalid),
    (b'{"actions": [[0,0,0,0,0,0,0]], "execute": "1"}', PolicyOutputInvalid),
    (b'{"actions": "wrong", "execute": 1}', PolicyOutputInvalid),
    (b"[]", PolicyOutputInvalid),
])
def test_malformed_200_reply_failure_classification(body, error):
    def malformed_reply(base):
        class Handler(base):
            def do_POST(self):
                if self.path != "/act":
                    return super().do_POST()
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        return Handler

    with running_server(handler=malformed_reply) as (_, url):
        client = RemotePolicy(url)
        try:
            client.reset(instruction(), 0)
            with pytest.raises(error):
                client.act(observation())
        finally:
            client.close()


@pytest.mark.parametrize("failure,error,status", [
    (socket.timeout, RemoteTimeout, "transport_timeout"),
    (OSError, RemoteError, "transport_error"),
])
def test_error_response_body_failure_has_typed_transport_status(failure, error, status):
    class BrokenBody:
        def read(self, *args):
            raise failure("error response body failed")

        def close(self):
            pass

    class Opener:
        def open(self, req, **kwargs):
            raise urllib.error.HTTPError(req.full_url, 422, "invalid", {}, BrokenBody())

    client = RemotePolicy("http://127.0.0.1:1", health={
        "protocol": PROTOCOL, "capabilities": {"state_schema": STATE_SCHEMA},
    })
    client.session, client.opener = "a" * 32, Opener()
    with pytest.raises(error) as caught:
        client.act(observation())
    assert caught.value.vif_status == status


def test_redirect_is_transport_error_without_following():
    gets = []

    def redirect_act(base):
        class Handler(base):
            def do_GET(self):
                gets.append(self.path)
                super().do_GET()

            def do_POST(self):
                if self.path != "/act":
                    return super().do_POST()
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(302)
                self.send_header("Location", "/health")
                self.send_header("Content-Length", "0")
                self.end_headers()
        return Handler

    with running_server(handler=redirect_act) as (_, url):
        client = RemotePolicy(url)
        try:
            client.reset(instruction(), 0)
            with pytest.raises(RemoteError) as caught:
                client.act(observation())
            assert caught.value.vif_status == "transport_error"
            assert gets == ["/health"]
        finally:
            client.close()


def test_load_factory_binds_json_values_and_plain_strings():
    factory = load_factory("builtins:dict", ["count=4", "flag=true", "values=[1,2]",
                                            "name=word", "nothing=null", "quoted=\"text\""])
    assert factory() == {"count": 4, "flag": True, "values": [1, 2], "name": "word",
                         "nothing": None, "quoted": "text"}


def test_uniform_sampler_includes_both_end_frames():
    expected = np.rint(np.linspace(0, 231, 16)).astype(int)
    actual = uniform_indices(232, 16)
    np.testing.assert_array_equal(actual, expected)
    assert actual[0] == 0 and actual[-1] == 231


def test_health_keeps_the_whole_policy_identity():
    model = {"name": "x", "checkpoint_sha256": "a" * 64, "step": 12, "server_batch_size": 1, "weights_sha256": "b" * 64}
    with running_server(model=model) as (_, url):
        assert RemotePolicy(url).identity["model"] == model
