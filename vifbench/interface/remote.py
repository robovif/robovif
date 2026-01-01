"""The simulator-free HTTP transport for vif-policy/1."""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
import functools
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import io
import json
import math
import re
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from .contracts import (IMAGE_SHAPE, STATE_DIM, STATE_SCHEMA, ActionChunk, Instruction,
                        Observation, PolicyOutputInvalid, validate_chunk)

PROTOCOL = "vif-policy/1"
_JSON_LIMIT = 16 * 1024**2
_SHA = re.compile(r"[0-9a-f]{64}")
_SESSION = re.compile(r"[0-9a-f]{32}")
_VOLATILE_HEALTH = {"uptime", "uptime_s", "uptime_seconds", "timestamp", "timestamp_s",
                    "started_at", "timing_s", "policy_seconds", "inference_seconds",
                    "batch_calls", "request_rows", "active_sessions", "cached_clips"}


class RemoteError(RuntimeError):
    vif_status = "transport_error"


class RemoteTimeout(RemoteError):
    vif_status = "transport_timeout"


class ContractMismatch(RemoteError):
    vif_status = "server_contract_error"


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _json_bytes(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _invalid_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def _loads(body):
    return json.loads(body, parse_constant=_invalid_constant)


def _is_timeout(exc):
    return isinstance(exc, (TimeoutError, socket.timeout)) or (
        isinstance(exc, urllib.error.URLError) and _is_timeout(exc.reason))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


class RemotePolicy:
    def __init__(self, url, *, timeout=180.0, health=None):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self.session = None
        self.request_id = 0
        self.policy_seconds = 0.0
        health = self._request("GET", "/health") if health is None else health
        if (not isinstance(health, dict) or health.get("protocol") != PROTOCOL
                or not isinstance(health.get("capabilities"), dict)
                or health["capabilities"].get("state_schema") != STATE_SCHEMA):
            raise ContractMismatch("server protocol or state schema does not match vif-policy/1")
        self.identity = {key: value for key, value in health.items() if key not in _VOLATILE_HEALTH}
        self.max_chunk = health["capabilities"].get("max_chunk", 4096)
        if type(self.max_chunk) is not int or self.max_chunk < 1:
            raise ContractMismatch("server max_chunk must be a positive integer")

    def _request(self, method, path, value=None, *, data=None, headers=None):
        headers = dict(headers or {})
        if value is not None:
            data = _json_bytes(value)
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.url + path, data=data, headers=headers, method=method)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise RemoteError(f"{method} {path}: HTTP {response.status}")
                if method == "HEAD":
                    return True
                body = response.read()
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read() if path == "/act" and exc.code == 422 else b""
            except Exception as read_error:
                error = RemoteTimeout if _is_timeout(read_error) else RemoteError
                raise error(f"{method} {path}: {read_error}") from read_error
            finally:
                exc.close()
            if method == "HEAD" and exc.code == 404:
                return False
            if path == "/act" and exc.code == 422:
                raise PolicyOutputInvalid(body.decode("utf-8", errors="replace")) from exc
            raise RemoteError(f"{method} {path}: HTTP {exc.code}") from exc
        except (OSError, urllib.error.URLError) as exc:
            error = RemoteTimeout if _is_timeout(exc) else RemoteError
            raise error(f"{method} {path}: {exc}") from exc
        except Exception as exc:
            if isinstance(exc, RemoteError):
                raise
            raise RemoteError(f"{method} {path}: {exc}") from exc
        try:
            return _loads(body)
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise RemoteError(f"{method} {path}: invalid JSON reply") from exc

    def reset(self, instruction, seed):
        self.close()
        self.session, self.request_id = secrets.token_hex(16), 0
        self.policy_seconds = 0.0
        value = {"session": self.session, "step_budget": instruction.step_budget,
                 "control_dt": instruction.control_dt, "action_contract": _plain(instruction.action_contract),
                 "state_schema": instruction.state_schema, "seed": _plain(seed)}
        if instruction.frames is None:
            value["text"] = instruction.text
        else:
            data = instruction.frames.tobytes()
            sha = hashlib.sha256(data).hexdigest()
            shape = list(instruction.frames.shape)
            if not self._request("HEAD", f"/clips/{sha}"):
                self._request("PUT", f"/clips/{sha}", data=data,
                              headers={"X-VIF-Shape": ",".join(map(str, shape))})
            value.update(clip_sha256=sha, shape=shape, fps=instruction.fps)
        self._request("POST", "/reset", value)

    def act(self, obs):
        started = time.perf_counter()
        try:
            if self.session is None:
                raise RemoteError("reset must precede act")
            buffer = io.BytesIO()
            Image.fromarray(obs.image).save(buffer, format="PNG")
            self.request_id += 1
            reply = self._request("POST", "/act", {
                "session": self.session, "request_id": self.request_id,
                "control_index": obs.control_index, "remaining": obs.remaining,
                "front_png": base64.b64encode(buffer.getvalue()).decode("ascii"),
                "state": obs.state.tolist(),
            })
            try:
                if not isinstance(reply, dict):
                    raise ValueError("reply must be an object")
                actions, execute, stop_at = reply["actions"], reply["execute"], reply.get("stop_at")
                if (not isinstance(actions, list)
                        or any(not isinstance(row, list)
                               or any(type(item) not in (int, float) for item in row) for row in actions)
                        or type(execute) is not int
                        or (stop_at is not None and type(stop_at) is not int)):
                    raise ValueError("invalid actions, execute or stop_at types")
                chunk = ActionChunk(np.asarray(actions, np.float32), execute, stop_at)
                validate_chunk(chunk, self.max_chunk)
                return chunk
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise PolicyOutputInvalid(f"invalid action reply: {exc}") from exc
        finally:
            self.policy_seconds += time.perf_counter() - started

    def close(self):
        session, self.session = self.session, None
        if session is not None:
            try:
                self._request("POST", "/close", {"session": session})
            except RemoteError:
                pass


def _decode_png_image(value):
    if not isinstance(value, str) or not value:
        raise ValueError("front_png must be a non-empty base64 string")
    try:
        data = base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("front_png is not valid base64") from exc
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != IMAGE_SHAPE[:2]:
                raise ValueError("expected a 224x224 PNG")
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise ValueError("front_png must decode to a 224x224 PNG image") from exc
    if rgb.shape != IMAGE_SHAPE:
        raise ValueError(f"decoded image has invalid shape {rgb.shape}")
    return np.ascontiguousarray(rgb)


class _BadRequest(ValueError):
    pass


class _Conflict(_BadRequest):
    pass


def _integer(value, name, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise _BadRequest(f"invalid {name}")
    return value


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise _BadRequest(f"invalid {name}")
    return value


def _session_id(value):
    if not isinstance(value, str) or _SESSION.fullmatch(value) is None:
        raise _BadRequest("session must be 32 lowercase hex characters")
    return value


def _shape(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(item) is not int for item in value)
            or value[0] < 1 or tuple(value[1:]) != IMAGE_SHAPE):
        raise _BadRequest("clip shape must be T,224,224,3 with T >= 1")
    return tuple(value)


@dataclass
class _Clip:
    data: bytes
    shape: tuple
    users: int = 0


@dataclass
class _SessionState:
    policy: object
    clip_sha: str | None
    request_id: int = 0
    closed: bool = False
    lock: object = field(default_factory=threading.Lock)


class _Runtime:
    def __init__(self, factory, model, deterministic, max_chunk, max_sessions, clip_cache_bytes):
        for name, value in (("max_chunk", max_chunk), ("max_sessions", max_sessions),
                            ("clip_cache_bytes", clip_cache_bytes)):
            _integer(value, name, 1)
        self.factory = factory
        self.max_chunk, self.max_sessions, self.clip_cache_bytes = max_chunk, max_sessions, clip_cache_bytes
        self.health = {"protocol": PROTOCOL,
                       "model": {"name": None, "checkpoint_sha256": None, "step": None, **(model or {})},
                       "capabilities": {"state_schema": STATE_SCHEMA, "max_chunk": max_chunk,
                                        "max_sessions": max_sessions, "deterministic": bool(deterministic)}}
        _json_bytes(self.health)
        self.clips = OrderedDict()
        self.cache_size = 0
        self.sessions, self.opening = {}, set()
        self.lock = threading.Lock()

    def has_clip(self, sha):
        with self.lock:
            if sha not in self.clips:
                return False
            self.clips.move_to_end(sha)
            return True

    def put_clip(self, sha, shape, data):
        if len(data) != math.prod(shape) or hashlib.sha256(data).hexdigest() != sha:
            raise _BadRequest("clip length or sha256 does not match")
        with self.lock:
            if sha in self.clips:
                self.clips.move_to_end(sha)
                return
            needed = self.cache_size + len(data) - self.clip_cache_bytes
            candidates, reclaimed = [], 0
            for key, clip in self.clips.items():
                if reclaimed >= needed:
                    break
                if clip.users == 0:
                    candidates.append(key)
                    reclaimed += len(clip.data)
            if reclaimed < needed:
                raise _BadRequest("clip cache is full with live sessions")
            for key in candidates:
                self.cache_size -= len(self.clips.pop(key).data)
            self.clips[sha] = _Clip(data, shape)
            self.cache_size += len(data)

    def reset(self, value):
        base = {"session", "step_budget", "control_dt", "action_contract", "state_schema", "seed"}
        video = "clip_sha256" in value
        if set(value) != base | ({"clip_sha256", "shape", "fps"} if video else {"text"}):
            raise _BadRequest("invalid reset fields")
        sid = _session_id(value["session"])
        _integer(value["seed"], "seed")
        _integer(value["step_budget"], "step_budget", 1)
        _positive(value["control_dt"], "control_dt")
        if value["state_schema"] != STATE_SCHEMA:
            raise _BadRequest("unsupported state schema")
        if value["action_contract"] is not None and not isinstance(value["action_contract"], dict):
            raise _BadRequest("action_contract must be an object or null")
        sha, frames, shape = None, None, None
        if video:
            sha = value["clip_sha256"]
            if not isinstance(sha, str) or _SHA.fullmatch(sha) is None:
                raise _BadRequest("invalid clip sha256")
            shape = _shape(value["shape"])
            _positive(value["fps"], "fps")
        elif not isinstance(value["text"], str):
            raise _BadRequest("text must be a string")
        with self.lock:
            if sid in self.sessions or sid in self.opening:
                raise _BadRequest("duplicate session")
            if len(self.sessions) + len(self.opening) >= self.max_sessions:
                raise _BadRequest("too many live sessions")
            if video:
                clip = self.clips.get(sha)
                if clip is None or clip.shape != shape:
                    raise _BadRequest("unknown clip or mismatched shape")
                frames = np.frombuffer(clip.data, np.uint8).reshape(shape)
                clip.users += 1
                self.clips.move_to_end(sha)
            self.opening.add(sid)
        policy = None
        try:
            instruction = Instruction(frames, value["step_budget"], value["action_contract"],
                                      fps=value.get("fps", 20.0), control_dt=value["control_dt"],
                                      state_schema=value["state_schema"], text=value.get("text"))
            policy = self.factory()
            policy.reset(instruction, value["seed"])
        except Exception:
            with self.lock:
                self.opening.remove(sid)
                if sha is not None:
                    self.clips[sha].users -= 1
            if policy is not None:
                try:
                    close = getattr(policy, "close", None)
                    if close is not None:
                        close()
                except Exception:
                    pass
            raise
        with self.lock:
            self.opening.remove(sid)
            self.sessions[sid] = _SessionState(policy, sha)
        return {"ok": True}

    def act(self, value):
        if set(value) != {"session", "request_id", "control_index", "remaining", "front_png", "state"}:
            raise _BadRequest("invalid act fields")
        sid = _session_id(value["session"])
        _integer(value["request_id"], "request_id")
        _integer(value["control_index"], "control_index", 0)
        _integer(value["remaining"], "remaining", 0)
        with self.lock:
            session = self.sessions.get(sid)
        if session is None:
            raise _BadRequest("unknown session")
        with session.lock:
            if session.closed:
                raise _BadRequest("closed session")
            if value["request_id"] != session.request_id + 1:
                raise _Conflict("request_id must be exactly previous + 1")
            state = value["state"]
            if (not isinstance(state, list) or len(state) != STATE_DIM
                    or any(type(item) not in (int, float) or not math.isfinite(item) for item in state)):
                raise _BadRequest(f"state must contain {STATE_DIM} finite numbers")
            try:
                obs = Observation(_decode_png_image(value["front_png"]), state,
                                  value["control_index"], value["remaining"])
            except (ValueError, TypeError, OverflowError) as exc:
                raise _BadRequest(str(exc)) from exc
            session.request_id = value["request_id"]
            started = time.perf_counter()
            chunk = session.policy.act(obs)
            try:
                validate_chunk(chunk, self.max_chunk)
                actions = np.asarray(chunk.actions, np.float32).tolist()
            except (TypeError, ValueError, OverflowError) as exc:
                raise PolicyOutputInvalid(str(exc)) from exc
            return {"actions": actions, "execute": chunk.execute,
                    "stop_at": chunk.stop_at, "timing_s": time.perf_counter() - started}

    def close(self, value):
        if set(value) != {"session"}:
            raise _BadRequest("invalid close fields")
        sid = _session_id(value["session"])
        with self.lock:
            session = self.sessions.get(sid)
        if session is not None:
            with session.lock:
                if not session.closed:
                    session.closed = True
                    with self.lock:
                        self.sessions.pop(sid)
                        if session.clip_sha is not None:
                            self.clips[session.clip_sha].users -= 1
                    close = getattr(session.policy, "close", None)
                    if close is not None:
                        close()
        return {"ok": True}


class _PolicyServer(ThreadingHTTPServer):
    daemon_threads = True


def make_server(factory, *, host="127.0.0.1", port=8710, model=None, deterministic=False,
                max_chunk=4096, max_sessions=64, clip_cache_bytes=4 * 1024**3, ready=None):
    """Bind a server. ready may be a callback receiving the server, or a threading.Event."""
    runtime = _Runtime(factory, model, deterministic, max_chunk, max_sessions, clip_cache_bytes)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, status, value):
            body = _json_bytes(value)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

        def body(self, limit):
            if self.headers.get("Transfer-Encoding") is not None:
                raise _BadRequest("Transfer-Encoding is not supported")
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError as exc:
                raise _BadRequest("Content-Length is required") from exc
            if not 0 < size <= limit:
                raise _BadRequest("invalid request body size")
            data = self.rfile.read(size)
            if len(data) != size:
                raise _BadRequest("incomplete request body")
            return data

        def clip_sha(self):
            sha = self.path.removeprefix("/clips/")
            if not self.path.startswith("/clips/") or _SHA.fullmatch(sha) is None:
                raise _BadRequest("invalid clip path")
            return sha

        def handle_request(self):
            try:
                if self.command == "GET" and self.path == "/health":
                    self.reply(200, runtime.health)
                elif self.command == "HEAD":
                    found = runtime.has_clip(self.clip_sha())
                    self.reply(200 if found else 404, {"ok": found})
                elif self.command == "PUT":
                    sha = self.clip_sha()
                    try:
                        shape = _shape([int(item) for item in self.headers.get("X-VIF-Shape", "").split(",")])
                    except ValueError as exc:
                        raise _BadRequest("invalid X-VIF-Shape") from exc
                    if math.prod(shape) > runtime.clip_cache_bytes:
                        raise _BadRequest("clip exceeds cache capacity")
                    runtime.put_clip(sha, shape, self.body(runtime.clip_cache_bytes))
                    self.reply(200, {"ok": True})
                elif self.command == "POST" and self.path in ("/reset", "/act", "/close"):
                    try:
                        value = _loads(self.body(_JSON_LIMIT))
                    except (ValueError, UnicodeError, RecursionError) as exc:
                        raise _BadRequest(f"invalid JSON body: {exc}") from exc
                    if not isinstance(value, dict):
                        raise _BadRequest("JSON body must be an object")
                    self.reply(200, getattr(runtime, self.path[1:])(value))
                else:
                    self.close_connection = True
                    self.reply(404, {"error": "unknown route"})
            except _BadRequest as exc:
                self.close_connection = True
                self.reply(409 if isinstance(exc, _Conflict) else 400, {"error": str(exc)})
            except PolicyOutputInvalid as exc:
                self.reply(422, {"error": "policy_output_invalid", "message": str(exc)})
            except Exception as exc:
                self.close_connection = True
                self.reply(500, {"error": f"{type(exc).__name__}: {exc}"})

        do_GET = do_HEAD = do_PUT = do_POST = handle_request

        def log_message(self, *args):
            pass

    server = _PolicyServer((host, port), Handler)
    server.runtime = runtime
    if ready is not None:
        try:
            ready(server) if callable(ready) else ready.set()
        except Exception:
            server.server_close()
            raise
    return server


def serve_policy(factory, *, host="127.0.0.1", port=8710, model=None, deterministic=False,
                 max_chunk=4096, max_sessions=64, clip_cache_bytes=4 * 1024**3, ready=None):
    server = make_server(factory, host=host, port=port, model=model, deterministic=deterministic,
                         max_chunk=max_chunk, max_sessions=max_sessions,
                         clip_cache_bytes=clip_cache_bytes, ready=ready)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def load_factory(spec, args):
    """Resolve module:factory and bind JSON-or-string k=v policy arguments."""
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("policy must be specified as pkg.module:factory")
    factory = importlib.import_module(module)
    for part in name.split("."):
        factory = getattr(factory, part)
    if not callable(factory):
        raise ValueError("policy factory must be callable")
    if isinstance(args, Mapping):
        kwargs = dict(args)
    else:
        kwargs = {}
        for argument in args or ():
            key, separator, value = argument.partition("=")
            if not separator or not key:
                raise ValueError("policy arguments must be k=v")
            try:
                kwargs[key] = _loads(value)
            except ValueError:
                kwargs[key] = value
    return functools.partial(factory, **kwargs)


def policy_identity(factory):
    """What a policy says it is (checkpoint hashes and so on), for /health and run.json. Optional."""
    policy = factory()
    try:
        return _plain(getattr(policy, "identity", None))
    finally:
        close = getattr(policy, "close", None)
        if close is not None:
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-arg", action="append", nargs="+", default=[])
    parser.add_argument("--port", type=int, default=8710)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    factory = load_factory(args.policy, [item for group in args.policy_arg for item in group])
    serve_policy(factory, host=args.host, port=args.port, model=policy_identity(factory), deterministic=args.deterministic,
                 ready=lambda server: print(_json_bytes(server.runtime.health).decode("utf-8"), flush=True))


if __name__ == "__main__":
    main()
