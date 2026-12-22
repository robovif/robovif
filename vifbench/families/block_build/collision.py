"""Exact upstream box-face distance fix, confined to construction models.

MuJoCo 3.3.2 halves face penetration when computing its contact midpoint. The
vendored collider restores the full distance, as upstream 3.4.0 does. A native
dispatcher forwards every unregistered model to the original engine function.
No geometry, contact material, collision margin or evaluation bound is changed.
The small C library builds once per source/engine identity in the user cache.
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import threading

_LOCK = threading.RLock()
_LIBRARY = None
_BINDING = None
_LIBRARY_PATH = None
NATIVE = Path(__file__).with_name("native_box")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {str(path.relative_to(NATIVE)): sha(path) for path in sorted(NATIVE.rglob("*"))
            if path.is_file()}


def _ensure():
    global _LIBRARY, _BINDING, _LIBRARY_PATH
    import mujoco
    with _LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        if mujoco.__version__ != "3.3.2":
            raise RuntimeError("The scoped construction collider requires pinned MuJoCo 3.3.2")
        package = Path(mujoco.__file__).resolve().parent
        engine = package / "libmujoco.so.3.3.2"
        include = package / "include"
        build_env = dict(PATH="/usr/bin:/bin", LC_ALL="C", LANG="C", SOURCE_DATE_EPOCH="0")
        compiler = shutil.which("gcc", path=build_env["PATH"])
        if compiler is None:
            raise RuntimeError("GCC with C11 support is required for the construction box-distance fix")
        compiler = str(Path(compiler).resolve())
        compiler_version = subprocess.check_output([compiler, "--version"], text=True, env=build_env)
        toolchain = {}
        for tool in ("cc1", "collect2", "as", "ld"):
            selected = subprocess.check_output([compiler, "-print-prog-name=" + tool], text=True, env=build_env).strip()
            selected = Path(shutil.which(selected, path=build_env["PATH"]) or selected).resolve()
            toolchain[tool] = dict(path=str(selected), sha256=sha(selected))
        link_libraries = {}
        for name in ("libm.so.6", "libc.so.6", "liblto_plugin.so"):
            selected = subprocess.check_output([compiler, "-print-file-name=" + name], text=True, env=build_env).strip()
            path = Path(selected).resolve()
            if not path.is_file():
                raise RuntimeError("Missing construction linker input: " + name)
            link_libraries[name] = dict(path=str(path), sha256=sha(path))
        headers = {str(path.relative_to(include)): sha(path)
                   for path in sorted(include.rglob("*.h"))}
        names = ("mjc_BoxBox", "mjc_SphereBox", "mjc_CapsuleBox", "mjraw_SphereBox", "mjraw_CapsuleBox")
        common = [compiler, "-std=c11", "-O3", "-fPIC", "-I" + str(include), "-I" + str(NATIVE),
                  *("-D" + name + "=vif_" + name for name in names),
                  "-ffile-prefix-map=" + str(NATIVE) + "=vifbench/block_build/native_box"]
        dependencies, dependency_paths, preprocess_commands = {}, {}, []
        for source in (NATIVE / "engine/engine_collision_box.c", NATIVE / "dispatcher.c"):
            command = [*common, "-M", "-MT", "deps", str(source)]
            preprocess_commands.append(command)
            output = subprocess.check_output(command, text=True, env=build_env)
            tokens = shlex.split(output.replace("\\\n", " "))
            if not tokens or tokens[0] != "deps:":
                raise RuntimeError("Cannot authenticate construction compiler dependencies")
            for name in tokens[1:]:
                path = Path(name.replace("$$", "$")).resolve()
                if path.is_relative_to(NATIVE.resolve()):
                    key = "native_box/" + str(path.relative_to(NATIVE.resolve()))
                elif path.is_relative_to(include):
                    key = "mujoco/include/" + str(path.relative_to(include))
                else:
                    key = str(path)
                dependencies[key], dependency_paths[key] = sha(path), str(path)
        identity = dict(schema="block_build.scoped_box_collider.v1", native_source_sha256=sources(),
                        provider_sha256=sha(Path(__file__)),
                        engine_sha256=sha(engine), headers_sha256=headers,
                        engine_path=str(engine), link_directory=str(package),
                        compiler=dict(path=compiler, version=compiler_version, sha256=sha(Path(compiler)),
                                      toolchain=toolchain),
                        compile_dependencies_sha256=dependencies, build_environment=build_env,
                        link_libraries=link_libraries,
                        flags=["-std=c11", "-O3", "-fPIC", "-shared", "-nostdlib", "-nostartfiles", "-Wl,-z,defs", "-Wl,-Bsymbolic",
                               "-ffile-prefix-map=<native_source>=vifbench/block_build/native_box"])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "vifbench/box_collider" / key
        cache.mkdir(parents=True, exist_ok=True)
        library_path, receipt_path = cache / "collider.so", cache / "BUILD.json"
        with (cache / "BUILD.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (library_path.is_file() and receipt_path.is_file()):
                temporary = cache / f"collider.{os.getpid()}.so"
                command = [*common, "-shared", "-nostdlib", "-nostartfiles", "-Wl,-z,defs", "-Wl,-Bsymbolic",
                           str(NATIVE / "engine/engine_collision_box.c"), str(NATIVE / "dispatcher.c"),
                           str(engine), link_libraries["libm.so.6"]["path"], link_libraries["libc.so.6"]["path"],
                           "-Wl,-rpath," + str(package), "-o", str(temporary)]
                try:
                    try:
                        result = subprocess.run(command, capture_output=True, text=True, check=True, env=build_env)
                    except subprocess.CalledProcessError as error:
                        raise RuntimeError("Construction collider compilation failed:\n" + error.stderr) from error
                    receipt = dict(identity=identity, command=command, compiler_version=compiler_version,
                                   compiler_sha256=sha(Path(compiler).resolve()),
                                   preprocess_commands=preprocess_commands, dependency_paths=dependency_paths,
                                   library_sha256=sha(temporary), stdout=result.stdout, stderr=result.stderr)
                    temporary.replace(library_path)
                    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
                finally:
                    temporary.unlink(missing_ok=True)
            receipt = json.loads(receipt_path.read_text())
            if receipt["identity"] != identity or receipt["library_sha256"] != sha(library_path):
                raise RuntimeError("Construction collider cache does not match its source/engine receipt")
        library = ctypes.CDLL(str(library_path), mode=ctypes.RTLD_LOCAL)
        for name in ("vif_box_register", "vif_box_unregister", "vif_box_registered"):
            function = getattr(library, name)
            function.argtypes, function.restype = [ctypes.c_void_p], ctypes.c_int
        library.vif_box_install.argtypes, library.vif_box_install.restype = [ctypes.c_void_p], ctypes.c_int
        library.vif_box_installed.argtypes, library.vif_box_installed.restype = [], ctypes.c_int
        library.vif_box_table_address.argtypes, library.vif_box_table_address.restype = [], ctypes.c_void_p
        native = ctypes.CDLL(str(engine), mode=ctypes.RTLD_LOCAL)
        functions = ctypes.CDLL(mujoco._functions.__file__, mode=ctypes.RTLD_LOCAL)
        table_type = ctypes.c_void_p * (int(mujoco.mjtGeom.mjNGEOMTYPES)**2)
        table_address = ctypes.addressof(table_type.in_dll(native, "mjCOLLISIONFUNC"))
        if (table_address != ctypes.addressof(table_type.in_dll(functions, "mjCOLLISIONFUNC"))
                or table_address != library.vif_box_table_address()):
            raise RuntimeError("Construction collider and Python use different native engines")
        original = ctypes.cast(native.mjc_BoxBox, ctypes.c_void_p)
        if library.vif_box_install(original) != 0:
            raise RuntimeError("Another custom box collider conflicts with the construction correction")
        _LIBRARY, _LIBRARY_PATH = library, library_path
        _BINDING = dict(identity=identity, library_sha256=receipt["library_sha256"])
        return library


def binding():
    _ensure()
    import mujoco
    engine = Path(mujoco.__file__).resolve().parent / "libmujoco.so.3.3.2"
    include = engine.parent / "include"
    headers = {str(path.relative_to(include)): sha(path)
               for path in sorted(include.rglob("*.h"))}
    dependencies = {}
    for name in _BINDING["identity"]["compile_dependencies_sha256"]:
        if name.startswith("native_box/"):
            path = NATIVE / name.removeprefix("native_box/")
        elif name.startswith("mujoco/include/"):
            path = include / name.removeprefix("mujoco/include/")
        else:
            path = Path(name)
        dependencies[name] = sha(path)
    if (sha(_LIBRARY_PATH) != _BINDING["library_sha256"]
            or sha(Path(__file__)) != _BINDING["identity"]["provider_sha256"]
            or sources() != _BINDING["identity"]["native_source_sha256"]
            or sha(engine) != _BINDING["identity"]["engine_sha256"]
            or headers != _BINDING["identity"]["headers_sha256"]
            or dependencies != _BINDING["identity"]["compile_dependencies_sha256"]
            or any(sha(Path(value["path"])) != value["sha256"]
                   for value in _BINDING["identity"]["link_libraries"].values())
            or not _LIBRARY.vif_box_installed()):
        raise RuntimeError("Loaded construction collider source or binary changed")
    return json.loads(json.dumps(_BINDING))


def artifact_hashes():
    current = binding()
    import mujoco
    engine = Path(mujoco.__file__).resolve().parent / "libmujoco.so.3.3.2"
    return {str(_LIBRARY_PATH): current["library_sha256"],
            str(engine): current["identity"]["engine_sha256"]}


class ModelLease:
    def __init__(self, model):
        self._closed = True
        import mujoco
        if not isinstance(model, mujoco.MjModel):
            raise TypeError("Construction collider lease requires a native MuJoCo model")
        self._model = model
        self._library = _ensure()
        self._address = int(model._address)
        with _LOCK:
            if self._library.vif_box_register(self._address) != 0:
                raise RuntimeError("Construction collider model registration failed")
            self._closed = False

    def check(self):
        if self._closed or not self._library.vif_box_registered(self._address):
            raise RuntimeError("Construction collider model registration changed")

    def close(self):
        with _LOCK:
            if not self._closed:
                status = self._library.vif_box_unregister(self._address)
                self._closed = True
                self._model = None
                if status != 0:
                    raise RuntimeError("Construction collider model unregistration failed")

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass  # Explicit close/check reports errors; destructors cannot raise.


def register_model(model):
    return ModelLease(model)
