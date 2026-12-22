"""Native distance correction applies only to leased construction models."""
from concurrent.futures import ThreadPoolExecutor
import threading
import json
import os
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np

from vifbench.families.block_build import collision


def pair(gap=-.00005, yaw=0.):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <geom type="box" size=".02 .02 .02" margin=".0001"/>
        <body pos="0 0 {0.04+gap}" euler="0 0 {yaw}"><freejoint/>
          <geom type="box" size=".02 .02 .02" margin=".0001"/>
        </body>
      </worldbody></mujoco>''')
    return model, mujoco.MjData(model)


def distances(model, data):
    mujoco.mj_forward(model, data)
    assert data.ncon
    return np.asarray([contact.dist for contact in data.contact[:data.ncon]])


def test_scoped_box_distance_fix_preserves_other_models_and_releases_lease():
    model, data = pair()
    other, other_data = pair()
    np.testing.assert_allclose(distances(model, data), -.000025, atol=1e-12, rtol=0)
    before = {name: getattr(model, name).copy() for name in
              ("geom_type", "geom_size", "geom_friction", "geom_solref", "geom_solimp", "body_mass", "body_inertia")}
    qpos = data.qpos.copy()
    lease = collision.register_model(model)
    try:
        lease.check()
        np.testing.assert_allclose(distances(model, data), -.00005, atol=1e-12, rtol=0)
        np.testing.assert_allclose(distances(other, other_data), -.000025, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(data.qpos, qpos)
        for name, values in before.items():
            np.testing.assert_array_equal(getattr(model, name), values)
    finally:
        lease.close()
    np.testing.assert_allclose(distances(model, data), -.000025, atol=1e-12, rtol=0)


def test_scoped_box_collider_keeps_positive_gaps_and_handles_yawed_faces():
    for gap in (.00005, -.00005):
        model, data = pair(gap, 10.)
        lease = collision.register_model(model)
        try:
            np.testing.assert_allclose(distances(model, data), gap, atol=1e-12, rtol=0)
        finally:
            lease.close()


def test_scoped_and_original_models_can_forward_on_separate_threads():
    model, data = pair()
    other, other_data = pair()
    lease = collision.register_model(model)  # Install before starting native threads.
    try:
        def repeat(model, data, expected):
            for _ in range(100):
                np.testing.assert_allclose(distances(model, data), expected, atol=1e-12, rtol=0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(repeat, model, data, -.00005),
                       pool.submit(repeat, other, other_data, -.000025)]
            for future in futures:
                future.result()
    finally:
        lease.close()


def test_concurrent_registration_has_one_owner_and_close_is_idempotent():
    model, data = pair()
    collision.binding()  # Startup installation precedes the worker threads.
    barrier = threading.Barrier(8)
    def register():
        barrier.wait()
        try:
            return collision.register_model(model)
        except RuntimeError:
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        leases = [lease for lease in pool.map(lambda _: register(), range(8)) if lease is not None]
    assert len(leases) == 1
    lease = leases[0]
    lease.check()
    np.testing.assert_allclose(distances(model, data), -.00005, atol=1e-12, rtol=0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: lease.close(), range(8)))
    replacement = collision.register_model(model)
    try:
        lease.close()
        replacement.check()
        np.testing.assert_allclose(distances(model, data), -.00005, atol=1e-12, rtol=0)
    finally:
        replacement.close()


def test_compiler_environment_cannot_override_bound_headers(tmp_path):
    before = collision.binding()
    (tmp_path / "math.h").write_text("#error unexpected external include path\n")
    (tmp_path / "stdatomic.h").write_text("#error unexpected external include path\n")
    env = dict(os.environ, CPATH=str(tmp_path), C_INCLUDE_PATH=str(tmp_path))
    result = subprocess.run([sys.executable, "-c",
        "import json; from vifbench.families.block_build.collision import binding; print(json.dumps(binding()))"],
        cwd=Path(__file__).resolve().parents[1], env=env, check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == before
