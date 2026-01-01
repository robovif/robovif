"""Bit-exact parity unit tests for Tier A3 500 Hz contact/penetration optimizations."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

import vifbench.motion.contact_depth as cd
import vifbench.motion.contact_observer as co
from vifbench.eval import runner
from vifbench.eval.splits import generate_test_case
from vifbench.families.block_build.depth_observer import ConstructionDepthObserver
from vifbench.motion.contact_depth import (
    GeometryMemo,
    box_gap_lower_bound,
    box_gap_lower_bounds,
    contact_depth,
    contact_fields,
    prepare_contact_normal_bounds,
)
from vifbench.motion.contact_observer import ContactDepthObserver


def _mesh_and_box_model():
    xml = """<mujoco><asset>
      <mesh name="cube" vertex="-.05 -.05 -.05 .05 -.05 -.05 .05 .05 -.05 -.05 .05 -.05
                                -.05 -.05 .05 .05 -.05 .05 .05 .05 .05 -.05 .05 .05"/>
    </asset><worldbody>
      <geom name="floor" type="box" size="1 1 .05" pos="0 0 -.05"/>
      <body name="b1" pos="0 0 .0496"><freejoint/><geom name="m1" type="mesh" mesh="cube" mass="1"/></body>
      <body name="b2" pos=".3 0 .0496"><freejoint/><geom name="box1" type="box" size=".05 .05 .05" mass="1"/></body>
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_geometry_memo_fast_lookup_detects_all_mutations():
    model, data = _mesh_and_box_model()
    assert data.ncon > 0
    memo = GeometryMemo(model)
    fields = contact_fields(data)
    sentinel = {"depth": 1.0}
    assert memo.lookup(data, fields, b"k1") is None
    memo.store(data, fields, sentinel, b"k1")
    assert memo.lookup(data, fields, b"k1") is sentinel
    # Different extra key misses.
    assert memo.lookup(data, fields, b"k2") is None
    # Mutating geom_size misses immediately.
    saved_size = float(model.geom_size[2, 2])
    model.geom_size[2, 2] = saved_size + 1e-4
    assert memo.lookup(data, fields, b"k1") is None
    model.geom_size[2, 2] = saved_size
    assert memo.lookup(data, fields, b"k1") is sentinel
    # Mutating mesh vertices in place misses immediately and invalidates mesh vertex cache.
    saved_v = float(model.mesh_vert[0, 2])
    model.mesh_vert[0, 2] = saved_v - 0.002
    assert memo.lookup(data, fields, b"k1") is None
    # Contact depth observes the mutated mesh vertex rather than a stale cached array.
    mesh_contact = next(
        c for c in data.contact[: data.ncon]
        if int(model.geom_type[c.geom1]) == int(mujoco.mjtGeom.mjGEOM_MESH)
        or int(model.geom_type[c.geom2]) == int(mujoco.mjtGeom.mjGEOM_MESH)
    )
    mutated_depth = contact_depth(model, data, mesh_contact)
    model.mesh_vert[0, 2] = saved_v
    restored_depth = contact_depth(model, data, mesh_contact)
    assert mutated_depth.geometric_depth_m > restored_depth.geometric_depth_m + 0.0015


def test_box_gap_lower_bounds_matches_scalar_reference_bit_closely():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(12345)
    n = 64
    pa = rng.normal(size=(n, 3))
    pb = pa + rng.normal(scale=0.04, size=(n, 3))
    sa = rng.uniform(0.01, 0.15, size=(n, 3))
    sb = rng.uniform(0.01, 0.15, size=(n, 3))
    ra = Rotation.random(n, random_state=rng).as_matrix()
    rb = Rotation.random(n, random_state=rng).as_matrix()
    batched = box_gap_lower_bounds(pa, ra, sa, pb, rb, sb)
    scalar = np.array([box_gap_lower_bound(pa[i], ra[i], sa[i], pb[i], rb[i], sb[i]) for i in range(n)])
    np.testing.assert_allclose(batched, scalar, rtol=1e-13, atol=1e-13)


def test_scratch_kinematics_collision_bit_identical_to_mj_forward(monkeypatch):
    """Optimized fresh scratch path matches full mj_forward bit-for-bit on ContactDepthObserver & ConstructionDepthObserver."""
    model, data = _mesh_and_box_model()
    data.qpos[2] -= 0.0005  # Unforwarded integration state with new overlap.
    data.qpos[9] -= 0.0004

    for obs_cls, kwargs in (
        (ContactDepthObserver, {"certify_normals": False, "certify_boxes": False}),
        (ContactDepthObserver, {"certify_normals": True, "certify_boxes": True}),
        (ConstructionDepthObserver, {}),
    ):
        fast_obs = obs_cls(model, **kwargs)
        fast_res = fast_obs.observe_pair(data)
        # Repeat call hits the fresh-state cache and must return bit-identical values.
        fast_res2 = fast_obs.observe_pair(data)
        assert fast_res == fast_res2

        # Force legacy mj_forward path via a thin wrapper around the real mj_forward.
        real_fwd = mujoco.mj_forward
        monkeypatch.setattr(mujoco, "mj_forward", lambda m, d: real_fwd(m, d))
        ref_obs = obs_cls(model, **kwargs)
        ref_res = ref_obs.observe_pair(data)
        monkeypatch.undo()

        assert fast_res == ref_res


@pytest.mark.parametrize(
    "family,seed,cell,split,env_kwargs,opts",
    [
        ("touch_in_order", 10000, "a1.b1.c2.d2", "train", {}, {}),
        ("organize", 20000, "a1.b1.c2.d7", "heldout_scene", {}, {"mission_type": "copy_placement"}),
        ("block_build", 20000, "a1.b1.c2.d7", "heldout_scene", {"enforce_budget": False}, {"mission_type": "castle"}),
        ("wandwork", 20000, "a1.b1.c2.d5", "heldout_scene", {}, {"mission_type": "route"}),
    ],
)
def test_deterministic_rollout_bit_exact_optimized_vs_unmemoized_mj_forward(
    family, seed, cell, split, env_kwargs, opts, monkeypatch
):
    """Optimized 500 Hz path matches unmemoized full mj_forward path bit-for-bit across all 4 Tabletop families."""
    actions = [
        [0.008, 0.004, -0.010, 0.01, -0.01, 0.0, -1.0],
        [-0.006, 0.005, -0.008, -0.01, 0.01, 0.0, 1.0],
        [0.005, -0.004, 0.006, 0.0, 0.0, -0.01, -1.0],
    ]
    case = generate_test_case(family, seed, cell, split=split, **opts)
    cls = runner.robot_env_class_for_family(family)

    def run_once(disable_fast_paths: bool):
        if disable_fast_paths:
            real_fwd = mujoco.mj_forward
            real_force = mujoco.mj_contactForce
            monkeypatch.setattr(mujoco, "mj_forward", lambda m, d: real_fwd(m, d))
            monkeypatch.setattr(mujoco, "mj_contactForce", lambda m, d, i, out: real_force(m, d, i, out))
            monkeypatch.setattr(cd, "memo_safe", lambda **_kw: False)
            monkeypatch.setattr(co, "memo_safe", lambda **_kw: False)
            import vifbench.envs.native_panda as np_mod
            import vifbench.families.block_build.depth_observer as bb_do
            monkeypatch.setattr(np_mod, "_memo_safe", lambda **_kw: False)
            monkeypatch.setattr(bb_do, "memo_safe", lambda **_kw: False)
        env = cls(**env_kwargs)
        env.lazy_policy_frames = True
        try:
            env.reset(case.test_scene)
            qpos_hist, qvel_hist, depth_hist = [], [], []
            for act in actions:
                env.step({"osc": act})
                d = getattr(env, "data", None) or env._backend.sim.data._data
                d = getattr(d, "_data", d)
                qpos_hist.append(d.qpos.copy())
                qvel_hist.append(d.qvel.copy())
                depth_hist.append(float(getattr(env, "_motion_substep_max_contact_depth_m", 0.0)))
            return qpos_hist, qvel_hist, depth_hist
        finally:
            env.close()
            if disable_fast_paths:
                monkeypatch.undo()

    opt_qpos, opt_qvel, opt_depth = run_once(disable_fast_paths=False)
    ref_qpos, ref_qvel, ref_depth = run_once(disable_fast_paths=True)

    for step_idx in range(len(actions)):
        assert np.array_equal(opt_qpos[step_idx], ref_qpos[step_idx])
        assert np.array_equal(opt_qvel[step_idx], ref_qvel[step_idx])
        assert opt_depth[step_idx] == ref_depth[step_idx]
