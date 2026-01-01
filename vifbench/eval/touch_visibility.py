"""clip admission using the pilot audit's two-pass toy pixel measure.

Call observe only for frames actually emitted by the clip. Physics and task
grading are independent of this render-side admission check.
"""
from __future__ import annotations

import numpy as np


class ClearWitnessAdmission:
    def __init__(self, env, *, width=280, height=224):
        import mujoco
        self.env = env
        self.model = getattr(env.sim.model, "_model", env.sim.model)
        self.data = getattr(env.sim.data, "_data", env.sim.data)
        # Segmentation labels are categorical. On the A10, the native 3.3.2
        # multisample framebuffer can blend IDs at an edge across byte 255,
        # producing an out-of-range label. Give masks their own non-MSAA
        # context; keep the emitted RGB context at the model's original quality.
        samples = int(self.model.vis.quality.offsamples)
        try:
            self.model.vis.quality.offsamples = 0
            self.renderer = mujoco.Renderer(self.model, width=width, height=height)
        finally:
            self.model.vis.quality.offsamples = samples
        self.renderer.enable_segmentation_rendering()
        self.rgb_renderer = None
        self.option = mujoco.MjvOption()
        self.option.geomgroup[0] = 0
        self.option.geomgroup[1] = 1
        self.robot_geoms = np.array([i for i in range(self.model.ngeom)
            if (self.model.geom(i).name or "").startswith(("robot0_", "gripper0_"))], dtype=int)
        if not len(self.robot_geoms):
            raise ValueError("clear-witness check requires robot geometry")
        self.records = {}
        self.width, self.height = width, height

    def _update_scene(self, renderer):
        from vifbench.envs.robot import ROBOT_CAMERA
        renderer.update_scene(self.data, camera=ROBOT_CAMERA, scene_option=self.option)
        sync = self.env._toy_sync
        if hasattr(sync, "deform_scene"):
            sync.deform_scene(renderer.scene, self.data)

    def render_rgb(self):
        import mujoco
        if self.rgb_renderer is None:
            self.rgb_renderer = mujoco.Renderer(self.model, width=self.width, height=self.height)
        self._update_scene(self.rgb_renderer)
        return self.rgb_renderer.render().copy()

    def _mask(self):
        import mujoco
        self._update_scene(self.renderer)
        pixels = self.renderer.render()
        return np.where(pixels[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), pixels[..., 0], -1)

    def measure(self, part_ids):
        """Visible toy pixels / pixels with the robot hidden, same toy state."""
        full = self._mask()
        alpha = self.model.geom_rgba[self.robot_geoms, 3].copy()
        try:
            self.model.geom_rgba[self.robot_geoms, 3] = 0
            clear = self._mask()
        finally:
            self.model.geom_rgba[self.robot_geoms, 3] = alpha
        result = {}
        for pid in part_ids:
            gids = self.env._toy_sync.toys[str(pid)]["geoms"]
            visible = int(np.isin(full, gids).sum())
            available = int(np.isin(clear, gids).sum())
            result[str(pid)] = {"visible_pixels": visible, "unoccluded_pixels": available,
                "fraction": min(1., visible / available) if available else 0.,
                "squash": float(self.env._toy_sync.toys[str(pid)]["level"])}
        return result

    def observe(self, timestamp, events, *, frame_index):
        # A witness must follow this press and precede the next press. This
        # stronger interval rule preserves readable order, including repeats.
        presses = [event for event in events if event.get("kind") == "touch"]
        eligible = [(i, event) for i, event in enumerate(presses)
                    if float(event["t"]) < timestamp - 1e-9
                    and (i + 1 == len(presses) or timestamp < float(presses[i + 1]["t"]) - 1e-9)]
        if not eligible:
            return
        index, event = eligible[-1]
        record = self.records.setdefault(index, {"part_id": str(event["part_id"]), "witnesses": []})
        if any(witness["frame"] == frame_index for witness in record["witnesses"]):
            return
        # Keep three distinct visible frames, rather than hundreds of masks.
        if len(record["witnesses"]) >= 3:
            return
        measurement = self.measure([event["part_id"]])[str(event["part_id"])]
        if (measurement["fraction"] >= .90 and measurement["squash"] > 0.
                and measurement["unoccluded_pixels"] >= 4):
            record["witnesses"].append({"frame": int(frame_index), "time": float(timestamp), **measurement})

    def result(self, events, expected_presses):
        presses = [event for event in events if event.get("kind") == "touch"]
        rows = [self.records.get(i, {"part_id": str(event["part_id"]), "witnesses": []})
                for i, event in enumerate(presses)]
        complete = bool(expected_presses > 0 and len(presses) == expected_presses)
        return {"passed": bool(complete and all(row["witnesses"] for row in rows)),
            "three_frame_witnesses": bool(complete and all(len(row["witnesses"]) >= 3 for row in rows)),
            "expected_presses": expected_presses, "observed_presses": len(presses), "presses": rows,
            "width": self.width, "height": self.height, "visible_fraction_threshold": .90,
            "minimum_reference_pixels": 4,
            "segmentation_samples": 0,
            "method": "two-pass segmentation; robot hidden in denominator; positive squash; before next press"}

    def close(self):
        self.renderer.close()
        if self.rgb_renderer is not None:
            self.rgb_renderer.close()
