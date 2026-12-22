from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vifbench.envs.rendering import (
    DEFAULT_SUPERSAMPLE,
    SupersampledRenderer,
    area_downsample_rgb,
)


def _source_image(width: int, height: int, scale: int) -> np.ndarray:
    image = np.empty((height * scale, width * scale, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            for channel in range(3):
                base = 17 * y + 29 * x + 37 * channel
                block = np.arange(scale * scale, dtype=np.uint16).reshape(
                    scale, scale
                )
                image[
                    y * scale : (y + 1) * scale,
                    x * scale : (x + 1) * scale,
                    channel,
                ] = (base + block) % 256
    return image


def _manual_area_average(
    image: np.ndarray, width: int, height: int, scale: int
) -> np.ndarray:
    expected = np.empty((height, width, 3), dtype=np.uint8)
    count = scale * scale
    for y in range(height):
        for x in range(width):
            block = image[
                y * scale : (y + 1) * scale,
                x * scale : (x + 1) * scale,
            ]
            for channel in range(3):
                total = sum(int(value) for value in block[:, :, channel].flat)
                expected[y, x, channel] = (total + count // 2) // count
    return expected


@pytest.mark.parametrize("supersample", [1, 2, 4])
def test_area_downsample_rgb_is_exact_and_contiguous(supersample: int):
    width, height = 3, 2
    image = _source_image(width, height, supersample)

    observed = area_downsample_rgb(
        image,
        width=width,
        height=height,
        supersample=supersample,
    )

    assert observed.dtype == np.uint8
    assert observed.shape == (height, width, 3)
    assert observed.flags.c_contiguous
    assert np.array_equal(
        observed,
        _manual_area_average(image, width, height, supersample),
    )
    assert not np.shares_memory(observed, image)


def test_area_downsample_rgb_rounds_half_up_without_pillow_pass_rounding():
    image = np.zeros((2, 4, 3), dtype=np.uint8)
    image[1, 1, 0] = 1  # mean 0.25 -> 0
    image[0, 2, 1] = 1
    image[1, 2, 1] = 1  # mean 0.5 -> 1

    observed = area_downsample_rgb(
        image,
        width=2,
        height=1,
        supersample=2,
    )

    assert observed[0, 0, 0] == 0
    assert observed[0, 1, 1] == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"width": 0, "height": 1, "supersample": 1}, "width"),
        ({"width": 1, "height": -1, "supersample": 1}, "height"),
        ({"width": 1, "height": 1, "supersample": 0}, "supersample"),
        ({"width": True, "height": 1, "supersample": 1}, "width"),
        ({"width": 1, "height": 1, "supersample": False}, "supersample"),
    ],
)
def test_area_downsample_rgb_rejects_invalid_dimensions(kwargs, message: str):
    with pytest.raises(ValueError, match=message):
        area_downsample_rgb(np.zeros((1, 1, 3), dtype=np.uint8), **kwargs)


def test_area_downsample_rgb_rejects_wrong_shape_and_dtype():
    with pytest.raises(ValueError, match="image must have shape"):
        area_downsample_rgb(
            np.zeros((2, 2, 3), dtype=np.uint8),
            width=2,
            height=2,
            supersample=2,
        )
    with pytest.raises(TypeError, match="dtype uint8"):
        area_downsample_rgb(
            np.zeros((2, 2, 3), dtype=np.float32),
            width=2,
            height=2,
            supersample=1,
        )


class _FakeRenderer:
    def __init__(
        self,
        module,
        model,
        *,
        height: int,
        width: int,
    ) -> None:
        self.module = module
        self.model = model
        self.height = height
        self.width = width
        self.closed = False
        self.camera = None
        self.scene_option = None

    def update_scene(self, data, *, camera, scene_option=None) -> None:
        del data
        self.camera = camera
        self.scene_option = scene_option

    def render(self) -> np.ndarray:
        if self.module.mutate_during_render:
            self.module.state[0] += 1.0
        if self.module.raise_during_render:
            raise RuntimeError("synthetic render failure")
        return self.module.image

    def close(self) -> None:
        self.closed = True


class _FakeMujoco:
    mjtState = SimpleNamespace(mjSTATE_INTEGRATION=object())

    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self.state = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
        self.mutate_during_render = False
        self.raise_during_render = False
        self.renderers: list[_FakeRenderer] = []

    def Renderer(self, model, *, height: int, width: int) -> _FakeRenderer:
        renderer = _FakeRenderer(
            self,
            model,
            height=height,
            width=width,
        )
        self.renderers.append(renderer)
        return renderer

    def mj_stateSize(self, model, state_spec) -> int:
        del model
        assert state_spec is self.mjtState.mjSTATE_INTEGRATION
        return len(self.state)

    def mj_getState(self, model, data, output, state_spec) -> None:
        del model, data
        assert state_spec is self.mjtState.mjSTATE_INTEGRATION
        output[:] = self.state


def _fake_model(*, offwidth: int = 1, offheight: int = 1):
    return SimpleNamespace(
        vis=SimpleNamespace(
            global_=SimpleNamespace(offwidth=offwidth, offheight=offheight)
        )
    )


@pytest.mark.parametrize("supersample", [1, 2, 4])
def test_supersampled_renderer_allocates_grows_renders_and_closes(
    supersample: int,
):
    width, height = 3, 2
    image = _source_image(width, height, supersample)
    module = _FakeMujoco(image)
    model = _fake_model(offwidth=2, offheight=9)
    option = object()

    with SupersampledRenderer(
        model,
        width=width,
        height=height,
        supersample=supersample,
        mujoco_module=module,
    ) as renderer:
        observed = renderer.render(
            SimpleNamespace(),
            camera="render_camera",
            scene_option=option,
        )
        fake = module.renderers[0]
        assert (fake.width, fake.height) == (
            width * supersample,
            height * supersample,
        )
        assert fake.camera == "render_camera"
        assert fake.scene_option is option
        assert model.vis.global_.offwidth == max(2, width * supersample)
        assert model.vis.global_.offheight == max(9, height * supersample)
        assert np.array_equal(
            observed,
            _manual_area_average(image, width, height, supersample),
        )
        assert observed.flags.c_contiguous

    assert fake.closed
    renderer.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        renderer.render(SimpleNamespace(), camera="render_camera")


def test_supersampled_renderer_rejects_invalid_constructor_values():
    module = _FakeMujoco(np.zeros((2, 2, 3), dtype=np.uint8))
    model = _fake_model()
    for kwargs in (
        {"width": 0, "height": 1, "supersample": 1},
        {"width": 1, "height": True, "supersample": 1},
        {"width": 1, "height": 1, "supersample": False},
    ):
        with pytest.raises(ValueError, match="positive integer"):
            SupersampledRenderer(model, mujoco_module=module, **kwargs)
    assert not module.renderers


def test_supersampled_renderer_detects_integration_state_mutation():
    module = _FakeMujoco(np.zeros((2, 2, 3), dtype=np.uint8))
    module.mutate_during_render = True
    renderer = SupersampledRenderer(
        _fake_model(),
        width=1,
        height=1,
        supersample=2,
        mujoco_module=module,
    )
    try:
        with pytest.raises(
            AssertionError,
            match="render mutated MuJoCo integration state",
        ):
            renderer.render(SimpleNamespace(), camera=0)
    finally:
        renderer.close()


def test_supersampled_renderer_checks_state_when_raw_render_raises():
    module = _FakeMujoco(np.zeros((2, 2, 3), dtype=np.uint8))
    module.mutate_during_render = True
    module.raise_during_render = True
    renderer = SupersampledRenderer(
        _fake_model(),
        width=1,
        height=1,
        supersample=2,
        mujoco_module=module,
    )
    try:
        with pytest.raises(
            AssertionError,
            match="render mutated MuJoCo integration state",
        ):
            renderer.render(SimpleNamespace(), camera=0)
    finally:
        renderer.close()


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        (
            np.zeros((1, 1, 3), dtype=np.uint8),
            ValueError,
            "image must have shape",
        ),
        (
            np.zeros((2, 2, 3), dtype=np.float32),
            TypeError,
            "dtype uint8",
        ),
    ],
)
def test_supersampled_renderer_validates_high_resolution_frame(
    image: np.ndarray,
    error: type[Exception],
    message: str,
):
    module = _FakeMujoco(image)
    with SupersampledRenderer(
        _fake_model(),
        width=1,
        height=1,
        supersample=2,
        mujoco_module=module,
    ) as renderer:
        with pytest.raises(error, match=message):
            renderer.render(SimpleNamespace(), camera="render_camera")


def test_default_supersample_is_two():
    assert DEFAULT_SUPERSAMPLE == 2


@pytest.mark.parametrize("supersample", [1, 2, 4])
def test_real_mujoco_pixels_are_deterministic_at_each_scale(supersample: int):
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        "<mujoco><visual><global offwidth='8' offheight='8'/></visual>"
        "<worldbody><light pos='0 0 1'/><geom type='sphere' size='.1' "
        "rgba='.2 .6 .9 1'/><camera name='camera' pos='0 -1 .5' "
        "xyaxes='1 0 0 0 .45 .89'/></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    with SupersampledRenderer(
        model,
        width=32,
        height=24,
        supersample=supersample,
        mujoco_module=mujoco,
    ) as renderer:
        first = renderer.render(data, camera="camera")
        second = renderer.render(data, camera="camera")

    assert np.array_equal(first, second)


@pytest.mark.parametrize("prefix", ["", "vif_"])
def test_only_plate_wells_skip_shadow_casting_after_every_scene_update(prefix):
    import mujoco

    names = [f"{prefix}slot_plate_{part}_0" for part in
             ("well", "base", "rim_visual", "shoulder_visual", "glaze")]
    names += [f"{prefix}slot_mat_base_0", "family_object"]
    geoms = "".join(
        f'<geom name="{name}" type="cylinder" size=".03 .003" '
        f'pos="{i * .08} 0 0"/>' for i, name in enumerate(names)
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><light pos="0 0 1"/>' + geoms +
        '<site name="site" type="sphere" size=".01"/>'
        '<camera name="camera" pos="0 -1 .5" xyaxes="1 0 0 0 .45 .89"/>'
        '</worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    well = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, names[0])
    with SupersampledRenderer(model, width=32, height=24, supersample=1) as renderer:
        assert renderer._plate_well_geoms == {well}
        for _ in range(2):
            # Record original categories, including a site whose objid can
            # overlap the well's: only mjOBJ_GEOM entries may be excluded.
            renderer._renderer.update_scene(data, camera="camera")
            scene = renderer._renderer.scene
            original = {(g.objtype, g.objid): g.category
                        for g in scene.geoms[:scene.ngeom]}
            renderer.render(data, camera="camera")
            for geom in scene.geoms[:scene.ngeom]:
                expected = (mujoco.mjtCatBit.mjCAT_DECOR
                            if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM and geom.objid == well
                            else original[geom.objtype, geom.objid])
                assert geom.category == expected
