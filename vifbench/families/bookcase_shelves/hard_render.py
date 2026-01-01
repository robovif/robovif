"""Room render + rig geometry for the ``bookcase_hard`` difficulty row:
a shelf-PIN bookcase. Each column carries a row of pin holes at
``hard_layout.HOLE_PITCH``; the columns' hole rows are staggered by a third
of a pitch, so no height is shared across columns. 4-5 identical boards are
taken from a pile on the rug and seated on their target holes.

Everything that is not the case geometry is the bookcase_shelves v2 stack,
reused verbatim (``render._Rig`` contract rig: acceleration clamp, limit
braking, brake ramps, convergence-asserted attach/seat, seat slide, slot
corridor clamp; ``render._panda_suction_xml`` suction Panda; the vertical
near-edge grip and strictly y-monotone carry recipe of). The
easy row's module ``render`` is not touched: this module owns its own
geometry globals and its own copies of the primitives that read them.

Geometry choices are MEASURED (scripts/bookcase_hard_probe.py and
scripts/bookcase_hard_contact_audit.py):

- columns narrowed to fit three in the reach envelope (outer column
  centres at |x| = COL_W + PANEL_T);
- the hole band starts high enough that every middle-column staging point
  keeps the >= 0.33 m inner-workspace distance from the base axis that the
  easy row's l1 elbow-limit failure established, and ends below the top
  seat reach limit;
- ``configure`` exists for the feasibility probes only (variants of
  column count / width / pitch / base); the registered row uses the module
  defaults.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from . import hard_layout as L
from . import render as R

FPS = R.FPS
FRAME_W, FRAME_H = R.FRAME_W, R.FRAME_H
ZDN = R.ZDN
_Rig = R._Rig

# ---------------------------------------------------------------- case
SCALE = R.SCALE
HGT, DEP = R.HGT, R.DEP
PANEL_T = R.PANEL_T
BACK_T = R.BACK_T
CASE_LIFT = R.CASE_LIFT
DIVIDER_SETBACK = R.DIVIDER_SETBACK
CY = R.CY
FRONT_Y = R.FRONT_Y
BACK_Y = R.BACK_Y
RUG_TOP = R.RUG_TOP
STAGE_Y = R.STAGE_Y
GRASP_TOL = R.GRASP_TOL
PLACE_TOL = R.PLACE_TOL
CORRIDOR_DX = R.CORRIDOR_DX
CORRIDOR_DZ = R.CORRIDOR_DZ

# geometry globals (set by configure; module defaults = the registered row)
COLUMNS: tuple[str, ...] = ()
COL_W = 0.0
WID = 0.0
CX = 0.0
COL_X: dict[str, float] = {}
DIVIDER_X: list[float] = []
SHELF_HALF = (0.0, 0.0, 0.0)
SHELF_SEATED_Y = 0.0
GRIP_BACK = 0.0
BASE = np.zeros(3)
PILE_C = (0.0, 0.0)
N_PILE = 0
PARK = np.zeros(3)
CAMERA: tuple = ()
HOLE_Z_BASE: dict[str, list[float]] = {}
HOLE_Z: dict[str, list[float]] = {}
POSTURE_J3: dict[str, float] = {}
COLUMN_ORDER: tuple[str, ...] = ()
HOLE_SHIFT_M = 0.0
_ACTIVE_SCENE_SEED: int | None = None
_HOLE_DECIMALS = 4


def configure(
    *,
    columns: tuple[str, ...] = L.COLUMNS,
    col_w: float = L.RENDER_COL_W,
    holes: int = L.HOLES_PER_COLUMN,
    pitch: float = L.HOLE_PITCH,
    z0: float = L.HOLE_Z0,
    board_t: float = L.BOARD_T,
    base_y: float = L.RENDER_BASE_Y,
    n_pile: int = L.PILE_BOARDS,
    posture_j3: dict[str, float] | None = None,
    hole_shift: float = L.HOLE_SHIFT_M,
    column_order: tuple[str, ...] | None = None,
    park: tuple[float, float, float] | None = None,
    check: bool = True,
) -> None:
    """(Re)build the geometry globals. The registered row is the default
    call made at import; probes pass variants."""
    global COLUMNS, COL_W, WID, CX, COL_X, DIVIDER_X, SHELF_HALF, SHELF_SEATED_Y
    global GRIP_BACK, BASE, PILE_C, N_PILE, PARK, CAMERA, HOLE_Z_BASE, HOLE_Z
    global POSTURE_J3, HOLE_SHIFT_M, COLUMN_ORDER
    COLUMNS = tuple(columns)
    n = len(COLUMNS)
    COL_W = float(col_w)
    WID = n * COL_W + (n + 1) * PANEL_T
    CX = 0.0
    pitch_x = COL_W + PANEL_T
    COL_X = {c: (i - (n - 1) / 2.0) * pitch_x for i, c in enumerate(COLUMNS)}
    DIVIDER_X = [(i + 1 - n / 2.0) * pitch_x for i in range(n - 1)]
    SHELF_HALF = (COL_W / 2 - 0.008, DEP / 2 - 0.008, float(board_t) / 2.0)
    SHELF_SEATED_Y = FRONT_Y + SHELF_HALF[1]
    GRIP_BACK = SHELF_HALF[1] - 0.02
    BASE = np.array([0.0, float(base_y), 0.15])
    PILE_C = (0.47, 0.01)
    N_PILE = int(n_pile)
    PARK = np.array(L.RENDER_PARK if park is None else park, dtype=float)
    CAMERA = ((1.00, -1.10, 0.95), (0.05, 0.20, 0.42), 48.0)
    # board CENTRE height per hole: the board's underside rests on the pin
    # (hole height), so the centre is half a board above it
    HOLE_Z_BASE = {
        c: [float(z0 + i * pitch / n + k * pitch + board_t / 2.0) for k in range(int(holes))]
        for i, c in enumerate(COLUMNS)
    }
    HOLE_Z = {c: list(v) for c, v in HOLE_Z_BASE.items()}
    default_posture = {c: 0.0 for c in COLUMNS}
    default_posture.update(L.RENDER_POSTURE_J3)
    POSTURE_J3 = dict(default_posture if posture_j3 is None else posture_j3)
    HOLE_SHIFT_M = float(hole_shift)
    COLUMN_ORDER = tuple(L.INSTALL_COLUMN_ORDER if column_order is None else column_order)
    if check:
        _module_asserts()


def hole_z_for_seed(seed: int | None) -> dict[str, list[float]]:
    """Per-scene global shift of the whole hole grid (every column by the
    same amount, uniform in +-HOLE_SHIFT_M): the policy cannot memorise
    absolute seat heights and must read the holes from the image; hole
    order, pitch and the inter-column stagger are unchanged."""
    if seed is None:
        return {c: list(v) for c, v in HOLE_Z_BASE.items()}
    rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) ^ 0x5EED_B00C)
    shift = float(rng.uniform(-HOLE_SHIFT_M, HOLE_SHIFT_M))
    return {c: [float(z + shift) for z in v] for c, v in HOLE_Z_BASE.items()}


def apply_scene_seed(seed: int | None, *, hole_decimals: int = 4) -> None:
    global _ACTIVE_SCENE_SEED, _HOLE_DECIMALS
    if hole_decimals not in (4, 8):
        raise ValueError('hard-bookcase hole precision must be 4 or 8 decimals')
    _HOLE_DECIMALS = hole_decimals
    _ACTIVE_SCENE_SEED = None if seed is None else int(seed)
    for c, v in hole_z_for_seed(seed).items():
        HOLE_Z[c][:] = v


def _pile_center(k: int) -> np.ndarray:
    return np.array([PILE_C[0], PILE_C[1], RUG_TOP + SHELF_HALF[2] * (2 * k + 1)])


def _slot_world(name: str) -> np.ndarray:
    column, k = L.parse_hole(name)
    return np.array([COL_X[column], SHELF_SEATED_Y, HOLE_Z[column][k]])


def _attach_of(shelf_center: np.ndarray) -> np.ndarray:
    return shelf_center + np.array([0.0, -GRIP_BACK, SHELF_HALF[2] + 0.002])


def _reach(p) -> float:
    return float(np.linalg.norm(np.asarray(p, float) - BASE))


def _module_asserts() -> None:
    """The easy row's reach-envelope proof, re-run on this geometry over the
    whole shifted hole range (lowest hole - shift .. highest hole + shift)."""
    for c in COLUMNS:
        for z in HOLE_Z_BASE[c]:
            for dz in (-HOLE_SHIFT_M, HOLE_SHIFT_M):
                seat_ee = _attach_of(np.array([COL_X[c], SHELF_SEATED_Y, z + dz]))
                assert 0.30 < _reach(seat_ee) < 0.79, ("seat reach", c, z, _reach(seat_ee))
                stage = np.array([COL_X[c], STAGE_Y, z + dz + SHELF_HALF[2] + 0.002])
                assert _reach(stage) >= 0.33, ("stage inner edge", c, z, _reach(stage))
    for k in range(N_PILE):
        assert 0.30 < _reach(_attach_of(_pile_center(k))) < 0.79, ("pile", k)
    assert _attach_of(_pile_center(0))[1] < STAGE_Y < SHELF_SEATED_Y - GRIP_BACK
    top = max(max(v) for v in HOLE_Z_BASE.values()) + HOLE_SHIFT_M + SHELF_HALF[2]
    assert top < CASE_LIFT + HGT - PANEL_T - 0.05, "top hole too close to the case top"
    low = min(min(v) for v in HOLE_Z_BASE.values()) - HOLE_SHIFT_M - SHELF_HALF[2]
    assert low > CASE_LIFT + PANEL_T + 0.01, "lowest hole below the case floor"


# ---------------------------------------------------------------- scene XML

def _room_xml(cam: str, wall_y: float = 0.85) -> str:
    g = 'group="2" contype="0" conaffinity="0"'
    return f"""
    <geom name="floor" type="plane" size="6 6 0.1" rgba="0.72 0.62 0.50 1" {g}/>
    <geom type="box" size="3 0.05 1.4" pos="0 {wall_y + 0.05} 1.4" rgba="0.82 0.78 0.70 1" {g}/>
    <geom type="box" size="0.05 2.5 1.4" pos="-2.0 {wall_y - 2.0} 1.4" rgba="0.86 0.83 0.77 1" {g}/>
    <geom type="box" size="0.5 0.012 0.35" pos="-1.3 {wall_y - 0.005} 1.6" rgba="0.95 0.95 0.97 1" {g}/>
    <geom type="box" size="0.52 0.010 0.37" pos="-1.3 {wall_y + 0.005} 1.6" rgba="0.35 0.30 0.25 1" {g}/>
    <geom type="cylinder" size="1.05 {RUG_TOP/2:.4f}" pos="0.1 0.05 {RUG_TOP/2:.4f}" rgba="0.55 0.58 0.52 1" {g}/>
    <geom type="cylinder" size="0.16 {BASE[2]/2:.4f}" pos="{BASE[0]} {BASE[1]} {BASE[2]/2:.4f}" rgba="0.42 0.42 0.46 1" {g}/>
    {cam}
    """


def _case_xml() -> str:
    wood = "0.82 0.70 0.53 1"
    lift = CASE_LIFT
    sx = WID / 2 - PANEL_T / 2
    side_half = (PANEL_T / 2, DEP / 2, HGT / 2)
    topbot_half = ((WID - 2 * PANEL_T) / 2, DEP / 2, PANEL_T / 2)
    back_half = ((WID - 2 * PANEL_T) / 2, BACK_T / 2, (HGT - 2 * PANEL_T) / 2)
    divider_half = (PANEL_T / 2, DEP / 2 - DIVIDER_SETBACK / 2, (HGT - 2 * PANEL_T) / 2)
    parts = [
        R._box_body("case_side_l", side_half, (CX - sx, CY, lift + HGT / 2), wood),
        R._box_body("case_side_r", side_half, (CX + sx, CY, lift + HGT / 2), wood),
        R._box_body("case_top", topbot_half, (CX, CY, lift + HGT - PANEL_T / 2), wood),
        R._box_body("case_bottom", topbot_half, (CX, CY, lift + PANEL_T / 2), wood),
        R._box_body("case_back", back_half, (CX, BACK_Y - BACK_T / 2, lift + HGT / 2), wood),
        R._box_body(
            "case_plinth", (WID / 2, DEP / 2 - 0.01, lift / 2), (CX, CY, lift / 2),
            "0.55 0.44 0.32 1",
        ),
    ]
    for i, x in enumerate(DIVIDER_X):
        parts.append(
            R._box_body(
                f"case_divider{i}", divider_half,
                (CX + x, CY + DIVIDER_SETBACK / 2, lift + HGT / 2), wood,
            )
        )
    # pin holes: a dark dot on both inner side faces of every column, front
    # and rear hole rows (real shelf-pin drilling), at the hole height = the
    # board's underside. Visual only (group 2, no collision).
    hole_r = 0.0045
    marks = []
    for c in COLUMNS:
        for z_centre in HOLE_Z[c]:
            z = z_centre - SHELF_HALF[2]
            for sxx in (-COL_W / 2, COL_W / 2):
                x = COL_X[c] + sxx + (0.0012 if sxx < 0 else -0.0012)
                for y in (FRONT_Y + 0.028, BACK_Y - 0.035):
                    marks.append(
                        f'<geom type="cylinder" size="{hole_r:.4f} 0.0012" '
                        f'pos="{x:.4f} {y:.4f} {z:.{_HOLE_DECIMALS}f}" quat="0.7071 0 0.7071 0" '
                        f'rgba="0.16 0.13 0.11 1" group="2" contype="0" conaffinity="0"/>'
                    )
    return "".join(parts) + "".join(marks)


def _build_scene() -> str:
    shelves = "".join(
        R._box_body(f"shelf{k}", SHELF_HALF, (0, 0, 0), "0.46 0.30 0.18 1", mocap=True)
        for k in range(N_PILE)
    )
    pa, pb = R._panda_suction_xml(tuple(BASE), base_yaw=math.radians(90))
    cam = R._cam_xml(CAMERA[0], CAMERA[1], fovy=CAMERA[2])
    body = _room_xml(cam) + _case_xml() + pb + shelves
    return R._scene_xml(pa, body)


# ---------------------------------------------------------------- primitives
# copies of render.execute_* that read THIS module's geometry globals

def _posture(rig: _Rig, column: str) -> None:
    rig.NEUTRAL = R._Rig.NEUTRAL.copy()
    rig.NEUTRAL[2] = float(POSTURE_J3.get(column, 0.0))


def execute_pick(rig: _Rig, name: str):
    src_world = rig.get_mocap(name)
    att = _attach_of(src_world)
    off = src_world - att
    _posture(rig, COLUMNS[0])
    hover = att + np.array([0.0, 0.0, 0.10])
    R.execute_keyposes(rig, R.departure_keyposes(rig) + [R.KeyPose(hover, stop=False),
        R.KeyPose(att + [0, 0, 0.012], stop=False, speed=0.40),
        R.KeyPose(att, stop=True, event=f"{name} attach", speed=0.10,
                  tolerance=GRASP_TOL, approach=True)])
    rig.suction(True)
    rig.snap()
    off0 = rig.get_mocap(name) - rig.ee()
    return src_world, off, off0


def execute_place(rig: _Rig, name: str, slot: str, src_world, off, off0) -> None:
    seat_shelf = _slot_world(slot)
    seat_ee = seat_shelf - off
    stage = np.array([seat_ee[0], STAGE_Y, seat_ee[2]])
    att = _attach_of(src_world)
    lift = att + np.array([0.0, 0.0, 0.10])
    _posture(rig, L.parse_hole(slot)[0])
    R.execute_keyposes(rig, [R.KeyPose(lift, stop=False, speed=0.40),
                            R.KeyPose(stage, stop=False, speed=0.40),
                            R.KeyPose(seat_ee, stop=True, event=f"{name} seat in {slot}",
                                      speed=0.25, tolerance=PLACE_TOL)],
                       carry=name, carry_seat=(off0, off), carry_off=off,
                       carry_clamps=[None, None, (seat_shelf, CORRIDOR_DX, CORRIDOR_DZ)])
    rig.seat(name, seat_shelf)
    rig.carry_clamp = None
    rig.suction(False)
    rig.snap()
    # Clearance departure is part of the next grasp/rest trajectory.


def finish_oracle(rig: _Rig) -> None:
    _posture(rig, "l")
    R.finish_oracle(rig, PARK, reset_posture=False)


def execute_install(rig: _Rig, name: str, slot: str) -> None:
    src_world, off, off0 = execute_pick(rig, name)
    execute_place(rig, name, slot, src_world, off, off0)


def _warmup(rig: _Rig) -> None:
    """Unrecorded move from the NEUTRAL ready pose to PARK (render._warmup's
    contract; 4 s because this PARK is farther from NEUTRAL), asserted."""
    for _ in range(int(4.0 * FPS)):
        rig.ik_step(PARK, zdes=ZDN)
        rig._track_step()
    gap = float(np.linalg.norm(rig.ee() - PARK))
    if gap > 0.005:
        raise RuntimeError(f"bookcase_hard warmup did not reach PARK ({gap * 1000:.1f} mm)")
    rig.max_accel = 0.0
    rig._dq_prev = np.zeros(7)


def _reset_pile(rig: _Rig) -> None:
    for k in range(N_PILE):
        rig.set_mocap(f"shelf{k}", pos=_pile_center(k), quat=(1, 0, 0, 0))


def install_order(target_slots) -> list[str]:
    """Oracle order: columns in COLUMN_ORDER, bottom-up within a column
    (installing UNDER a seated board is infeasible at every spacing)."""
    return L.install_order(target_slots, COLUMN_ORDER)


def render_slots(
    target_slots: list[str],
    *,
    seed: int = 0,
    goal_image_only: bool = False,
    contact_hook: Callable[[_Rig, int], None] | None = None,
) -> np.ndarray:
    if not 1 <= len(target_slots) <= N_PILE:
        raise ValueError(f"bookcase_hard renders 1-{N_PILE} boards per episode")
    apply_scene_seed(seed)
    rig = _Rig(_build_scene())
    rig.contact_hook = contact_hook
    try:
        _reset_pile(rig)
        _warmup(rig)
        for j, slot in enumerate(install_order(target_slots)):
            execute_install(rig, f"shelf{N_PILE - 1 - j}", slot)
        finish_oracle(rig)
        if rig.max_accel > _Rig.ACCEL + 1e-6:
            raise RuntimeError(
                f"bookcase_hard render: joint acceleration contract violated "
                f"({rig.max_accel:.4f} > {_Rig.ACCEL})")
        if goal_image_only:
            return np.asarray(rig.frames[-1])[None]
        return np.asarray(rig.frames, dtype=np.uint8)
    finally:
        rig.close()


def render_test(seed: int | None = None) -> np.ndarray:
    apply_scene_seed(seed)
    rig = _Rig(_build_scene())
    try:
        _reset_pile(rig)
        _warmup(rig)
        rig.snap()
        return np.asarray(rig.frames[-1])
    finally:
        rig.close()


configure()


__all__ = ["FPS", "apply_scene_seed", "configure", "execute_install", "execute_pick",
           "execute_place", "hole_z_for_seed", "install_order", "render_test",
           "render_slots"]
