"""Table-aligned geometry from the shared-room/scatter review, with free bodies.

Coordinates are table-relative metres. Household recipes retain separate visual
and physical primitives; bounds include both. No attachment or pose snapping.
"""

from functools import lru_cache
import itertools
import math
import xml.etree.ElementTree as ET
import numpy as np
from . import household as hh

RECTS = dict(
    left=[-0.210, -0.085, -0.065, 0.075],
    right=[0.085, 0.210, -0.065, 0.075],
    rear=[-0.205, 0.205, 0.100, 0.185],
    front=[-0.205, 0.205, -0.155, -0.090],
)
SCALES = {
    "copy_placement": dict(
        apple=1.15, marker=1.30, pliers=1.20, tape=1.08, wrench=1.15, rubber_duck=1.04
    ),
    "desk_zones": dict(
        marker=1.25,
        eraser=1.30,
        stapler=1.25,
        glue_stick=1.15,
        sharpener=1.30,
        paintbrush=1.20,
        tape=1.06,
    ),
}


@lru_cache(maxsize=1)
def _support_directions():
    n = 256
    i = np.arange(n)
    z = 1 - 2 * (i + 0.5) / n
    angle = i * math.pi * (3 - math.sqrt(5))
    radial = np.sqrt(1 - z * z)
    return np.vstack(
        (
            np.column_stack((radial * np.cos(angle), radial * np.sin(angle), z)),
            np.eye(3),
            -np.eye(3),
        )
    )


def _primitive_support(g, directions):
    d = directions @ g["R"]
    s = g["size"]
    kind = g["type"]
    if kind == "box":
        radius = np.sum(abs(d) * s, axis=1)
    elif kind == "ellipsoid":
        radius = np.linalg.norm(d * s, axis=1)
    elif kind == "capsule":
        radius = s[0] + s[1] * abs(d[:, 2])
    elif kind == "cylinder":
        radius = s[0] * np.linalg.norm(d[:, :2], axis=1) + s[1] * abs(d[:, 2])
    elif kind == "sphere":
        radius = np.full(len(d), s[0])
    else:
        raise ValueError(kind)
    return directions @ g["pos"] + radius


def recipe(name, mission_type):
    t = hh.build(name)
    # Flat annular contact faces follow the visible tape wall. The mockup's
    # oblate ellipsoid proxy rocks and can cut through its support when tilted.
    if name == "tape":
        original = t.collision[0]
        center = original["pos"].copy()
        t.collision = []
        for angle in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            t.collision.append(
                dict(
                    type="box",
                    size=np.array([0.0045, 0.0048, 0.009]),
                    pos=center
                    + np.array([0.018 * math.cos(angle), 0.018 * math.sin(angle), 0]),
                    R=hh.Rz(angle),
                    color=original["color"],
                )
            )
    scale = SCALES[mission_type].get(name, 1.0)
    for g in t.geoms + t.collision:
        g["size"] *= scale
        g["pos"] *= scale
    # Keep inertial properties tied to the original physical proxy, not light
    # decorations. Add exterior visual features as massless contact geometry.
    t.core_collision = tuple(dict(g) for g in t.collision)
    directions = _support_directions()
    support = np.max(
        np.stack([_primitive_support(g, directions) for g in t.collision]), axis=0
    )
    for original in t.geoms:
        value = _primitive_support(original, directions)
        if float(np.max(value - support)) > 0.0003:
            g = dict(original)
            g["massless_contact"] = True
            t.collision.append(g)
            support = np.maximum(support, value)
    if name == "tape":
        center = t.core_collision[0]["pos"].copy() - np.array([0.018, 0, 0]) * scale
        for angle in np.linspace(0, 2 * math.pi, 32, endpoint=False):
            t.collision.append(
                dict(
                    type="box",
                    size=np.array([0.00065, 0.0015, 0.0091]) * scale,
                    pos=center
                    + np.array(
                        [0.01285 * math.cos(angle), 0.01285 * math.sin(angle), 0.0001]
                    )
                    * scale,
                    R=hh.Rz(angle),
                    color=t.color,
                    massless_contact=True,
                    condim=3,
                )
            )
    if name in ('pear','grapes'):
        # A small flat bottom gives the rounded fruit a real support area.
        # It stays within the existing object bounds and is under 1 mm tall,
        # rather than relying on a long wait while an unstable proxy tips.
        lo,_=hh._bounds(t.geoms+t.collision)
        centre=t.core_collision[0]['pos'].copy()
        centre[2]=lo[2]+.00035*scale
        radius=.005 if name=='pear' else .003
        t.collision.append(dict(type='cylinder',size=np.array([radius,.00035])*scale,
            pos=centre,R=np.eye(3),color=t.color,massless_contact=True))
    if name == 'spoon' and mission_type == 'copy_placement':
        # Two rounded contact pads avoid a box/plate manifold collapsing from
        # two points to one at rest. They stay inside the old 4 mm flat's
        # footprint and retain its bottom tangent, mass and contact parameters.
        bowl = next(g for g in t.core_collision if g['type'] == 'ellipsoid')
        centre = bowl['pos'].copy()
        centre[2] -= bowl['size'][2] - .0001*scale
        for side in (-1, 1):
            t.collision.append(dict(type='ellipsoid',
                size=np.array([.0005,.0005,.0001])*scale,
                pos=centre+np.array([.0015,side*.0014,0])*scale,
                R=np.eye(3),color=t.color,massless_contact=True))
    if name == 'tape':
        # The many overlapping wall segments otherwise duplicate floor
        # manifolds. Three disjoint patches represent its flat annular face;
        # wall lower edges stay just 0.2 mm above that face, with contacts on.
        lo,_=hh._bounds(t.geoms+t.collision)
        floor=lo[2]
        for g in t.collision:
            a,_=hh._bounds([g])
            if g['type']=='box' and abs(g['R'][2,2])>.999999 and a[2]<floor+1e-6:
                g['size']=g['size'].copy();g['pos']=g['pos'].copy()
                g['size'][2]-=.0001*scale;g['pos'][2]+=.0001*scale
        centre=t.core_collision[0]['pos']-np.array([.018,0,0])*scale
        for angle in (0.,2*math.pi/3,4*math.pi/3):
            p=centre+np.array([.018*math.cos(angle),.018*math.sin(angle),0])*scale
            p[2]=floor+.0001*scale
            t.collision.append(dict(type='cylinder',size=np.array([.003,.0001])*scale,
                pos=p,R=np.eye(3),color=t.color,massless_contact=True))
    return t


@lru_cache(maxsize=None)
def local_bounds(name, mission_type):
    t = recipe(name, mission_type)
    lo, hi = hh._bounds(t.geoms + t.collision)
    return lo, hi


def corners(name, mission_type):
    return np.array(list(itertools.product(*zip(*local_bounds(name, mission_type)))))


@lru_cache(maxsize=None)
def primitive_template(name, mission_type):
    t = recipe(name, mission_type)
    return tuple(t.geoms + t.collision)


def world_primitives(obj, mission_type, origin=None, rotation=None):
    result = []
    R = np.asarray(obj["rotation"], float).reshape(3, 3)
    pos = np.asarray(obj["pos"], float)
    frame = np.eye(3) if rotation is None else np.asarray(rotation, float).T
    offset = np.zeros(3) if origin is None else np.asarray(origin, float)
    for original in primitive_template(obj["id"], mission_type):
        g = dict(original)
        g["pos"] = frame @ (R @ g["pos"] + pos - offset)
        g["R"] = frame @ R @ g["R"]
        result.append(g)
    return result


def object_bounds(obj, mission_type, origin=None, rotation=None):
    # Transform each primitive, then take its analytic bounds. Rotating a
    # precomputed AABB falsely raises a rolling sphere off its support plane.
    return hh._bounds(world_primitives(obj, mission_type, origin, rotation))


def object_pose_bounds(name,mission_type,positions,rotations):
    """Analytic primitive bounds for a batch of poses, never a rotated AABB."""
    positions=np.asarray(positions,dtype=float);rotations=np.asarray(rotations,dtype=float)
    lo=np.full_like(positions,np.inf);hi=np.full_like(positions,-np.inf)
    for g in primitive_template(name,mission_type):
        R=rotations@g['R'];center=positions+rotations@g['pos'];size=g['size']
        if g['type']=='box':half=abs(R)@size
        elif g['type']=='ellipsoid':half=np.linalg.norm(R*size[None,None,:],axis=2)
        elif g['type']=='sphere':half=np.full_like(center,size[0])
        elif g['type']=='capsule':half=size[0]+size[1]*abs(R[:,:,2])
        elif g['type']=='cylinder':half=size[0]*np.linalg.norm(R[:,:,:2],axis=2)+size[1]*abs(R[:,:,2])
        else:raise ValueError(g['type'])
        lo=np.minimum(lo,center-half);hi=np.maximum(hi,center+half)
    return lo,hi


def inside_circle(obj, mission_type, center, radius):
    from scipy.optimize import minimize_scalar

    directions = np.column_stack(
        (
            np.cos(np.linspace(0, 2 * math.pi, 65)[:-1]),
            np.sin(np.linspace(0, 2 * math.pi, 65)[:-1]),
            np.zeros(64),
        )
    )
    for g in world_primitives(obj, mission_type):
        p = g["pos"] - np.r_[center, 0]
        R = g["R"]
        size = g["size"]
        typ = g["type"]
        bound = (
            float(np.linalg.norm(size))
            if typ in ("box", "ellipsoid")
            else float(np.sum(size))
        )
        if np.linalg.norm(p[:2]) + bound <= radius + 1e-9:
            continue
        if typ == "box":
            pts = np.array(list(itertools.product(*[(-v, v) for v in size]))) @ R.T + p
            if np.max(np.linalg.norm(pts[:, :2], axis=1)) > radius + 1e-9:
                return False
            continue
        if typ == "capsule":
            ends = p[None, :] + np.array([-1, 1])[:, None] * size[1] * R[:, 2]
            if np.max(np.linalg.norm(ends[:, :2], axis=1)) + size[0] > radius + 1e-9:
                return False
            continue

        def support(ds):
            q = np.atleast_2d(ds) @ R
            if typ == "ellipsoid":
                r = np.linalg.norm(q * size, axis=1)
            elif typ == "sphere":
                r = np.full(len(q), size[0])
            elif typ == "cylinder":
                r = size[1] * abs(q[:, 2]) + size[0] * np.linalg.norm(q[:, :2], axis=1)
            else:
                raise ValueError(typ)
            return np.atleast_2d(ds) @ p + r

        values = support(directions)
        if values.max() > radius + 1e-9:
            return False
        # The support function's maxima give the furthest projected point.
        # Refine all sampled local maxima, including wraparound.
        for i, v in enumerate(values):
            if v < values[(i - 1) % 64] or v < values[(i + 1) % 64]:
                continue
            theta = i * 2 * math.pi / 64
            result = minimize_scalar(
                lambda t: -float(support([math.cos(t), math.sin(t), 0])[0]),
                bounds=(theta - 2 * math.pi / 64, theta + 2 * math.pi / 64),
                method="bounded",
                options={"xatol": 1e-12},
            )
            if -result.fun > radius + 1e-9:
                return False
    return True


def packing_bounds(name, mission_type, reading_frame=False):
    lo, hi = local_bounds(name, mission_type)
    if reading_frame:
        return np.array([-hi[0], -hi[1], lo[2]]), np.array([-lo[0], -lo[1], hi[2]])
    return lo, hi


def pack(names, rect, mission_type, margin=0.006, reading_frame=False):
    a, b, c, d = rect
    for axis in (0,1):
        widths = [
            (
                packing_bounds(n, mission_type, reading_frame)[1]
                - packing_bounds(n, mission_type, reading_frame)[0]
            )[axis]
            for n in names
        ]
        available=(b-a,d-c)[axis]-2*margin-sum(widths)
        gap=(max(.008,available/(len(names)-1)-.001)
             if reading_frame and len(names)>1 else .008)
        total = sum(widths) + gap * (len(names) - 1)
        other = max(
            (
                packing_bounds(n, mission_type, reading_frame)[1]
                - packing_bounds(n, mission_type, reading_frame)[0]
            )[1 - axis]
            for n in names
        )
        if (
            total + 2 * margin > (b - a, d - c)[axis]
            or other + 2 * margin > (b - a, d - c)[1 - axis]
        ):
            continue
        out = []
        offset = -total / 2
        for n, width in zip(names, widths):
            p = np.array([(a + b) / 2, (c + d) / 2])
            p[axis] += offset + width / 2
            lo, hi = packing_bounds(n, mission_type, reading_frame)
            out.append(p - (lo[:2] + hi[:2]) / 2)
            offset += width + gap
        return out
    raise RuntimeError(f"cannot pack {names} into {rect}")


def target_positions(scene, mission):
    kind = mission["mission_type"]
    a = mission["assignment"]
    out = {}
    fixtures = {f["id"]: f for f in scene.table["fixtures"]}
    for dest in sorted(set(a.values())):
        names = sorted(n for n in a if a[n] == dest)
        f = fixtures[dest]
        if kind == "desk_zones":
            ps = pack(names, f["rect"], kind, reading_frame=True)
            # The instruction goal uses a different position within every zone.
            # A shift of the mat plus edge-biased packing defeats absolute copy.
            if scene.table["instruction_scene"]:
                lo = min(
                    p[1] + packing_bounds(n, kind, True)[0][1]
                    for n, p in zip(names, ps)
                )
                for p in ps:
                    p[1] += f["rect"][2] + 0.006 - lo
            for n, p in zip(names, ps):
                out[n] = [*(np.array(f["origin"]) - p), 0.0035]
        else:
            out[names[0]] = [*f["xy"], f["support_z"] + 0.0005]
    return out


def visible_bounds(lo, hi, xy, heights=(0.0005, 0.150)):
    from vifbench.envs.tabletop_camera import fixed_tabletop_camera

    cam = fixed_tabletop_camera()
    axes = np.array(cam["xyaxes"]).reshape(2, 3)
    scale = 256 / math.tan(math.radians(cam["fovy"]) / 2)
    points = np.array(list(itertools.product(*zip(lo, hi))))
    center = (lo[:2] + hi[:2]) / 2
    for height in heights:
        q = points + np.r_[xy - center, height] - cam["pos"]
        depth = q @ (-np.cross(*axes))
        u = 320 + scale * (q @ axes[0]) / depth
        v = 256 - scale * (q @ axes[1]) / depth
        if (
            depth.min() <= 0
            or u.min() < 2
            or u.max() > 638
            or v.min() < 2
            or v.max() > 510
        ):
            return False
    return True


def scatter(names, mission_type, rng, xb, yb, *, min_center_y=None):
    """Irregular camera-admitted packing with the review's 24/8/8 mm rules.

    Sample visible candidate centers in vector batches, then backtrack whole
    arrangements. This preserves the geometric rules without repeatedly
    discarding a prefix just because one candidate is outside the camera.
    """
    from vifbench.envs.tabletop_camera import fixed_tabletop_camera

    cam = fixed_tabletop_camera()
    axes = np.array(cam["xyaxes"]).reshape(2, 3)
    scale = 256 / math.tan(math.radians(cam["fovy"]) / 2)
    original_names = list(names)
    names = sorted(
        names,
        key=lambda n: -float(
            np.prod(
                (local_bounds(n, mission_type)[1] - local_bounds(n, mission_type)[0])[
                    :2
                ]
            )
        ),
    )
    candidates = {}
    halves = {}
    centers = {}
    for name in names:
        lo, hi = local_bounds(name, mission_type)
        half = (hi - lo)[:2] / 2
        halves[name] = half
        centers[name] = (lo[:2] + hi[:2]) / 2
        points = (
            np.array(list(itertools.product(*zip(lo, hi)))) - np.r_[centers[name], 0]
        )
        found = []
        for _ in range(30):
            xy = rng.uniform(
                [
                    xb[0] + half[0],
                    max(
                        yb[0] + half[1],
                        min_center_y if min_center_y is not None else yb[0],
                    ),
                ],
                [xb[1] - half[0], yb[1] - half[1]],
                (1024, 2),
            )
            offsets = np.column_stack((xy, np.zeros(len(xy))))
            q = (
                points[None, None, :, :]
                + offsets[:, None, None, :]
                + np.array([[0, 0, 0.0005], [0, 0, 0.150]])[None, :, None, :]
                - cam["pos"]
            )
            depth = q @ (-np.cross(*axes))
            u = 320 + scale * (q @ axes[0]) / depth
            v = 256 - scale * (q @ axes[1]) / depth
            mask = np.all(
                (depth > 0) & (u >= 2) & (u <= 638) & (v >= 2) & (v <= 510), axis=(1, 2)
            )
            found.extend(xy[mask])
            if len(found) >= 512:
                break
        if not found:
            raise RuntimeError(f"{name} has no camera-admitted pickup area")
        candidates[name] = np.array(found[:512])
    for _ in range(1000):
        placed = []
        placed_half = []
        selected = {}
        for name in names:
            points = candidates[name]
            valid = np.ones(len(points), dtype=bool)
            for prior, half in zip(placed, placed_half):
                delta = abs(points - prior)
                gap = np.maximum(0, delta - halves[name] - half)
                valid &= (np.linalg.norm(gap, axis=1) >= 0.024) & (
                    np.min(delta, axis=1) >= 0.008
                )
            for p, q in itertools.combinations(placed, 2):
                delta = q - p
                v = points - p
                cross = abs(delta[0] * v[:, 1] - delta[1] * v[:, 0])
                denominator = np.maximum(
                    np.linalg.norm(delta),
                    np.maximum(
                        np.linalg.norm(v, axis=1), np.linalg.norm(points - q, axis=1)
                    ),
                )
                valid &= cross / denominator >= 0.008
            indices = np.flatnonzero(valid)
            if not len(indices):
                break
            point = points[int(rng.choice(indices))]
            placed.append(point)
            placed_half.append(halves[name])
            selected[name] = point - centers[name]
        if len(selected) == len(names):
            return [selected[n] for n in original_names]
    raise RuntimeError("scatter exhausted deterministic packing budget")


def geom(body, name, size, pos, rgba, typ="box", contact=True, **kw):
    kw.setdefault("group", "1")
    return ET.SubElement(
        body,
        "geom",
        name=name,
        type=typ,
        size=hh._f(size),
        pos=hh._f(pos),
        rgba=hh._f(rgba),
        contype="1" if contact else "0",
        conaffinity="1" if contact else "0",
        friction=".9 .01 .001",
        solref=".003 1",
        solimp=".97 .995 .0005",
        **kw,
    )


@lru_cache(maxsize=None)
def mass_properties(name, mission_type):
    """Compile only the core collision proxy to obtain its physical centroid."""
    import mujoco

    t = recipe(name, mission_type)
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", inertiagrouprange="3 3")
    world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(world, "body", name="object")
    ET.SubElement(body, "freejoint")
    for i, g in enumerate(t.core_collision):
        ET.SubElement(
            body,
            "geom",
            name=f"proxy_{i}",
            type=g["type"],
            size=hh._f(g["size"]),
            pos=hh._f(g["pos"]),
            quat=hh._f(hh._quat(g["R"])),
            density="450",
            group="3",
        )
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    measured = float(m.body_mass[1])
    mass = float(np.clip(measured, 0.015, 0.18))
    return dict(
        pos=hh._f(m.body_ipos[1]),
        quat=hh._f(m.body_iquat[1]),
        mass=str(mass),
        diaginertia=hh._f(m.body_inertia[1] * (mass / measured)),
    )


def populate_arena(arena, scene, camera_name, camera, work):
    from vifbench.envs.robot import TABLE_TOP_Z, _camera_pose
    from vifbench.envs.render_style import apply_render_style_xml

    top = TABLE_TOP_Z
    kind = scene.table["mission_type"]
    world = arena.worldbody
    ET.SubElement(
        arena.asset,
        "material",
        name="organize_table",
        texture="vif_laminate_tex",
        rgba=".78 .78 .78 1",
        specular=".08",
        shininess=".08",
    )
    arena.table_visual.set("material", "organize_table")
    arena.table_visual.set("rgba", ".6 .6 .6 1")
    arena.table_collision.set("rgba", "0 0 0 0")
    arena.table_collision.set("solref", ".003 1")
    arena.table_collision.set("solimp", ".97 .995 .0005")
    maps = {}
    sites = {}
    bodies = {}
    joints = {}
    for spec, pose in scene.parts:
        name = spec["id"]
        t = recipe(name, kind)
        prefix = "organize_" + name
        b = ET.SubElement(
            world,
            "body",
            name=prefix,
            pos=hh._f([*pose["xy"], top + pose["z"]]),
            quat=hh._f(hh._quat(hh.Rz(pose["yaw"]))),
        )
        ET.SubElement(b, "joint", type="free", name=prefix + "_joint", damping=".0002")
        ET.SubElement(b, "inertial", **mass_properties(name, kind))
        bodies[name] = prefix
        joints[name] = prefix + "_joint"
        ET.SubElement(
            b, "site", name=prefix + "_site", pos="0 0 0", size=".001", rgba="0 0 0 0"
        )
        sites[name] = prefix + "_site"
        for coll, gs in ((False, t.geoms), (True, t.collision)):
            for i, g in enumerate(gs):
                gn = prefix + ("_c" if coll else "_v") + str(i)
                geom(
                    b,
                    gn,
                    g["size"],
                    g["pos"],
                    [0, 0, 0, 0] if coll else g["color"],
                    g["type"],
                    coll,
                    quat=hh._f(hh._quat(g["R"])),
                    group="3" if coll else "1",
                    condim=str(g.get("condim", 6)) if coll else "3",
                    **(
                        {"density": "450"}
                        if coll and not g.get("massless_contact")
                        else {"mass": "0"}
                    ),
                )
                if coll:
                    maps[gn] = name
    if kind == "copy_placement":
        from .receptacles import (
            receptacle_geometry_primitives,
            receptacle_plate_shoulder_mesh,
        )
        from assetgen.parts import write_obj

        for j, f in enumerate(scene.table["fixtures"]):
            b = ET.SubElement(
                world, "body", name="receptacle_" + f["id"], pos=hh._f([*f["xy"], top])
            )
            color = [v / 255 for v in f["style"]["body_rgb"]] + [1.0]
            if f["id"] in ("ceramic_plate", "shallow_bowl"):
                mesh = "organize_shoulder_" + str(j)
                vertices, faces = receptacle_plate_shoulder_mesh(f, f["style"])
                import hashlib

                digest = hashlib.sha256(
                    np.asarray(vertices).tobytes() + np.asarray(faces).tobytes()
                ).hexdigest()[:16]
                path = work / (mesh + "_" + digest + ".obj")
                write_obj(path, vertices, faces)
                ET.SubElement(arena.asset, "mesh", name=mesh, file=str(path))
                ET.SubElement(
                    b,
                    "geom",
                    name=mesh,
                    type="mesh",
                    mesh=mesh,
                    rgba=hh._f(color),
                    contype="0",
                    conaffinity="0",
                )
            for g in receptacle_geometry_primitives(f, f["style"], j):
                attrs = dict(
                    name="organize_" + g["name"],
                    type=g["type"],
                    size=hh._f(g["size"]),
                    rgba=hh._f(color) if g["visible"] else "0 0 0 0",
                    group="1" if g["visible"] else "3",
                    contype="1" if g["collision"] else "0",
                    conaffinity="1" if g["collision"] else "0",
                    friction="1.2 .005 .0001",
                    solref=".003 1",
                    solimp=".97 .995 .0005",
                )
                for k in ("pos", "fromto"):
                    if k in g:
                        attrs[k] = hh._f(g[k])
                ET.SubElement(b, "geom", **attrs)
    elif kind == "desk_zones":
        origin = scene.table["fixture_origin"]
        b = ET.SubElement(
            world,
            "body",
            name="organize_mat",
            pos=hh._f([*origin, top]),
            euler="0 0 3.14159265359",
        )
        geom(
            b,
            "organize_mat_base",
            [0.223, 0.183, 0.0015],
            [0, 0.015, 0.0015],
            [0.22, 0.29, 0.29, 1],
        )
        for z, (a, c, d, e) in RECTS.items():
            geom(
                b,
                "organize_" + z + "_panel",
                [(c - a) / 2, (e - d) / 2, 0.0001],
                [(a + c) / 2, (d + e) / 2, 0.0031],
                [0.39, 0.48, 0.44, 1],
                contact=False,
            )
            for i, (p, s) in enumerate(
                (
                    (
                        [a - 0.0025, (d + e) / 2, 0.0033],
                        [0.0025, (e - d) / 2 + 0.005, 0.0002],
                    ),
                    (
                        [c + 0.0025, (d + e) / 2, 0.0033],
                        [0.0025, (e - d) / 2 + 0.005, 0.0002],
                    ),
                    ([(a + c) / 2, d - 0.0025, 0.0033], [(c - a) / 2, 0.0025, 0.0002]),
                    ([(a + c) / 2, e + 0.0025, 0.0033], [(c - a) / 2, 0.0025, 0.0002]),
                )
            ):
                geom(
                    b,
                    f"organize_{z}_border_{i}",
                    s,
                    p,
                    [0.90, 0.83, 0.67, 1],
                    contact=False,
                )
        # Preserve the review open book and red top bookmark.
        geom(
            b,
            "organize_book_cover",
            [0.064, 0.047, 0.0015],
            [0, 0.012, 0.0045],
            [0.31, 0.18, 0.10, 1],
        )
        for x in (-0.031, 0.031):
            geom(
                b,
                "organize_book_page_" + str(x),
                [0.030, 0.045, 0.004],
                [x, 0.012, 0.010],
                [0.94, 0.90, 0.78, 1],
            )
            for y in np.linspace(-0.018, 0.044, 6):
                geom(
                    b,
                    f"book_line_{x}_{y}",
                    [0.022, 0.00035, 0.0001],
                    [x, y, 0.0141],
                    [0.51, 0.48, 0.41, 1],
                    contact=False,
                )
        geom(
            b,
            "organize_bookmark",
            [0.006, 0.017, 0.0005],
            [0.033, 0.060, 0.014],
            [0.73, 0.20, 0.16, 1],
            contact=False,
        )
    arena._vif_geom_to_part = maps
    arena._vif_part_site_names = sites
    arena._vif_obj_body_names = bodies
    arena._vif_obj_joint_names = joints
    arena._vif_obj_weld_names = {}
    arena._vif_button_joint_names = {}
    arena._vif_trail_geom_names = []
    arena._vif_table_geom_name = arena.table_collision.get("name")
    arena._vif_suction_anchor_body = None
    position, quat = (
        (np.array(camera["frame_pos"]), np.array(camera["frame_quat"]))
        if "frame_pos" in camera
        else _camera_pose(camera)
    )
    arena.set_camera(
        camera_name,
        pos=position,
        quat=quat,
        camera_attribs={"mode": "fixed", "fovy": str(camera["fovy"])},
    )
    apply_render_style_xml(arena, camera_pos=position, work_dir=work, table_top_z=top)
