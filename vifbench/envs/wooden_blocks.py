"""Shared physical wooden-piece XML, Panda, table and cozy-room assets."""

from __future__ import annotations
import copy
import xml.etree.ElementTree as ET
import numpy as np
from vifbench.core.scene import Scene
from vifbench.envs.robot import TABLE_TOP_Z, build_robot_model_xml

PHYSICS_DT = 0.002

def _str(values):
    return " ".join(format(float(v), ".12g") for v in values)


def _geom(parent, g, name, *, mass=None):
    size = np.array(g["size"], float)
    if g["type"] == "box":
        size /= 2
    attrs = dict(
        name=name,
        type=g["type"],
        size=_str(size),
        pos=_str(g["xyz"]),
        rgba=_str(g["rgba"]),
        friction="1.0 .005 .0001",
        solref=".010 1",
        solimp=".95 .99 .001",
        margin=".0001",
        gap="0",
        condim="6",
    )
    if g.get("visual"):
        attrs.update(contype="0", conaffinity="0", mass="0", group="1")
    else:
        attrs.update(contype="1", conaffinity="1", group="0")
    if mass is not None and not g.get("visual"):
        attrs["mass"] = str(mass)
    if "euler" in g:
        attrs["euler"] = _str(g["euler"])
    element = ET.SubElement(parent, "geom", **attrs)
    if not g.get("visual"):
        visual = dict(
            attrs,
            name=name + "_visual",
            contype="0",
            conaffinity="0",
            mass="0",
            group="1",
        )
        ET.SubElement(parent, "geom", **visual)
    return element


def model_xml(scene):
    empty = Scene(
        parts=[],
        table={
            k: copy.deepcopy(v)
            for k, v in scene.table.items()
            if k not in ("fixtures",)
        },
        camera=scene.camera,
        seed=scene.seed,
    )
    root = ET.fromstring(build_robot_model_xml(empty))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(
        timestep=str(PHYSICS_DT),
        integrator="implicitfast",
        solver="Newton",
        iterations="80",
        tolerance="1e-6",
        cone="elliptic",
    )
    world = root.find("worldbody")
    for i, g in enumerate(scene.table["fixtures"]):
        f = copy.deepcopy(g)
        f["xyz"][2] += TABLE_TOP_Z
        _geom(world, f, "fixture_" + (g.get("name") or str(i)))
    for spec, pose in scene.parts:
        body = ET.SubElement(
            world,
            "body",
            name="object_" + spec["id"],
            pos=_str([*pose["xy"], TABLE_TOP_Z + pose.get("z", 0)]),
            euler=_str([0, 0, pose["yaw"]]),
        )
        ET.SubElement(body, "freejoint", name="free_" + spec["id"])
        for i, g in enumerate(spec["geoms"]):
            _geom(body, g, f'object_{spec["id"]}_{i}', mass=0.035 if i == 0 else 0.001)
    # Tight contacts apply to fingers too; retain the shared Panda geometry.
    for g in root.iter("geom"):
        if g.get("name", "").startswith(
            ("robot0_", "gripper0_")
        ) and "collision" in g.get("name", ""):
            g.attrib.update(solref=".004 1", solimp=".98 .995 .0001")
        if g.get("name") == "table_collision":
            g.attrib.update(
                solref=".010 1", solimp=".95 .99 .001", condim="6", margin=".0001"
            )
        if "finger" in g.get("name", ""):
            g.attrib.update(
                friction="1.4 .005 .0001",
                solref=".004 1",
                solimp=".98 .995 .0001",
                condim="4",
                priority="2",
            )
    for a in root.find("actuator"):
        if "gripper" in a.get("name", ""):
            a.attrib.update(forcelimited="true", forcerange="-8 8")
    # The Panda hand has one coupled opening. These imported slide coordinates
    # have opposite signs, so the gear relation is q1 + q2 = 0. Payloads keep
    # ordinary free joints and are supported exclusively through contact.
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality,
        "joint",
        name="panda_finger_gear",
        joint1="gripper0_right_finger_joint1",
        joint2="gripper0_right_finger_joint2",
        polycoef="0 -1 0 0 0",
        solref=".005 1",
        solimp=".95 .99 .001",
    )
    return ET.tostring(root, encoding="unicode")
