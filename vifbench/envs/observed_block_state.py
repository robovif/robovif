"""Read native BOX support geometry without changing poses or solver state.

Release projection selects a fixed semantic reference plane. Current support
is derived only from effective upward contacts, never from that projection.
"""
from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np

from vifbench.core.oracle import PhysicalActionIncompletableError
from .block_support_observation import (
    BoxObservation, TableObservation, ContactObservation, observe_block_support,
)
from .tabletop import (
    TABLE_SUPPORT_ID, DEFAULT_BLOCK_CONTACT_EPSILON,
    _convex_hull, _support_polygon_margin,
)


class NativeBlockObservation:
    """One immutable-in-use snapshot, with no target/product inputs."""

    def __init__(self, env, semantic_state, actual_by_id, *, held_obj,
                 position_tolerance, upright_tolerance, yaw_tolerance):
        import mujoco
        self.env = env
        self.actual = actual_by_id
        self.held = held_obj
        self.references = {str(b["id"]): b for b in semantic_state.get("block_states", [])}
        self.epsilon = DEFAULT_BLOCK_CONTACT_EPSILON
        self.vertical_tolerance = env._semantic_blocks._block_vertical_tolerance
        sim = env.sim
        model, data = getattr(sim.model, "_model", sim.model), getattr(sim.data, "_data", sim.data)
        self.boxes, self.pose_valid, self.orientation_valid, self.com_xy = {}, {}, {}, {}
        for name, reference in self.references.items():
            actual = actual_by_id.get(name)
            if actual is None:
                continue
            p, q = actual["pose"], reference["pose"]
            distance = float(np.linalg.norm(np.array([*p["xy"], p.get("z", 0.)])
                                           - np.array([*q["xy"], q.get("z", 0.)])))
            yaw = abs((float(p.get("yaw", 0.))-float(q.get("yaw", 0.))+math.pi)%(2*math.pi)-math.pi)
            upright = float(actual.get("upright_error_rad", 0.))
            self.orientation_valid[name] = math.isfinite(upright) and upright <= upright_tolerance
            valid = self.orientation_valid[name] and math.isfinite(distance) and distance <= position_tolerance and yaw <= yaw_tolerance
            self.pose_valid[name] = valid
            geoms = [int(g) for g, part in env._backend.vif_part_geom_ids.items()
                     if str(part) == name and (model.geom_contype[int(g)] or model.geom_conaffinity[int(g)])]
            if len(geoms) != 1 or int(model.geom_type[geoms[0]]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                continue
            geom = geoms[0]
            self.com_xy[name] = np.asarray(data.xipos[env._obj_body_ids[name]][:2], dtype=float).copy()
            self.boxes[name] = BoxObservation(
                id=name, geom_id=geom, center=data.geom_xpos[geom].copy(),
                rotation=data.geom_xmat[geom].reshape(3, 3).copy(), half_sizes=model.geom_size[geom].copy(),
                semantic_reference_top_z=float(reference["top_z"]),
                eligible=valid, valid=valid, held=name == held_obj,
            )
        table_geom = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_collision"))
        self.table = None
        if table_geom >= 0 and int(model.geom_type[table_geom]) == int(mujoco.mjtGeom.mjGEOM_BOX):
            rotation = data.geom_xmat[table_geom].reshape(3, 3).copy()
            size = model.geom_size[table_geom].copy()
            # The robot bench can extend beyond the family's allowed tabletop.
            # Preserve its declared workspace rather than silently enlarging it.
            workspace = np.asarray(env.scene.table.get("size", [.24, .20, .008])[:2], dtype=float)
            self.table = TableObservation(
                id=TABLE_SUPPORT_ID, geom_id=table_geom,
                center=data.geom_xpos[table_geom]+rotation[:, 2]*size[2], rotation=rotation,
                half_sizes_xy=np.minimum(size[:2], workspace), semantic_reference_top_z=0.,
            )
        self.contacts = []
        known = {box.geom_id for box in self.boxes.values()}
        if self.table is not None:
            known.add(self.table.geom_id)
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            if int(contact.geom1) not in known or int(contact.geom2) not in known:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            self.contacts.append(ContactObservation(
                geom1=int(contact.geom1), geom2=int(contact.geom2), point=contact.pos.copy(),
                normal_from_geom1_to_geom2=contact.frame[:3].copy(),
                distance=float(contact.dist), normal_force=float(force[0]),
            ))

    def support(self, name, *, release=False):
        child = self.boxes.get(name)
        if child is None:
            return {"scope": "none", "reason": "unsupported_collision_geometry", "supports": []}
        if release:
            # A held body has left its old reference pose; only its actual
            # orientation/geometry constrain selecting the new release plane.
            child = replace(child, eligible=self.orientation_valid[name], valid=self.orientation_valid[name])
        parents, table = list(self.boxes.values()), self.table
        if not release:
            # Current support cannot be established by projection. Limit the
            # expensive face calculations to actual native contact neighbors.
            neighbors = {contact.geom2 if contact.geom1 == child.geom_id else contact.geom1
                         for contact in self.contacts if child.geom_id in (contact.geom1, contact.geom2)}
            if not neighbors:
                return {"scope": "none", "reason": "no_native_contact", "supports": []}
            parents = [box for box in parents if box.geom_id in neighbors]
            table = table if table is not None and table.geom_id in neighbors else None
        return observe_block_support(child, parents, table, self.contacts,
                                     geometry_epsilon=self.epsilon, vertical_tolerance=self.vertical_tolerance)

    def release_context(self, name):
        observed = self.support(name, release=True)
        if observed["scope"] not in ("contact", "projection"):
            raise PhysicalActionIncompletableError(
                f"observed Block release support is unresolved: {name!r}, {observed.get('reason')}")
        pose = self.actual[name]["pose"]
        return {**copy.deepcopy(observed), "release_xy": list(pose["xy"]),
                "release_yaw": float(pose.get("yaw", 0.))}

    def support_context(self):
        result = {}
        for name in self.references:
            observation = self.support(name)
            actual = self.actual.get(name)
            result[name] = {
                "valid": bool(self.pose_valid.get(name)) and name != self.held,
                "xy": self.com_xy[name].tolist() if name in self.com_xy else [0., 0.],
                "supports": copy.deepcopy(observation["supports"]) if observation["scope"] == "contact" else [],
                "observation_scope": observation["scope"],
            }
        return result


def apply_observed_supports(block_states, contexts):
    """Derived contact payload; fixed references and historical events untouched."""
    states = copy.deepcopy(block_states)
    by_id = {str(b["id"]): b for b in states}
    cache = {}
    def stability(name, visiting=frozenset()):
        if name in cache:
            return cache[name]
        block, context = by_id[name], contexts.get(name, {})
        empty = {"support_set": [], "support_polygon": [], "support_margin": -math.inf, "stable": False}
        if (name in visiting or block.get("held") or block.get("toppled") or not context.get("valid")):
            return empty
        parents, points = [], []
        for support in context.get("supports", []):
            parent = support["parent_id"]
            if parent != TABLE_SUPPORT_ID:
                if parent not in by_id or not stability(parent, visiting | {name})["stable"]:
                    continue
                parents.append(parent)
            points.extend(tuple(point) for point in support.get("contact_points_xy", []))
        polygon = _convex_hull(points)
        margin = float(_support_polygon_margin(np.asarray(context["xy"]), polygon))
        stable = margin >= -DEFAULT_BLOCK_CONTACT_EPSILON
        value = {"support_set": sorted(parents) if stable else [],
                 "observed_contact_candidates": sorted(parents),
                 "support_polygon": [list(p) for p in polygon],
                 "support_margin": margin, "stable": stable}
        cache[name] = value
        return value
    for block in states:
        block.update(stability(str(block["id"])))
    by_child = {str(b["id"]): list(b["support_set"]) for b in states
                if b["stable"] and b["support_set"] and not b.get("held") and not b.get("toppled")}
    return states, {"by_child": by_child, "rests_on": [{"child": name, "parents": parents}
                                                      for name, parents in sorted(by_child.items())]}
