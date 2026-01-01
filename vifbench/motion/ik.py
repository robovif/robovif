"""Deterministic, arm-only mink IK on the environment's MuJoCo model.

No live state is modified. In particular, scene free joints are constrained
to remain fixed in the QP: an object cannot move aside to satisfy IK.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


PANDA_VELOCITY = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
PANDA_ACCELERATION = np.array([15., 7.5, 10., 12.5, 15., 20., 20.])
NATURAL_READY = np.array([-1.36, .94, 1.08, -2.52, -1.53, 2.35, 1.77])
SELF_CLEARANCE = .0005
POSITIVE_PADDING_TOLERANCE = 1e-6


def _collision_avoidance_limit(model: Any, geom_pairs: Any, **kwargs: Any) -> Any:
    """Keep Mink's point Jacobians consistent with MuJoCo's type ordering.

    Mink 0.0.5 normalises public pair IDs numerically, but assumes the native
    closest-point segment follows that argument order. Query canonical types
    internally and return a Contact with matching body IDs. Pair keys remain
    unchanged for exclusions, scalar clearance and runtime validation.
    """
    import mink
    from mink.limits.collision_avoidance_limit import Contact

    class SignedContact(Contact):
        @property
        def normal(self) -> np.ndarray:
            # For penetration, surface witnesses point opposite the signed
            # distance normal. Keep their body assignments and reverse only
            # the direction used in the distance Jacobian.
            return -super().normal if self.dist < 0. else super().normal

    class CanonicalCollisionAvoidanceLimit(mink.CollisionAvoidanceLimit):
        def _compute_contact_with_minimum_distance(self, data: Any, first: int, second: int) -> Any:
            ordered = sorted((int(first), int(second)),
                             key=lambda geom: (int(self.model.geom_type[geom]), geom))
            contact = super()._compute_contact_with_minimum_distance(data, *ordered)
            if contact.dist < 0.:
                return SignedContact(contact.dist, contact.fromto, contact.geom1,
                                     contact.geom2, contact.distmax)
            return contact

        if _mink_collision_limit_is_pinned():
            def compute_qp_inequalities(self, configuration: Any, dt: float) -> Any:
                """Mink 0.0.5's loop with the same arithmetic and less per-pair overhead.

                Most pairs are beyond the detection distance. For those, the
                canonical order is looked up once and no Contact object is
                built; an active pair gets exactly the Contact and Jacobian row
                the inherited loop would build.
                """
                import mujoco
                from mink.limits.collision_avoidance_limit import compute_contact_normal_jacobian
                from mink.limits.limit import Constraint
                if ("_compute_contact_with_minimum_distance" in self.__dict__
                        or type(self)._compute_contact_with_minimum_distance
                        is not CanonicalCollisionAvoidanceLimit._compute_contact_with_minimum_distance):
                    return super().compute_qp_inequalities(configuration, dt)
                # Callers may swap geom_id_pairs (pour_manner), so the order is
                # cached per pair, never per list, and per model.
                if self.__dict__.get("_canonical_model") is not self.model:
                    self._canonical_model = self.model
                    self._canonical_pair_order = {}
                canonical = self._canonical_pair_order
                order = []
                for first, second in self.geom_id_pairs:
                    pair = (int(first), int(second))
                    ordered = canonical.get(pair)
                    if ordered is None:
                        ordered = canonical[pair] = tuple(sorted(pair,
                            key=lambda geom: (int(self.model.geom_type[geom]), geom)))
                    order.append(ordered)
                upper_bound = np.full((self.max_num_contacts,), np.inf)
                coefficient_matrix = np.zeros((self.max_num_contacts, self.model.nv))
                for idx, (geom1, geom2) in enumerate(order):
                    data = configuration.data
                    distmax = self.collision_detection_distance
                    fromto = np.empty(6)
                    dist = mujoco.mj_geomDistance(self.model, data, geom1, geom2, distmax, fromto)
                    if dist == distmax and not fromto.any():
                        continue
                    contact = (SignedContact if dist < 0. else Contact)(dist, fromto, geom1, geom2, distmax)
                    hi_bound_dist = contact.dist
                    if hi_bound_dist > self.minimum_distance_from_collisions:
                        distance = hi_bound_dist - self.minimum_distance_from_collisions
                        upper_bound[idx] = (self.gain * distance / dt) + self.bound_relaxation
                    else:
                        upper_bound[idx] = self.bound_relaxation
                    coefficient_matrix[idx] = -compute_contact_normal_jacobian(self.model, data, contact)
                return Constraint(G=coefficient_matrix, h=upper_bound)

    return CanonicalCollisionAvoidanceLimit(model, geom_pairs, **kwargs)


_MINK_COLLISION_LIMIT_SHA256 = "a552e992bb9602aace7005b8cae94773f848b9cccc47811bad7175c7ed016fcd"
_MINK_PINNED = None


def _mink_collision_limit_is_pinned() -> bool:
    """The inlined loop copies mink 0.0.5; use it only with that exact source."""
    global _MINK_PINNED
    if _MINK_PINNED is None:
        import hashlib
        import mink.limits.collision_avoidance_limit as module
        with open(module.__file__, "rb") as handle:
            _MINK_PINNED = hashlib.sha256(handle.read()).hexdigest() == _MINK_COLLISION_LIMIT_SHA256
    return _MINK_PINNED


class _DisplacementCollisionLimit:
    """Adapt mink 0.0.5 collision bounds to build_ik's displacement QP.

    That release returns G*v <= gain*gap/dt for collision avoidance, while
    its objective, ConfigurationLimit and VelocityLimit optimise dq = v*dt.
    Multiplying the collision bound by dt gives G*dq <= gain*gap.
    """
    def __init__(self, limit: Any):
        self.limit = limit

    def compute_qp_inequalities(self, configuration: Any, dt: float) -> Any:
        import mink
        limits = self.limit if isinstance(self.limit, list) else [self.limit]
        results = [limit.compute_qp_inequalities(configuration, dt) for limit in limits]
        results = [result for result in results if result.G is not None]
        if not results:
            return mink.Constraint()
        return mink.Constraint(G=np.vstack([result.G for result in results]),
                               h=np.concatenate([result.h * dt for result in results]))


class IKError(RuntimeError):
    """No valid pose was found; callers must stop or explicitly replan."""


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray
    position_error: float
    rotation_error: float
    iterations: int
    posture_step_norm: float | None = None


class IKSolver:
    def __init__(self, env: Any, *, margin: float = .01):
        import mink
        import mujoco

        self.env = env
        self.model, _, self.qpos_ids, self.dof_ids, self.ranges, self.site_id = env._arm_kinematics()
        self.margin = float(margin)
        declared = getattr(env,"_motion_ready_arm_q",None)
        self._declared_ready_arm_q = None
        if declared is not None:
            reference=np.asarray(declared,dtype=float)
            if (reference.shape!=(7,) or not np.isfinite(reference).all()
                    or np.any(reference<self.ranges[:,0]+.006)
                    or np.any(reference>self.ranges[:,1]-.006)):
                raise ValueError("declared natural ready needs seven finite joints inside the IK limit buffer")
            self._declared_ready_arm_q=reference.copy()
            self._declared_ready_arm_q.setflags(write=False)
        self.data = mujoco.MjData(self.model)
        self.site_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, self.site_id)
        if len(self.qpos_ids) != 7 or not self.site_name:
            raise ValueError("shared motion solver requires a named Panda tool site and seven arm joints")
        self.joint_ids = np.array([int(self.model.dof_jntid[i]) for i in self.dof_ids])
        self.configuration = mink.Configuration(self.model)
        self.frame = mink.FrameTask(self.site_name, "site", position_cost=30., orientation_cost=1., lm_damping=1e-4)
        cost = np.zeros(self.model.nv)
        cost[self.dof_ids] = .002
        self.posture = mink.PostureTask(self.model, cost=cost)
        self.configuration_limit = mink.ConfigurationLimit(self.model, min_distance_from_limits=.005)
        # A spring button may already be at its physical stop. Only the arm
        # is an optimisation variable; its limits must not force scene joints
        # away from their stops (or conflict with freezing those joints).
        self.configuration_limit.indices = self.dof_ids.copy()
        self.configuration_limit.projection_matrix = np.eye(self.model.nv)[self.dof_ids]
        self.velocity_limit = mink.VelocityLimit(self.model, {
            self.model.joint(int(j)).name: float(v) for j, v in zip(self.joint_ids, PANDA_VELOCITY)
        })
        self.arm_geoms, self.scene_geoms = self._collision_groups()
        self.payloads = ()
        self.payload_geoms: set[int] = set()
        self._payload_caps_cache: dict[tuple[tuple[int, ...], float], dict[tuple[int, int], float]] = {}
        self._runtime_payload_roots: set[int] = set()
        self._self_limit = None
        self._pair_cache: dict[tuple[tuple[int, ...], bool], tuple[list[tuple[int, int]], Any]] = {}
        self._policy_cache = {}
        self._mesh_sphere_cache = None
        self._current_sphere_radii()

    def current_q(self) -> np.ndarray:
        return np.asarray(self.env._backend.sim.data.qpos)[self.qpos_ids].copy()

    def _live_qpos(self) -> np.ndarray:
        return np.asarray(self.env._backend.sim.data.qpos, dtype=float).copy()

    def _collision_groups(self) -> tuple[list[int], list[int]]:
        root = int(self.model.jnt_bodyid[self.joint_ids[0]])
        descendants = {root}
        for body in range(root + 1, self.model.nbody):
            if int(self.model.body_parentid[body]) in descendants:
                descendants.add(body)
        arm, scene = [], []
        for geom in range(self.model.ngeom):
            if not (self.model.geom_contype[geom] or self.model.geom_conaffinity[geom]):
                continue
            (arm if int(self.model.geom_bodyid[geom]) in descendants else scene).append(geom)
        # The fixed robot base/mount is robot geometry even though it has no
        # optimised DOF. Keep it in self avoidance instead of losing it when
        # public contact IK deliberately omits scene obstacles.
        owned_names = set()
        robots = getattr(self.env._backend, "robots", ())
        if robots:
            robot_model = getattr(robots[0], "robot_model", None)
            # Installed robosuite exposes the attached mount as ``base``;
            # other versions use ``mount``. Neither name need share Panda's
            # prefix (for example fixed_mount0_*).
            for component in (robot_model, getattr(robot_model, "base", None),
                              getattr(robot_model, "mount", None)):
                owned_names.update(getattr(component, "contact_geoms", ()))
        joint_name = self.model.joint(int(self.joint_ids[0])).name or ""
        prefix = joint_name.rsplit("joint", 1)[0] if "joint" in joint_name else ""
        self.self_geoms = sorted(set(arm) | {g for g in scene
            if (self.model.geom(g).name in owned_names
                or (prefix and (self.model.geom(g).name or "").startswith(prefix)))})
        return arm, scene

    def geom_ids(self, values: Sequence[str | int]) -> tuple[int, ...]:
        import mujoco
        ids = []
        for value in values:
            geom = int(value) if isinstance(value, (int, np.integer)) else mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, str(value))
            if geom < 0 or geom >= self.model.ngeom:
                raise ValueError(f"unknown collision geometry {value!r}")
            if geom in self.self_geoms:
                raise ValueError("contact exclusions must name scene geometry, not robot geometry")
            ids.append(geom)
        return tuple(sorted(set(ids)))

    def _intended_contact_pairs(self, excluded: Sequence[int], contact: bool) -> set[tuple[int, int]]:
        """Only selected moving objects against declared fingertips qualify.

        A spring toy can yield under a press; predicting it as frozen would
        reject the very motion that loads its slide. Fixed table geometry,
        other objects, and other arm links never receive this allowance.
        Actual physics penetration is still validated without exemptions.
        """
        if not contact:
            return set()
        fingertips = set(getattr(self.env._backend, "vif_fingertip_geom_ids", ())) & set(self.arm_geoms)
        movable = []
        for geom in excluded:
            if geom not in self.scene_geoms:
                continue
            body = int(self.model.geom_bodyid[geom])
            while body:
                if self.model.body_jntnum[body] > 0:
                    movable.append(geom)
                    break
                body = int(self.model.body_parentid[body])
        return {(min(a, b), max(a, b)) for a in fingertips for b in movable}

    def _filtered_self_limit(self) -> Any:
        import mink
        if self._self_limit is None:
            limit = _collision_avoidance_limit(self.model, [(self.arm_geoms, self.self_geoms)],
                minimum_distance_from_collisions=SELF_CLEARANCE, collision_detection_distance=.025)
            # Panda's opposing fingers intentionally meet when closed. Keep
            # precisely this same filter for planning and public posture IK.
            fingers = {g for g in self.arm_geoms if "finger" in (self.model.geom(g).name or "")}
            limit.geom_id_pairs = sorted({(int(a), int(b)) for a, b in limit.geom_id_pairs
                                         if not (a in fingers and b in fingers)})
            limit.max_num_contacts = len(limit.geom_id_pairs)
            self._self_limit = limit
        return self._self_limit

    def collision_pairs(self, exclude_geoms: Sequence[str | int] = (), *, contact: bool = False) -> tuple[list[tuple[int, int]], Any]:
        import mink
        excluded = self.geom_ids(exclude_geoms)
        key = (excluded, bool(contact))
        if key not in self._pair_cache:
            scene = [g for g in self.scene_geoms if g not in excluded and g not in self.self_geoms
                     and g not in self.payload_geoms]
            self_limit = self._filtered_self_limit()
            scene_limit = _collision_avoidance_limit(self.model,
                [(self.arm_geoms, scene)] if scene and self.arm_geoms else [],
                minimum_distance_from_collisions=self.margin, collision_detection_distance=self.margin + .025)
            selected = [g for g in excluded if g in self.scene_geoms and g not in self.payload_geoms]
            target_limit = _collision_avoidance_limit(self.model,
                [(self.arm_geoms, selected)] if selected else [],
                minimum_distance_from_collisions=-.001, collision_detection_distance=.015)
            intended = self._intended_contact_pairs(excluded, contact)
            target_limit.geom_id_pairs = [(a, b) for a, b in target_limit.geom_id_pairs
                                         if (min(a, b), max(a, b)) not in intended]
            target_limit.max_num_contacts = len(target_limit.geom_id_pairs)
            pairs = sorted(set(self_limit.geom_id_pairs) | set(scene_limit.geom_id_pairs) | set(target_limit.geom_id_pairs))
            self._pair_cache[key] = (pairs, _DisplacementCollisionLimit([self_limit, scene_limit, target_limit]))
        return self._pair_cache[key]

    def set_payloads(self, payloads: Sequence[Any]) -> None:
        """Install measured cargo prediction on this scratch planner only."""
        if any(payload.model_identity != id(self.model) for payload in payloads):
            raise ValueError("payload snapshot belongs to another MuJoCo model")
        self.payloads = tuple(payloads)
        self.payload_geoms = {g for payload in self.payloads for g in payload.geom_ids}
        self._pair_cache.clear()
        self._payload_caps_cache.clear()
        self._policy_cache.clear()

    def _payload_pair_caps(self, selected: set[int], scene_cap: float) -> dict[tuple[int, int], float]:
        # Do not use Mink's adjacency filter here: a free cargo body is a
        # child of world, and that filter can remove its table/world pairs.
        key = (tuple(sorted(selected)), scene_cap)
        if key in self._payload_caps_cache:
            return self._payload_caps_cache[key]
        caps = {}
        fingertips = set(getattr(self.env._backend, "vif_fingertip_geom_ids", ()))
        arm = set(self.arm_geoms)
        others = set(self.arm_geoms) | set(self.scene_geoms)
        for cargo in self.payload_geoms:
            for other in others:
                if other in self.payload_geoms or other in fingertips:
                    continue
                if not ((self.model.geom_contype[cargo] & self.model.geom_conaffinity[other])
                        or (self.model.geom_contype[other] & self.model.geom_conaffinity[cargo])):
                    continue
                pair = (min(cargo, other), max(cargo, other))
                caps[pair] = (SELF_CLEARANCE if other in arm else
                              -.001 if other in selected else scene_cap)
        self._payload_caps_cache[key] = caps
        return caps

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import mujoco
        self.data.qpos[:] = self._live_qpos()
        self.data.qpos[self.qpos_ids] = np.asarray(q)
        live = self.env._backend.sim.data
        self.data.mocap_pos[:] = live.mocap_pos
        self.data.mocap_quat[:] = live.mocap_quat
        mujoco.mj_kinematics(self.model, self.data)
        if self.payloads:
            from scipy.spatial.transform import Rotation
            tool_position = self.data.site_xpos[self.site_id].copy()
            tool_rotation = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
            for payload in self.payloads:
                address = payload.qpos_address
                self.data.qpos[address:address + 3] = tool_position + tool_rotation @ payload.tool_to_body_position
                quat_xyzw = Rotation.from_matrix(tool_rotation @ payload.tool_to_body_rotation).as_quat()
                self.data.qpos[address + 3:address + 7] = quat_xyzw[[3, 0, 1, 2]]
                # Measured compliant-jaw angles affect scratch prediction only.
                # Live springs and actual-contact guards remain in the plant.
                if payload.passive_qpos_ids:
                    self.data.qpos[list(payload.passive_qpos_ids)] = payload.passive_qpos
            mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site_id].copy(), self.data.site_xmat[self.site_id].reshape(3, 3).copy()

    def clearance(self, q: np.ndarray, exclude_geoms: Sequence[str | int] = (), *, margin: float | None = None,
                  contact: bool = False,
                  minimum_distances: dict[tuple[int, int], float] | None = None) -> tuple[bool, float, tuple[int, int] | None]:
        """Check static geometry with explicitly scoped moving-contact policy."""
        import mujoco
        self.forward(q)
        caps,pairs,nominal_caps = self._collision_policy(exclude_geoms,contact=contact,margin=margin)
        if minimum_distances:
            for pair, floor in minimum_distances.items():
                # This scalar query accepts only positive padding floors.
                # solve additionally certifies them against the live start;
                # path checking owns progression/recovery across policies.
                cap = caps.get(pair)
                if not np.isfinite(floor) or floor <= 0. or (cap is not None and cap > 0. and floor > cap):
                    raise ValueError("clearance floors must be finite positive planning margins")
        if not len(pairs):return True,float('inf'),None
        effective=(np.array([min(cap,minimum_distances.get(pair,cap)) for pair,cap in caps.items()])
                   if minimum_distances else nominal_caps)
        cutoffs=np.maximum(.002,effective+.001)
        # A sphere separation above the native cutoff proves the scalar query
        # would be truncated there. Derive radii from CURRENT dimensions and
        # vertices: compiled rbound may be stale after a model edit.
        positions=self.data.geom_xpos[pairs]
        radii=self._current_sphere_radii()[pairs]
        kinds=self.model.geom_type[pairs]
        if not np.isfinite(positions).all() or np.isnan(radii).any():
            raise ValueError('nonfinite collision geometry')
        centres=np.linalg.norm(positions[:,1]-positions[:,0],axis=1)
        if not np.isfinite(centres).all():raise ValueError('nonfinite collision separation')
        reserve=128*np.finfo(float).eps*np.maximum(1.,centres+radii.sum(axis=1))
        sphere_gap=centres-radii.sum(axis=1)-reserve
        bounded=np.all((kinds>=2)&(kinds<=7),axis=1)&np.all(np.isfinite(radii)&(radii>0),axis=1)
        near=~bounded|(sphere_gap<cutoffs)
        distances=cutoffs.copy()
        from .contact_depth import certified_geom_distance
        for row in np.flatnonzero(near):
            a,b=map(int,pairs[row]);pair_cap=float(effective[row])
            distance=certified_geom_distance(self.model,self.data,a,b,float(cutoffs[row]))
            distances[row]=distance
            # Match the existing one-micrometre start-gap/monotonicity policy.
            # Intentional negative caps and all actual-contact caps retain1nm.
            tolerance = (1e-9 if pair_cap < 0. else POSITIVE_PADDING_TOLERANCE
                         if minimum_distances and (a, b) in minimum_distances else 1e-5)
            if (minimum_distances and (a, b) in minimum_distances and pair_cap > 0.
                    and distance <= 0.):
                # Numerical padding tolerance may not turn a separated-start
                # allowance into an unintended geometric contact/penetration.
                return False, distance, (a, b)
            if distance < pair_cap - tolerance:
                return False, distance, (a, b)
        closest=int(np.argmin(distances))
        return True,float(distances[closest]),tuple(map(int,pairs[closest]))

    def _current_sphere_radii(self):
        """Enclose current collidable convex geometry; do not trust rbound."""
        model=self.model;kinds=np.asarray(model.geom_type);sizes=np.asarray(model.geom_size)
        radii=np.full(model.ngeom,np.inf)
        for kind in (2,3,4,5,6):
            selected=kinds==kind;s=sizes[selected]
            active=s[:,:1] if kind==2 else s[:,:2] if kind in (3,5) else s
            if not np.isfinite(active).all() or np.any(active<0):raise ValueError('invalid primitive dimensions')
            if kind==2:radii[selected]=s[:,0]
            elif kind==3:radii[selected]=s[:,0]+s[:,1]
            elif kind==4:radii[selected]=np.max(s,axis=1)
            elif kind==5:radii[selected]=np.linalg.norm(s[:,:2],axis=1)
            else:radii[selected]=np.linalg.norm(s,axis=1)
        collidable=np.asarray(sorted(set(self.arm_geoms)|set(self.scene_geoms)),int)
        mesh_geoms=collidable[kinds[collidable]==7]
        meshes=np.unique(model.geom_dataid[mesh_geoms])
        if np.any(meshes<0) or np.any(meshes>=model.nmesh):raise ValueError('invalid compiled mesh identity')
        topology=tuple((int(i),int(model.mesh_vertadr[i]),int(model.mesh_vertnum[i])) for i in meshes)
        cached=self._mesh_sphere_cache
        if cached is not None and topology!=cached[0]:
            raise ValueError('collision mesh topology changed; recompile the model and inverse')
        if cached is None:
            if any(start<0 or count<1 or start+count>len(model.mesh_vert) for _,start,count in topology):
                raise ValueError('invalid compiled mesh vertices')
            indices=np.concatenate([np.arange(start,start+count) for _,start,count in topology]) if topology else np.empty(0,int)
            cached=(topology,indices,None,None)
        vertices=np.asarray(model.mesh_vert[cached[1]],dtype=np.float64)
        if cached[2] is not None and not np.array_equal(vertices,cached[2]):
            raise ValueError('collision mesh vertices changed; recompile the model and inverse')
        if cached[2] is None:
            if not np.isfinite(vertices).all():raise ValueError('nonfinite mesh vertices')
            bounds={};offset=0
            for mesh,_,count in topology:
                bounds[mesh]=float(np.max(np.linalg.norm(vertices[offset:offset+count],axis=1)));offset+=count
            cached=(topology,cached[1],vertices.copy(),bounds)
        self._mesh_sphere_cache=cached
        radii[mesh_geoms]=[cached[3][int(model.geom_dataid[g])] for g in mesh_geoms]
        return radii

    def collision_pair_caps(self, exclude_geoms: Sequence[str | int] = (), *, contact: bool = False,
                            margin: float | None = None) -> dict[tuple[int, int], float]:
        return self._collision_policy(exclude_geoms,contact=contact,margin=margin)[0].copy()

    def _collision_policy(self,exclude_geoms=(),*,contact=False,margin=None):
        excluded=self.geom_ids(exclude_geoms)
        scene_cap=self.margin if margin is None else float(margin)
        if not np.isfinite(scene_cap):raise ValueError('collision margin must be finite')
        key=(excluded,bool(contact),scene_cap)
        if key in self._policy_cache:return self._policy_cache[key]
        pairs, _ = self.collision_pairs(excluded, contact=contact)
        selected = set(excluded)
        owned = set(self.self_geoms)
        caps = {pair: (SELF_CLEARANCE if all(g in owned for g in pair) else
                       -.001 if any(g in selected for g in pair) else scene_cap) for pair in pairs}
        caps.update(self._payload_pair_caps(selected, scene_cap))
        pair_array=np.array(tuple(caps),dtype=int).reshape(-1,2)
        cap_array=np.array(tuple(caps.values()),dtype=float)
        pair_array.flags.writeable=False;cap_array.flags.writeable=False
        self._policy_cache[key]=(caps,pair_array,cap_array)
        return self._policy_cache[key]

    def initial_buffer_gaps(self, q: np.ndarray, exclusions: Sequence[str | int], *, contact: bool = False) -> dict[tuple[int, int], tuple[float, float]]:
        import mujoco
        self.forward(q)
        gaps = {}
        for pair, cap in self.collision_pair_caps(exclusions, contact=contact).items():
            if cap <= 0.:
                continue
            from .contact_depth import certified_geom_distance
            distance = certified_geom_distance(self.model,self.data,*pair,cap+.001)
            if 1e-9 < distance < cap - 1e-5:
                gaps[pair] = (distance, cap)
        return gaps

    def self_clearance(self, q: np.ndarray) -> tuple[bool, float, tuple[int, int] | None]:
        """The same filtered arm/self margin, without any scene constraints."""
        import mujoco
        self.forward(q)
        self._current_sphere_radii()
        closest, closest_pair = float("inf"), None
        for pair in self._filtered_self_limit().geom_id_pairs:
            from .contact_depth import certified_geom_distance
            distance = certified_geom_distance(self.model,self.data,*pair,SELF_CLEARANCE+.001)
            if distance < closest:
                closest, closest_pair = distance, pair
            if distance < SELF_CLEARANCE - 1e-5:
                return False, distance, pair
        return True, closest, closest_pair

    def tool_velocity(self, q: np.ndarray, joint_velocity: np.ndarray) -> np.ndarray:
        """Scratch-model tool translation derivative for an arm tangent."""
        return self.tool_jacobian(q)[:3] @ np.asarray(joint_velocity)

    def tool_jacobian(self, q: np.ndarray) -> np.ndarray:
        """World-frame six-dimensional arm/tool Jacobian on scratch data."""
        import mujoco
        self.forward(q)
        mujoco.mj_comPos(self.model, self.data)
        position_jacobian = np.zeros((3, self.model.nv))
        rotation_jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, position_jacobian, rotation_jacobian, self.site_id)
        return np.vstack((position_jacobian[:, self.dof_ids], rotation_jacobian[:, self.dof_ids]))

    def geom_distance(self, q: np.ndarray, pair: tuple[int, int]) -> float:
        """Native signed distance at a scratch arm configuration."""
        import mujoco
        self.forward(q)
        from .contact_depth import certified_geom_distance
        return certified_geom_distance(self.model,self.data,*pair,max(.025,self.margin+.001))

    def payload_motion(self, before: np.ndarray, after: np.ndarray) -> float:
        """Conservative cargo surface displacement for collision subdivision."""
        if not self.payload_geoms:
            return 0.
        from scipy.spatial.transform import Rotation
        ids = sorted(self.payload_geoms)
        self.forward(before)
        positions = self.data.geom_xpos[ids].copy()
        rotations = self.data.geom_xmat[ids].reshape(-1, 3, 3).copy()
        self.forward(after)
        displacement = np.linalg.norm(self.data.geom_xpos[ids] - positions, axis=1)
        angles = Rotation.from_matrix(self.data.geom_xmat[ids].reshape(-1, 3, 3)
                                      @ rotations.transpose(0, 2, 1)).magnitude()
        radii=self._current_sphere_radii()[ids]
        if not np.isfinite(radii).all():raise ValueError('unsupported or nonfinite payload sweep geometry')
        return float(np.max(displacement + radii * angles))

    def runtime_metrics(self, before: np.ndarray | None = None) -> dict[str, Any]:
        """Observe actual physics contacts, without changing simulator state.

        This helper is also safe to call from public dynamics. Scene-scene
        resting contacts and robot self contacts do not count as tool/scene
        penetration; all moving arm links and gripper fingers do count.
        """
        live = self.env._backend.sim.data
        live = getattr(live, "_data", live)
        arm, owned = set(self.arm_geoms), set(self.self_geoms)
        scene = set(self.scene_geoms) - owned
        penetration = 0.
        self_penetration = 0.
        payload_penetration = 0.
        deepest_pair = None
        deepest_payload_pair = None
        checked_pairs = set(self.collision_pairs()[0])
        from .payload import grasped_free_bodies
        # Once physically observed, cargo remains monitored for this model's
        # lifetime, including release/impact ticks. Keep this observation
        # history independent of scratch planning calls and snapshots.
        self._runtime_payload_roots.update(grasped_free_bodies(self.env).values())
        held_roots = self._runtime_payload_roots
        actual_payload_roots = {g: int(self.model.body_weldid[int(self.model.geom_bodyid[g])])
            for g in range(self.model.ngeom)
            if int(self.model.body_weldid[int(self.model.geom_bodyid[g])]) in held_roots}
        fingertips = set(getattr(self.env._backend, "vif_fingertip_geom_ids", ()))
        for contact in live.contact[:live.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            if ((a in actual_payload_roots or b in actual_payload_roots)
                    and actual_payload_roots.get(a) != actual_payload_roots.get(b)
                    and a not in fingertips and b not in fingertips):
                depth = max(0., -float(contact.dist))
                if depth > payload_penetration:
                    payload_penetration, deepest_payload_pair = depth, (a, b)
            if a in owned and b in owned and (min(a, b), max(a, b)) in checked_pairs:
                self_penetration = max(self_penetration, max(0., -float(contact.dist)))
            if not ((a in arm and b in scene) or (b in arm and a in scene)):
                continue
            depth = max(0., -float(contact.dist))
            if depth > penetration:
                penetration, deepest_pair = depth, (a, b)
        position = np.asarray(self.env._eef_pos(), dtype=float)
        return {"tool_step_m": 0. if before is None else float(np.linalg.norm(position - before)),
                "arm_scene_penetration_m": penetration,
                "arm_self_penetration_m": self_penetration,
                "payload_scene_penetration_m": payload_penetration,
                "deepest_payload_contact_pair": deepest_payload_pair,
                "deepest_contact_pair": deepest_pair,
                "joint_velocity": np.asarray(live.qvel)[self.dof_ids].copy()}

    def solve(self, position: np.ndarray, rotation: np.ndarray | None = None,
              seed: np.ndarray | None = None, *, exclude_geoms: Sequence[str | int] = (),
              contact: bool = False, iterations: int = 100,
              position_tolerance: float = .001, rotation_tolerance: float = .015,
              collision: bool = True, self_collision: bool = False,
              minimum_distances: dict[tuple[int, int], float] | None = None,
              converged_posture: bool = False, joint_tolerance: float = 2e-5) -> IKResult:
        import mink
        from scipy.spatial.transform import Rotation

        if not (np.isfinite(position_tolerance) and position_tolerance > 0.
                and np.isfinite(rotation_tolerance) and rotation_tolerance > 0.):
            raise ValueError("IK tolerances must be finite and positive")
        if minimum_distances:
            if not collision:
                raise ValueError("initial clearance floors require full collision validation")
            import mujoco
            caps = self.collision_pair_caps(exclude_geoms, contact=contact)
            self.forward(self.current_q())
            for pair, floor in minimum_distances.items():
                cap = caps.get(pair)
                if cap is None or cap <= 0. or not np.isfinite(floor) or not 0. < floor <= cap:
                    raise ValueError("initial clearance floors must name positive, active planning margins")
                from .contact_depth import certified_geom_distance
                initial = certified_geom_distance(self.model,self.data,*pair,cap+.001)
                if initial <= 0. or initial > cap + 1e-9 or floor < initial - POSITIVE_PADDING_TOLERANCE:
                    raise ValueError("initial clearance floor must preserve the actual separated starting gap")
        if converged_posture:
            if (not isinstance(iterations, (int, np.integer)) or iterations < 2
                    or not np.isfinite(joint_tolerance) or joint_tolerance <= 0.):
                raise ValueError("converged posture requires at least two iterations and a positive joint tolerance")
            if collision or minimum_distances:
                raise ValueError("public posture convergence uses self-only limits; validate scene clearance separately")
            self_collision = True
            joint_tolerance = min(joint_tolerance, 2e-5)
            # The public inverse uses one profile, independent of whether an
            # oracle calls this a transit or a final contact line.
            position_tolerance = min(position_tolerance, .00015)
            rotation_tolerance = min(rotation_tolerance, .003)
        # Precision contact keys need a smaller primary-task residual than a
        # transit. Increase that task's weight instead of accepting a biased
        # pose or removing the natural posture objective in the null space.
        self.frame.set_position_cost(30. * min(20., max(1., .001 / position_tolerance)))
        self.frame.set_orientation_cost(min(20., max(1., .015 / rotation_tolerance)))
        if converged_posture:
            self.frame.set_position_cost(200.)
            self.frame.set_orientation_cost(5.)
        position = np.asarray(position, dtype=float)
        seed = self.current_q() if seed is None else np.asarray(seed, dtype=float)
        if position.shape != (3,) or seed.shape != (7,) or not np.isfinite(position).all() or not np.isfinite(seed).all():
            raise ValueError("IK needs a finite xyz target and seven-joint seed")
        if rotation is None:
            rotation = self.forward(seed)[1]
        rotation = np.asarray(rotation, dtype=float)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < .99:
            raise ValueError("IK orientation must be a rotation matrix")
        full = self._live_qpos()
        full[self.qpos_ids] = np.clip(seed, self.ranges[:, 0] + .006, self.ranges[:, 1] - .006)
        self.configuration.data.mocap_pos[:] = self.env._backend.sim.data.mocap_pos
        self.configuration.data.mocap_quat[:] = self.env._backend.sim.data.mocap_quat
        self.configuration.update(full)
        ready = full.copy()
        ready[self.qpos_ids] = (np.clip(NATURAL_READY, self.ranges[:, 0] + .05, self.ranges[:, 1] - .05)
            if self._declared_ready_arm_q is None else self._declared_ready_arm_q)
        self.posture.set_target(ready)
        self.frame.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rotation), position))
        limits = [self.configuration_limit, self.velocity_limit]
        if collision:
            limits.append(self.collision_pairs(exclude_geoms, contact=contact)[1])
        elif self_collision:
            limits.append(_DisplacementCollisionLimit(self._filtered_self_limit()))
        pe = re = float("inf")
        stable_steps = 0
        posture_step = float("inf")
        for iteration in range(int(iterations) + 1):
            data = self.configuration.data
            pe = float(np.linalg.norm(position - data.site_xpos[self.site_id]))
            re = float(np.linalg.norm(Rotation.from_matrix(rotation @ data.site_xmat[self.site_id].reshape(3, 3).T).as_rotvec()))
            if pe <= position_tolerance and re <= rotation_tolerance:
                q = self.configuration.q[self.qpos_ids].copy()
                clear = (self.clearance(q, exclude_geoms, contact=contact,
                                       minimum_distances=minimum_distances)[0] if collision else
                         self.self_clearance(q)[0] if self_collision else True)
                if clear and not converged_posture:
                    return IKResult(q, pe, re, iteration)
            else:
                clear = False
            if iteration == iterations and not converged_posture:
                break
            # Quadprog reports ordinary infeasibility as None. Programming
            # failures in constraint construction or integration must propagate
            # rather than silently enabling another endpoint proposal.
            import qpsolvers
            problem = mink.build_ik(self.configuration, [self.frame, self.posture],
                dt=.05, damping=1e-7, limits=limits)
            ids = self.dof_ids
            G = problem.G[:, ids] if problem.G is not None else None
            h = problem.h
            if G is not None:
                active = np.linalg.norm(G, axis=1) > 1e-12
                if np.any((~active) & (h < -1e-8)):
                    raise IKError("collision constraint cannot be satisfied by the arm")
                G, h = G[active], h[active]
            dq = qpsolvers.solve_qp(problem.P[np.ix_(ids, ids)], problem.q[ids],
                G, h, solver="quadprog")
            if dq is None:
                raise IKError("mink arm QP is infeasible")
            posture_step = float(np.max(np.abs(dq)))
            stable_steps = stable_steps+1 if posture_step <= joint_tolerance else 0
            if converged_posture and clear and stable_steps >= 2:
                return IKResult(self.configuration.q[self.qpos_ids].copy(), pe, re, iteration, posture_step)
            if iteration == iterations:
                break
            velocity = np.zeros(self.model.nv)
            velocity[ids] = dq / .05
            self.configuration.integrate_inplace(velocity, .05)
        stationarity = f", posture step {posture_step:.6g} rad" if converged_posture else ""
        raise IKError(f"IK failed after {iterations} iterations: position error {pe:.6f} m, rotation error {re:.6f} rad{stationarity}")
