"""Shared-planner adapter for dynamic tea and a sparse posture objective.

Granules remain native free bodies and keep every runtime contact check. They
are excluded as frozen world obstacles during rigid-pot path planning.
"""
import importlib.metadata
import numpy as np
import mink
from mink.tasks import Objective
from vifbench.motion import IKSolver
from vifbench.motion.ik import POSITIVE_PADDING_TOLERANCE,PANDA_ACCELERATION


class SparsePostureTask(mink.PostureTask):
    """Exact mink 0.0.5 identity-Jacobian objective without dense cubic work.

    The shared IK still solves its same seven-variable QP. This removes two
    dense matrix products over the many frozen particle coordinates only.
    """
    def compute_qp_objective(self,configuration):
        error=self.compute_error(configuration)
        weighted_error=self.cost*(-self.gain*error)
        diagonal=self.cost*self.cost
        c=weighted_error*self.cost
        if self._v_ids is not None:
            diagonal=diagonal.copy();diagonal[self._v_ids]=0.
            c[self._v_ids]=0.
        mu=(self.lm_damping*weighted_error)@weighted_error
        return Objective(np.diag(diagonal)+mu*np.eye(configuration.model.nv),c)


class PourIK(IKSolver):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._broad_radii=np.maximum(self.model.geom_rbound,
            np.linalg.norm(self.model.geom_aabb[:,:3],axis=1)+np.linalg.norm(self.model.geom_aabb[:,3:],axis=1))
        if importlib.metadata.version('mink')=='0.0.5':
            previous=self.posture
            self.posture=SparsePostureTask(self.model,cost=previous.cost.copy(),
                                          gain=previous.gain,lm_damping=previous.lm_damping)

    def _collision_groups(self):
        arm,scene=super()._collision_groups()
        material={g for g in range(self.model.ngeom) if (self.model.geom(g).name or '').startswith('bead')}
        return arm,[g for g in scene if g not in material]

    def _screen_limit(self,leaf):
        if getattr(leaf,'_pour_pair_screened',False):return
        original=leaf.compute_qp_inequalities;cached=[None,None]
        def inequalities(configuration,dt):
            full=leaf.geom_id_pairs;maximum=leaf.max_num_contacts
            if cached[0] is not full:
                pairs=np.asarray(full,dtype=int).reshape(-1,2)
                cached[:]=[full,pairs]
            pairs=cached[1]
            if len(pairs):
                a,b=pairs[:,0],pairs[:,1]
                delta=configuration.data.geom_xpos[a]-configuration.data.geom_xpos[b]
                lower=np.linalg.norm(delta,axis=1)-self._broad_radii[a]-self._broad_radii[b]
                import mujoco
                types=(int(mujoco.mjtGeom.mjGEOM_SPHERE),int(mujoco.mjtGeom.mjGEOM_BOX),
                       int(mujoco.mjtGeom.mjGEOM_CAPSULE),int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
                       int(mujoco.mjtGeom.mjGEOM_CYLINDER),int(mujoco.mjtGeom.mjGEOM_MESH))
                bounded=np.isin(self.model.geom_type[a],types)&np.isin(self.model.geom_type[b],types)&np.isfinite(lower)
                keep=np.flatnonzero((~bounded)|(lower<=leaf.collision_detection_distance+.001))
                selected=[full[int(i)] for i in keep]
            else:selected=[]
            try:
                leaf.geom_id_pairs=selected;leaf.max_num_contacts=len(selected)
                return original(configuration,dt)
            finally:
                leaf.geom_id_pairs=full;leaf.max_num_contacts=maximum
        leaf.compute_qp_inequalities=inequalities
        leaf._pour_pair_screened=True

    def _filtered_self_limit(self):
        limit=super()._filtered_self_limit();self._screen_limit(limit);return limit

    def collision_pairs(self,exclude_geoms=(),*,contact=False):
        pairs,wrapper=super().collision_pairs(exclude_geoms,contact=contact)
        leaves=wrapper.limit if isinstance(wrapper.limit,list) else [wrapper.limit]
        for leaf in leaves:self._screen_limit(leaf)
        return pairs,wrapper

    def set_payloads(self,payloads):
        super().set_payloads(payloads)
        self._fast_pair_arrays={}

    def clearance(self,q,exclude_geoms=(),*,margin=None,contact=False,minimum_distances=None):
        """Native narrow phase after a conservative enclosing-sphere screen.

        Clear-case distances are conservative lower bounds, clipped like the
        native query. A rejected pair retains its native signed distance.
        Planes and unsupported bounds always use the native query.
        """
        import mujoco
        self.forward(q)
        excluded=self.geom_ids(exclude_geoms)
        key=(excluded,bool(contact),self.margin if margin is None else float(margin))
        cache=getattr(self,'_fast_pair_arrays',None)
        if cache is None:self._fast_pair_arrays={};cache=self._fast_pair_arrays
        if key not in cache:
            caps=self.collision_pair_caps(excluded,contact=contact,margin=margin)
            pairs=np.asarray(list(caps),dtype=int).reshape(-1,2)
            limits=np.asarray(list(caps.values()),dtype=float)
            cache[key]=(caps,pairs,limits,{pair:i for i,pair in enumerate(caps)})
        caps,pairs,nominal,indices=cache[key]
        floors=minimum_distances or {}
        limits=nominal.copy()
        for pair,floor in floors.items():
            cap=caps.get(pair)
            if not np.isfinite(floor) or floor<=0. or (cap is not None and cap>0. and floor>cap):
                raise ValueError('clearance floors must be finite positive planning margins')
            if pair in indices:limits[indices[pair]]=min(limits[indices[pair]],floor)
        if not len(pairs):return True,float('inf'),None
        a,b=pairs[:,0],pairs[:,1]
        delta=self.data.geom_xpos[a]-self.data.geom_xpos[b]
        lower=np.linalg.norm(delta,axis=1)-self._broad_radii[a]-self._broad_radii[b]
        types=(int(mujoco.mjtGeom.mjGEOM_SPHERE),int(mujoco.mjtGeom.mjGEOM_BOX),
               int(mujoco.mjtGeom.mjGEOM_CAPSULE),int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
               int(mujoco.mjtGeom.mjGEOM_CYLINDER),int(mujoco.mjtGeom.mjGEOM_MESH))
        bounded=np.isin(self.model.geom_type[a],types)&np.isin(self.model.geom_type[b],types)&np.isfinite(lower)
        active=(~bounded)|(lower<=limits+.001)
        query_cutoff=np.maximum(.002,limits+.001)
        safe=np.flatnonzero(~active)
        closest=float('inf');closest_pair=None
        if len(safe):
            clipped=np.minimum(lower[safe],query_cutoff[safe]);j=int(safe[int(np.argmin(clipped))])
            closest=float(min(lower[j],query_cutoff[j]));closest_pair=tuple(map(int,pairs[j]))
        for j in np.flatnonzero(active):
            left,right=map(int,pairs[j]);pair=(left,right);cap=float(limits[j])
            from vifbench.motion.contact_depth import certified_geom_distance
            distance=certified_geom_distance(self.model,self.data,left,right,float(query_cutoff[j]))
            if distance<closest:closest,closest_pair=distance,pair
            tolerance=1e-9 if cap<0. else (POSITIVE_PADDING_TOLERANCE if pair in floors else 1e-5)
            if pair in floors and cap>0. and distance<=0.:return False,distance,pair
            if distance<cap-tolerance:return False,distance,pair
        return True,closest,closest_pair


from vifbench.motion import MotionSolver


class PourMotionSolver(MotionSolver):
    def plan(self,env,key_poses,*,payloads=None):
        # Joint limits alone can allow a sharp tool rotation. Bound the
        # delivered 20 Hz angular references as well, without changing the
        # shared path, collision checks, or public projection tolerance.
        from scipy.spatial.transform import Rotation
        from vifbench.motion import MotionPlanningError
        keys=tuple(key_poses);base=self.time_stretch;scale=1.
        origin=env._motion_setpoint.rot.copy()
        previous_omega=getattr(env._motion_setpoint,'_pour_reference_omega',np.zeros(3)).copy()
        try:
            for attempt in range(4):
                self.time_stretch=base*scale
                plan=super().plan(env,keys,payloads=payloads)
                if not plan.samples:return plan
                rotations=np.array([origin,*[s.rotation for s in plan.samples]])
                omega=Rotation.from_matrix(rotations[1:]@rotations[:-1].transpose(0,2,1)).as_rotvec()/self.dt
                alpha=np.diff(np.vstack([previous_omega,omega,np.zeros(3)]),axis=0)/self.dt
                speed=float(np.max(np.linalg.norm(omega,axis=1),initial=0.))
                acceleration=float(np.max(np.linalg.norm(alpha,axis=1),initial=0.))
                factor=max(1.,speed/2.5,np.sqrt(acceleration/6.))
                plan.diagnostics['angular_reference_bounds']=dict(
                    speed_rad_s=speed,acceleration_rad_s2=acceleration,
                    speed_limit_rad_s=2.5,acceleration_limit_rad_s2=6.,retiming_attempts=attempt,
                    additional_time_scale=scale,measurement='20 Hz reference rotation differences')
                if factor<=1.+1e-6:return plan
                scale*=factor*1.02
        finally:self.time_stretch=base
        raise MotionPlanningError('bounded angular-reference retiming did not converge',
            diagnostics=dict(angular_reference_bounds=plan.diagnostics.get('angular_reference_bounds')))

    def _plan(self,env,key_poses,diagnostics,started):
        # Dose completion can interrupt a moving pour away from a support.
        # Reuse the shared strict q/v/a bridge for that live cargo state;
        # the upstream automatic trigger currently covers fixture escape only.
        ik=self._ik(env,self.collision_margin);public=env._motion_setpoint
        if ik.payloads and np.max(np.abs(public.posture_target_velocity)/(PANDA_ACCELERATION*self.acceleration_scale*self.dt))>1.:
            actual=ik.current_q();reference=public.posture_q.copy()
            actual_p,_=ik.forward(actual);reference_p,_=ik.forward(reference)
            diagnostics['cargo_reference_bridge']=dict(
                translation_m=(reference_p-actual_p).tolist(),canonical_origin_q=reference.tolist(),
                actual_origin_q=actual.tolist(),reason='measured dose event during live cargo motion',
                status='origin_proposal_only')
        return super()._plan(env,key_poses,diagnostics,started)
