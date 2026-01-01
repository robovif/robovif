"""Independent geometric regressions for the two-holder casting stroke."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from vifbench.families.wandwork.oracle import route_body_rotations,route_geometry_admission
from vifbench.families.wandwork.motion import WandworkMotionSolver,route_payload_derivatives
from vifbench.families.wandwork.paths_v2 import START,END
from vifbench.families.wandwork.path import board_rotation,to_world


def test_source_extraction_attitude_does_not_reactivate_on_a_later_pass():
    normal=board_rotation()
    initial=normal@Rotation.from_rotvec([.04,0.,0.]).as_matrix()
    points=np.array([[*START,.050],[*(START+[-.300,0.]),.060],
                     [*(START+[-.010,.010]),.060],[*END,.050]])
    rotations,_=route_body_rotations(points,normal,initial_body=initial)
    np.testing.assert_allclose(rotations[0],initial,atol=1e-12)
    # One blend over the whole stroke: a later pass near the source does not restart it.
    angles=[Rotation.from_matrix(r@normal.T).magnitude() for r in rotations]
    assert all(b<=a+1e-9 for a,b in zip(angles,angles[1:]))
    np.testing.assert_allclose(rotations[-1],normal,atol=1e-12)


def test_route_attitude_correction_starts_after_withdrawal_and_finishes_before_insertion():
    from vifbench.families.wandwork.holders import dock_positions,holder_rotations
    from vifbench.families.wandwork.path import to_board
    source,destination=holder_rotations('route')
    start=dock_positions('route')[0]
    initial=source@Rotation.from_rotvec([0.,.01,0.]).as_matrix()
    world=np.array([start+source[:,2]*.050,
                    start+source[:,2]*.050-source[:,0]*.100,
                    start+source[:,2]*.050-source[:,0]*.250,
                    to_world([0.,.1,.058]),to_world([*END,.030])])
    points=to_board(world)
    rotations,_=route_body_rotations(points,destination,initial_body=initial)
    np.testing.assert_allclose(rotations[0],initial,atol=1e-12)
    np.testing.assert_allclose(rotations[-1],destination,atol=1e-12)
    # The source attitude blends away over the whole stroke, never restarting.
    angles=[Rotation.from_matrix(r@destination.T).magnitude() for r in rotations]
    assert all(b<=a+1e-9 for a,b in zip(angles,angles[1:]))


def test_route_admission_catches_a_vertical_corner_with_straight_projection():
    straight=np.array([[0.,0.,.02],[.005,0.,.025],[.010,0.,.030]])
    corner=np.array([[0.,0.,.02],[.005,0.,.02],[.005,0.,.025],[.010,0.,.025]])
    assert route_geometry_admission(straight,[],0.)['success']
    result=route_geometry_admission(corner,[],0.)
    assert not result['success'] and result['maximum_curvature_per_m']>300.


class PlanarIK:
    def __init__(self):self.calls=0
    def forward(self,q):
        self.calls+=1
        return to_world([q[0],q[1],.058]),np.eye(3)


class ClampedCurve:
    def __call__(self,s,order=0):
        q=np.zeros(7)
        if order==0:q[:2]=[.14+.03*(1-s)**2,.06+.04*(1-s)**3]
        elif order==1:q[:2]=[-.06*(1-s),-.12*(1-s)**2]
        return q


def test_only_the_route_exact_clamped_endpoint_skips_heading_division():
    owner=WandworkMotionSolver(transit_speed_ceiling=.60)
    owner.cast_profile=({},frozenset(),np.zeros(3));owner.cast_mission_type='route'
    ik=PlanarIK();path=ClampedCurve()
    assert owner.curvature_speed_limit(ik,path,1.,(0.,1.))==(.60,0.)
    assert ik.calls==0
    assert owner.curvature_speed_limit(ik,path,.5,(0.,1.))[1]>1.
    ik.calls=0;owner.cast_mission_type='circling'
    owner.curvature_speed_limit(ik,path,1.,(0.,1.))
    assert ik.calls>0


def test_nonstationary_endpoint_keeps_its_real_curvature_bound():
    class TinyCircle:
        def __call__(self,s,order=0):
            q=np.zeros(7)
            if order==0:q[:2]=[-.180+.001*np.cos(s),.001*np.sin(s)]
            elif order==1:q[:2]=[-.001*np.sin(s),.001*np.cos(s)]
            return q
    owner=WandworkMotionSolver(transit_speed_ceiling=.60)
    owner.cast_profile=({},frozenset(),np.zeros(3));owner.cast_mission_type='route'
    limit,curvature=owner.curvature_speed_limit(PlanarIK(),TinyCircle(),1.,(0.,1.))
    # The two-thirds power law slows tight bends.
    assert curvature>900. and limit<.05


def test_refining_route_keys_preserves_smooth_guide_curvature():
    from vifbench.families.wandwork.oracle import solver_samples
    theta=np.linspace(-np.pi/2,np.pi/2,2001)
    guide=np.c_[.047*np.cos(theta),.047*np.sin(theta),.058+.001*np.sin(2*theta)]
    for step in (.012,.006,.003,.0015):
        sampled,_=solver_samples(guide[:,:2],guide[:,2],'route',maximum_step_m=step)
        delta=np.diff(sampled,axis=0);length=np.linalg.norm(delta,axis=1)
        turn=np.arctan2(np.linalg.norm(np.cross(delta[:-1],delta[1:]),axis=1),np.sum(delta[:-1]*delta[1:],axis=1))
        curvature=turn/(.5*(length[:-1]+length[1:]))
        assert 20.<curvature.max()<23.


def test_route_keeps_one_nominal_attitude_through_loops_and_holder_transfers():
    normal=board_rotation()
    points=np.array([[*START,.050],[-.140,-.100,.058],[.140,.100,.058],
                     [-.140,.100,.058],[.140,-.100,.058],
                     [END[0]+.040,0.,.070],[*END,.030]])
    rotations,_=route_body_rotations(points,normal)
    np.testing.assert_allclose(rotations,np.repeat(normal[None],len(points),axis=0),atol=1e-12)


class _AnalyticRouteKinematics:
 def forward(self,q):return to_world(q[:3]),board_rotation()@Rotation.from_rotvec([0,0,q[6]]).as_matrix()
 def tool_jacobian(self,q):
  j=np.zeros((6,7));j[:3,:3]=board_rotation();j[3:,6]=board_rotation()[:,2];return j
class _KnownRouteCircle:
 def __init__(self,clamped):self.clamped=clamped
 def __call__(self,s,order=0):
  theta=2*np.pi*(s*s*(3-2*s) if self.clamped else s);rate=2*np.pi*(6*s*(1-s) if self.clamped else 1.)
  q=np.zeros(7)
  if order==0:q[:3]=[.08+.05*np.cos(theta),.05*np.sin(theta),.058]
  elif order==1:q[:2]=.05*rate*np.array([-np.sin(theta),np.cos(theta)])
  elif order==2:
   angular_acceleration=2*np.pi*(6-12*s) if self.clamped else 0.
   q[:2]=.05*(angular_acceleration*np.array([-np.sin(theta),np.cos(theta)])-rate**2*np.array([np.cos(theta),np.sin(theta)]))
  return q

def test_known_circle_curvature_with_clamped_progress_near_endpoints():
 owner=WandworkMotionSolver(transit_speed_ceiling=.60);owner.cast_mission_type='route';owner.cast_profile=({},frozenset(),np.zeros(3))
 for s in (1e-4,.1,.5,.9,1.-1e-4,1.-1e-5):
  curvature=owner.curvature_speed_limit(_AnalyticRouteKinematics(),_KnownRouteCircle(True),s,(0.,1.))[1]
  assert abs(curvature-20.)<.1,(s,curvature)

def test_nonstationary_endpoints_keep_real_curvature():
 owner=WandworkMotionSolver(transit_speed_ceiling=.60);owner.cast_mission_type='route';owner.cast_profile=({},frozenset(),np.zeros(3))
 for s in (0.,1.):assert abs(owner.curvature_speed_limit(_AnalyticRouteKinematics(),_KnownRouteCircle(False),s,(0.,1.))[1]-20.)<1e-4

def test_rotating_tool_offset_velocity_and_acceleration_hand_calculation():
 class Path:
  def __call__(self,s,order=0):
   q=np.zeros(7)
   if order==0:q[:3]=[.1*s,.03*s*s,.058];q[6]=.8*s
   elif order==1:q[:3]=[.1,.06*s,0.];q[6]=.8
   elif order==2:q[1]=.06
   return q
 s=.4;offset=np.array([.07,0.,0.]);theta=.8*s
 position,velocity,acceleration=route_payload_derivatives(_AnalyticRouteKinematics(),Path(),s,(0.,1.),offset)
 v=np.array([.1-.07*.8*np.sin(theta),.06*s+.07*.8*np.cos(theta),0.]);a=np.array([-.07*.8**2*np.cos(theta),.06-.07*.8**2*np.sin(theta),0.])
 np.testing.assert_allclose(velocity,board_rotation()@v,atol=1e-12,rtol=0)
 np.testing.assert_allclose(acceleration,board_rotation()@a,atol=1e-8,rtol=0)


def test_vertical_tangent_away_from_holders_keeps_three_dimensional_curvature():
 class Parabola:
  def __call__(self,s,order=0):
   q=np.zeros(7);d=s-.5
   if order==0:q[:3]=[.08*d*d,0.,.058+.04*d]
   elif order==1:q[:3]=[.16*d,0.,.04]
   elif order==2:q[0]=.16
   return q
 owner=WandworkMotionSolver(transit_speed_ceiling=.60);owner.cast_mission_type='route';owner.cast_profile=({},frozenset(),np.zeros(3))
 limit,curvature=owner.curvature_speed_limit(_AnalyticRouteKinematics(),Parabola(),.5,(0.,1.))
 assert abs(curvature-100.)<1e-7
 assert abs(limit-.16/5.**(1./3.))<1e-9


def test_route_attitude_does_not_change_when_a_straight_guide_is_resampled():
    normal=board_rotation()
    initial=normal@Rotation.from_rotvec([.08,0.,0.]).as_matrix()
    dense=np.c_[np.linspace(0.,.300,151),np.zeros(151),np.full(151,.058)]
    indices=np.array([0,10,25,50,100,150]);sparse=dense[indices]
    full,_=route_body_rotations(dense,normal,initial_body=initial)
    sampled,_=route_body_rotations(sparse,normal,initial_body=initial)
    np.testing.assert_allclose(sampled,full[indices],atol=1e-12)
    angles=Rotation.from_matrix(sampled@normal.T).magnitude()
    assert angles[0]>.079 and angles[-1]<1e-12
    assert np.all(np.diff(angles)<=1e-12)


def test_route_spatial_holder_height_derivatives_match_curve_differences():
    from vifbench.families.wandwork.paths_v2 import route_holder_clearance_derivatives
    def curve(u):return np.array([START[0]-.060+.035*u,.015+.020*u*u])
    def height(u):return route_holder_clearance_derivatives(curve(u)[None],np.zeros((1,2)),np.zeros((1,2)))[0][0]
    h=1e-4
    for u in (-.3,0.,.4,.8):
        xy=curve(u)[None];v=np.array([[.035,.040*u]]);a=np.array([[0.,.040]])
        value,first,second=route_holder_clearance_derivatives(xy,v,a)
        fd1=(height(u-2*h)-8*height(u-h)+8*height(u+h)-height(u+2*h))/(12*h)
        fd2=(-height(u+2*h)+16*height(u+h)-30*height(u)+16*height(u-h)-height(u-2*h))/(12*h*h)
        assert abs(first[0]-fd1)<1e-8
        assert abs(second[0]-fd2)<3e-7


def test_route_spatial_union_and_attenuated_wave_stay_below_84mm(monkeypatch):
    import vifbench.families.wandwork.paths_v2 as paths
    mesh=np.array([(u,v) for u in np.linspace(-.3,.3,31) for v in np.linspace(-.18,.18,19)])
    for source,end in ((START,END),(np.array([-.015,0.]),np.array([.015,0.]))):
        monkeypatch.setattr(paths,'START',source);monkeypatch.setattr(paths,'END',end)
        points=np.vstack([mesh,source,end]);bump,_,_=paths.route_holder_clearance_derivatives(points,np.zeros_like(points),np.zeros_like(points))
        assert np.all(bump>=0.) and np.all(bump<=.026+1e-14)
        for wave in (-.003,0.,.003):
            heights=.058+wave*(1-bump/.026)+bump
            assert heights.max()<=.084+1e-14 and heights.min()>=.055-1e-14


def test_route_holder_margin_allows_only_contiguous_endpoint_transfers():
    from vifbench.families.wandwork.paths_v2 import route_holder_free_path
    valid=np.array([START,START+[-.02,0.],START+[-.04,0.],[0.,0.],END+[.04,0.],END+[.02,0.],END])
    assert route_holder_free_path(valid)
    source_retry=np.vstack([valid[:4],START+[0.,.010],valid[3:]])
    early_destination=np.vstack([valid[:3],END+[0.,.010],valid[3:]])
    assert not route_holder_free_path(source_retry)
    assert not route_holder_free_path(early_destination)


def test_route_holder_margin_rejects_between_vertex_incursions():
    from vifbench.families.wandwork.paths_v2 import route_holder_free_path
    source=np.array([START,START+[0.,.040],START+[-.020,.030],
                     START+[.020,.030],[0.,.100],END])
    assert not route_holder_free_path(source)
    assert not route_holder_free_path(source[::-1]*[-1.,1.])


def test_connector_marker_margin_includes_tangent_shoulders():
    import pytest
    from vifbench.families.wandwork.paths_v2 import _connector
    with pytest.raises(ValueError,match='tangent shoulder marker blocked'):
        _connector(np.array([0.,0.]),END+[.039,0.],{},end_direction=np.array([-1.,0.]),
                   markers=(END,),marker_radius=.040)


@pytest.mark.parametrize('sibling,instruction',[(0,False),(2,True)])
def test_side_path_goal_entry_does_not_orbit_the_last_stone(sibling,instruction):
    import vifbench.families.wandwork.paths_v2 as paths
    from vifbench.core.scene import Scene
    from vifbench.families.wandwork.generator import generate_test_case
    from vifbench.families.wandwork.route_eval import evaluate_route_rollout
    case=generate_test_case(10000,split='train',mission_type='route')
    task=case.tasks[sibling]
    scene=Scene.from_dict(task.instruction_spec['instruction_scenes'][0]) if instruction else case.test_scene
    centers={stone['id']:np.asarray(pose['xy']) for stone,pose in scene.parts}
    xy,meta=paths.smooth_path(task.mission['route'],centers,int(scene.seed)*104729,mission_type='route')
    from vifbench.families.wandwork.route_topo import word
    last=min(centers.values(),key=lambda c:c[0])
    tail=xy[np.argmin(abs(xy[:,0]-last[0])):];relative=tail-last
    angle=np.unwrap(np.arctan2(relative[:,1],relative[:,0]))
    assert np.abs(np.diff(angle)).sum()<=np.pi
    assert np.linalg.norm(np.diff(tail,axis=0),axis=1).sum()<.40
    assert evaluate_route_rollout(np.c_[xy,meta['heights']],centers,word(task.mission['route'],centers))[0]
    assert paths.route_holder_free_path(xy) and meta['max_3d_curvature_per_m']<=120.


def test_heldout_instruction_side_path_has_clear_smooth_goal_entry():
    from vifbench.core.scene import Scene
    from vifbench.families.wandwork.generator import generate_test_case
    from vifbench.families.wandwork.paths_v2 import smooth_path,route_holder_free_path
    from vifbench.families.wandwork.route_eval import evaluate_route_rollout
    from vifbench.families.wandwork.topology import minimum_segment_radius
    case=generate_test_case(20000,'a1.b1.c2.d5',split='heldout_scene',mission_type='route')
    task=case.tasks[2];scene=Scene.from_dict(task.instruction_spec['instruction_scenes'][0])
    centers={stone['id']:np.asarray(position['xy']) for stone,position in scene.parts}
    xy,meta=smooth_path(task.mission['route'],centers,int(scene.seed)*104729,mission_type='route')
    from vifbench.families.wandwork.route_topo import word
    assert evaluate_route_rollout(np.c_[xy,meta['heights']],centers,word(task.mission['route'],centers))[0]
    assert min(float(minimum_segment_radius(xy,c).min()) for c in centers.values())>=.039
    assert route_holder_free_path(xy) and meta['max_3d_curvature_per_m']<=120.
