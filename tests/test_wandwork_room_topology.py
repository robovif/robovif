"""Inside a stone's disk the radius is free; a loop beyond the disk does not count."""
import numpy as np
from vifbench.families.wandwork.path import HOLDER
from vifbench.families.wandwork.circling_eval import evaluate,credited


def loop(radius,center=(0.,0.)):
    # A little past one turn and spiralling in, so the leg out crosses it and closes the loop.
    u=np.linspace(0.,1.,601);theta=-np.pi/2+(2*np.pi+.7)*u
    circle=np.asarray(center)+(radius*(1.04-.1*u))[:,None]*np.c_[np.cos(theta),np.sin(theta)]
    xy=np.vstack([HOLDER,circle,HOLDER])
    return np.c_[xy,np.full(len(xy),.058)]


def test_near_and_far_same_winding_same_verdict():
    centers={'r0':np.array([0.,0.]),'r1':np.array([.18,.04])}
    for radius in (.045,.068):
        good,detail=evaluate(loop(radius),centers,[('r0','C')],primitive=True)
        assert good,detail
        assert credited(loop(radius),centers,[('r0','C')])=={'r0':'C'}
        assert not evaluate(loop(radius),centers,[('r0','W')],primitive=True)[0]


def test_a_loop_beyond_the_disk_does_not_count():
    centers={'r0':np.array([0.,0.]),'r1':np.array([.11,0.])}
    good,detail=evaluate(loop(.125,(.04,0.)),centers,[('r0','C')],primitive=True)
    assert not good and detail['reason']=='wrong turn count'


def test_light_needs_a_full_turn():
    p=loop(.060)
    centers={'r0':np.zeros(2)}
    assert credited(p[:450],centers,[('r0','C')])=={}
    assert credited(p,centers,[('r0','C')])=={'r0':'C'}
    assert credited(p,centers,[('r0','C2')])=={}


def test_contact_is_still_physical_failure():
    good,detail=evaluate(loop(.033),{'r0':np.zeros(2)},[('r0','C')],primitive=True)
    assert not good and detail['reason']=='stone intersection'


def test_route_near_and_far_corridors_are_the_same_answer():
    from vifbench.families.wandwork.route_eval import evaluate_route_path
    from vifbench.families.wandwork.route_topo import word
    from vifbench.families.wandwork.holders import holder_points
    centers={'r0':np.array([.13,0.]),'r1':np.zeros(2),'r2':np.array([-.13,0.])}
    start,goal=holder_points('route');mission=[(i,'U') for i in centers]
    for height in (.041,.120):
        xy=np.array([start,[start[0],height],[goal[0],height],goal])
        good,detail=evaluate_route_path(np.c_[xy,np.full(len(xy),.058)],centers,word(mission,centers))
        assert good,detail


def test_double_turn_light_waits_for_the_second_full_turn():
    first=loop(.060)
    u=np.linspace(0.,1.,1201);theta=-np.pi/2+(4*np.pi+.7)*u
    ring=(.060*(1.04-.1*u))[:,None]*np.c_[np.cos(theta),np.sin(theta)]
    double=np.c_[np.vstack([HOLDER,ring,HOLDER]),np.full(1203,.058)]
    centers={'r0':np.zeros(2)}
    assert credited(first,centers,[('r0','C2')])=={}
    assert credited(double,centers,[('r0','C2')])=={'r0':'C2'}
    good,detail=evaluate(double,centers,[('r0','C2')],primitive=True)
    assert good,detail










def test_hover_height_is_not_a_topology_preference():
    # Native contact and endpoint seating are checked outside this pure stage.
    for height in (.025,.060,.110):
        p=loop(.060);p[:,2]=height
        good,detail=evaluate(p,{'r0':np.zeros(2)},[('r0','C')],primitive=True)
        assert good,detail


def test_route_templates_use_vertical_room_and_keep_disjoint_cuts():
    from vifbench.families.wandwork.route_topo import arrangement
    for n in (3,4):
        for family in ('train','held'):
            for index in range(6):
                points=arrangement(n,f'{family}_{index}')
                assert .135 < np.ptp(points[:,1]) < .160
                assert np.min(abs(np.diff(points[:,0]))) >= .089
