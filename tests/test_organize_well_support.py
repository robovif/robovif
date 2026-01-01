"""Finite support geometry without perturbed capsule/cylinder floor contacts."""
import math
import pytest
from vifbench.families.organize.receptacles import (
    receptacle_style,receptacle_geometry_primitives,
)


@pytest.mark.parametrize('kind',['ceramic_plate','shallow_bowl'])
@pytest.mark.parametrize('radius',[.025,.045,.075])
def test_flat_contact_centre_preserves_well_height_and_finite_boundary(kind,radius):
    style=receptacle_style(kind)
    geoms={g['name']:g for g in receptacle_geometry_primitives({'usable_radius':radius},style,0)}
    visual=geoms['receptacle_plate_well_0']
    lower=geoms['receptacle_plate_well_support_0']
    flat=geoms['receptacle_plate_well_planar_0']
    top=lambda g:g['pos'][2]+g['size'][-1]
    assert visual['visible'] and not visual['collision']
    assert lower['collision'] and flat['collision'] and not lower['visible'] and not flat['visible']
    assert lower['size'][0]==pytest.approx(radius)
    assert top(flat)==pytest.approx(style['well_height'])
    assert top(visual)-top(lower)==pytest.approx(.0002)
    assert math.hypot(*flat['size'][:2])<radius
    assert lower['pos'][2]-lower['size'][1]==0.


@pytest.mark.parametrize('height',[.0001,.0002])
def test_thin_well_keeps_positive_lower_support(height):
    style=dict(receptacle_style('ceramic_plate'),well_height=height)
    geoms={g['name']:g for g in receptacle_geometry_primitives({'usable_radius':.04},style,0)}
    lower=geoms['receptacle_plate_well_support_0']
    assert 0.<lower['size'][1]<height/2


def test_circular_coaster_uses_the_same_finite_planar_support():
    style=receptacle_style('cork_coaster')
    geoms={g['name']:g for g in receptacle_geometry_primitives({'usable_radius':.04},style,0)}
    assert not geoms['receptacle_cork_coaster_base_0']['collision']
    flat=geoms['receptacle_cork_coaster_base_planar_0']
    assert flat['type']=='box' and flat['collision']
    assert flat['pos'][2]+flat['size'][2]==pytest.approx(style['thickness'])


def test_spoon_pads_preserve_inertia_footprint_and_tangent_height():
    import numpy as np
    from vifbench.families.organize.geometry import recipe
    t=recipe('spoon','copy_placement')
    pads=t.collision[-2:]
    bowl=next(g for g in t.core_collision if g['type']=='ellipsoid')
    for pad in pads:
        assert pad['type']=='ellipsoid' and pad['massless_contact']
        assert pad['pos'][2]-pad['size'][2]==pytest.approx(bowl['pos'][2]-bowl['size'][2])
        offset=pad['pos'][:2]-bowl['pos'][:2]
        assert np.all(np.abs(offset)+pad['size'][:2] <= .002+1e-15)
    assert pads[0]['pos'][1] < pads[1]['pos'][1]
    desk=recipe('spoon','desk_zones')
    assert len(t.core_collision)==len(desk.core_collision)
    assert len(t.collision)==len(desk.collision)+2
