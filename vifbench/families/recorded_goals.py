"""evaluation pools from the actual recorded training reference.

Used only for validation and held-out-scene mission selection. Historical
training generation and held-out-mission sampling keep their existing paths.
"""
import json


def goals(family, profile):
    from vifbench.eval.splits import _reference
    return [json.loads(key) for key in _reference(family, profile)['mission_keys']]


def lamp_key(goal):
    from vifbench.families.desk_lamp.common import axis_from_azimuth_elevation
    axis = axis_from_azimuth_elevation(goal['azimuth_deg'], goal['elevation_deg'])
    return [goal['height_mm'], [round(float(v), 12)+0.0 for v in axis]]
