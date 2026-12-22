"""Wandwork uses the shared tabletop view for both mission types."""
from vifbench.envs.tabletop_camera import fixed_tabletop_camera


def board_camera(mission_type='circling'):
    return fixed_tabletop_camera()
