"""Ordinary and technical instructions, including primitive composition."""
SIDE_NAMES = dict(far='the side opposite the robot', back='the back',
                  corner='the back corner opposite the robot')


def ordinary(mission):
    steps = [f'the {cup} cup from {SIDE_NAMES[side]}'
             for cup, side in zip(mission['order'], mission['sides'])]
    return ('Pick up the teapot by its handle, pour into ' + ', then '.join(steps)
            + ', keeping hold of the pot between cups, and set it on its mat at the end.')


def technical(mission):
    return (ordinary(mission) + ' Bearings in world axes: far = +x, back = -y, '
            'corner = (+x - y)/sqrt(2); classify by nearest bearing within 25 degrees. '
            'Tilt at least 20 degrees; the horizontal nozzle axis must have inward dot product at least 0.65. Serve each cup once in one arrival group '
            '(maximum gap 0.45 s), 11–13 balls per cup, at most 2 spilled balls; '
            'release the upright pot on its mat and finish with 0.5 s at rest.')


def multimodal(mission):
    """One video primitive can be applied only when all requested sides agree."""
    if len(set(mission['sides'])) != 1:
        raise ValueError('one primitive clip requires one common side')
    return ('Pour into ' + ', then '.join(f'the {c} cup' for c in mission['order'])
            + ' in the way shown. Keep hold of the pot and set it down at the end.')
