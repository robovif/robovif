"""Car identities and role-independent initial hardware poses, in metres."""
import numpy as np

Z = .8
HANDLE = .080
HOME = np.array([-.02, -.18, Z + .36])
DOWN = np.diag([-1., 1., -1.])
NAMES = ('blue', 'rust', 'sage', 'ochre', 'plum', 'teal')
BODY_COLOURS = ('.28 .39 .48 1', '.52 .29 .24 1', '.43 .48 .31 1',
                '.64 .47 .20 1', '.47 .29 .48 1', '.23 .49 .47 1')
PARK = np.array([[-.13, .15, Z+.008], [.09, .15, Z+.008],
                 [-.09, -.16, Z+.008], [.13, -.16, Z+.008]])


def point(config, identity, kind):
    return np.array([config['slots'][identity], {'plus': .003, 'minus': -.077}[kind], Z+.054])


def targets(flat, donor):
    return [(flat, 'plus'), (donor, 'plus'), (donor, 'minus'), (flat, 'minus')]


def clamp_order(flat, donor):
    pair = sorted((flat, donor))
    return [pair.index(flat), pair.index(donor), 2+pair.index(donor), 2+pair.index(flat)]
