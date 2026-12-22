"""Reserved colour-pair missions and parking templates, fixed before execution."""
import itertools
import os

RANGES = dict(train=(10000, 10900), validation=(10900, 10945),
              heldout_scene=(20000, 20100), heldout_mission=(30000, 30100))
HELDOUT_PAIRS = frozenset(itertools.combinations(range(3), 2))
TRAIN_PAIRS = tuple(p for p in itertools.combinations(range(6), 2) if p not in HELDOUT_PAIRS)
TRAIN_TRIPLES = tuple(t for t in itertools.combinations(range(6), 3)
                     if not any(p in HELDOUT_PAIRS for p in itertools.combinations(t, 2)))
TRAIN_TEMPLATES = (0, 1, 2, 3)
HELDOUT_TEMPLATES = (4, 5)


SPARE_SEEDS = 5


def ranges(level='easy'):
    if level not in ('easy','hard'):
        raise ValueError('unknown jump_start difficulty')
    result = dict(RANGES)
    if level == 'hard':
        result.update(train=(10000,10600),validation=(10900,10930))
    return result


def _effective_hi(name, hi, level):
    return hi + SPARE_SEEDS if level == 'hard' and name == 'validation' else hi


def resolve(seed, split=None, level='easy'):
    windows = ranges(level)
    split = split or os.environ.get('VIF_JUMP_START_SPLIT')
    if split is None:
        split = next(
            (k for k, (lo, hi) in windows.items() if lo <= seed < _effective_hi(k, hi, level)),
            None,
        )
    if split not in windows:
        raise ValueError('unknown jump_start split or seed outside reserved ranges')
    lo, hi = windows[split]
    if not lo <= seed < _effective_hi(split, hi, level):
        raise ValueError('seed outside the declared jump_start split')
    return split


def heldout(colours, flat, donor):
    return tuple(sorted((colours[flat], colours[donor]))) in HELDOUT_PAIRS
