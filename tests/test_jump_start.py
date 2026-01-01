"""adversaries and split contracts. Run on the CPU a simulator machine."""
import copy
import itertools
import numpy as np
import pytest
from vifbench.families.jump_start import generate_test_case
from vifbench.families.jump_start.evaluator import Evaluator
from vifbench.families.jump_start.layout import clamp_order, targets
from vifbench.families.jump_start import split


def play(flat=0, donor=1, *, order=(0, 1, 2, 3), swap=False, extra=(),
         held=False, seated=True, at_rest=True, observer=None):
    judge = observer or Evaluator(flat, donor)
    expected = targets(flat, donor)
    clamps = clamp_order(flat, donor)
    if swap:
        clamps = [1-c if c < 2 else 5-c for c in clamps]
    touch, seats = [], {}
    for tick in range(1, 701):
        if tick in (100, 200, 300, 400):
            event = order[tick//100-1]
            car, kind = expected[event]
            clamp = clamps[event]
            touch.append((f'clamp{clamp}_-1_jaw', f'car{car}_{kind}_post'))
            seats[clamp] = (car, kind)
        judge.step(tick*.002, touch+list(extra), seats if seated else {}, {3} if held else set(), at_rest=at_rest)
    return judge


@pytest.mark.parametrize('flat,donor', [(0,1),(1,0),(0,2),(2,0),(1,2),(2,1)])
@pytest.mark.parametrize('swap', [False, True])
def test_correct_interchangeable_ends_and_symmetric_endpoint(flat, donor, swap):
    judge = play(flat, donor, swap=swap)
    assert judge.verdict()['success']
    reverse = Evaluator(donor, flat)
    assert reverse.placement_ok(judge.final_seats)
    play(flat, donor, swap=swap, observer=reverse)
    assert reverse.verdict()['released_settled']
    assert reverse.violations == ['wrong_order']


def test_wrong_order_cannot_be_repaired_by_correct_final_placement():
    judge = play(order=(1, 0, 2, 3))
    assert judge.placement_ok(judge.final_seats)
    assert 'wrong_order' in judge.violations and not judge.verdict()['success']


@pytest.mark.parametrize('contact,reason', [
    (('clamp0_-1_jaw','car0_minus_post'),'wrong_terminal_contact'),
    (('clamp0_-1_jaw','clamp3_1_jaw'),'opposite_leads_touch'),
    (('clamp0_-1_jaw','car1_plus_post'),'conductor_bridges_posts'),
    (('clamp0_-1_jaw','car2_plus_post'),'wrong_terminal_contact'),
])
def test_wrong_terminal_short_bridge_distractor(contact, reason):
    judge = play(extra=(contact,))
    assert reason in judge.violations and not judge.verdict()['success']


@pytest.mark.parametrize('kwargs', [dict(held=True), dict(seated=False), dict(at_rest=False)])
def test_held_unseated_or_moving_fails(kwargs):
    assert not play(**kwargs).verdict()['success']


def test_removal_fails_permanently():
    judge = play()
    for tick in range(701, 761):
        judge.step(tick*.002, [], {}, set())
    assert 'removed_after_contact' in judge.violations


@pytest.mark.parametrize('lost_ticks,removed', [(1,False),(49,False),(50,True),(51,True),(60,True)])
def test_contact_loss_persistence_including_exact_100ms_replacement(lost_ticks,removed):
    judge = play()
    final = dict(judge.final_seats)
    contacts = [(f'clamp{i}_1_jaw',f'car{car}_{kind}_post') for i,(car,kind) in final.items()]
    for tick in range(701,701+lost_ticks):
        judge.step(tick*.002,[],{},set())
    for tick in range(701+lost_ticks,1002+lost_ticks):
        judge.step(tick*.002,contacts,final,set())
    assert ('removed_after_contact' in judge.violations) is removed
    assert judge.verdict()['success'] is not removed


def test_repeated_short_gaps_do_not_accumulate_across_contacts_or_clamps():
    judge = play()
    final = dict(judge.final_seats)
    contacts = [(f'clamp{i}_1_jaw',f'car{car}_{kind}_post') for i,(car,kind) in final.items()]
    for tick in range(701,1501):
        absent = (tick-701)//40 % 4
        judge.step(tick*.002,[c for i,c in enumerate(contacts) if i != absent],
                   {i:t for i,t in final.items() if i != absent},set())
    for tick in range(1501,1802):
        judge.step(tick*.002,contacts,final,set())
    assert judge.verdict()['success']


def test_short_gap_does_not_forgive_wrong_terminal_contact():
    judge = play()
    judge.step(1.402,[],{},set())
    judge.step(1.404,[('clamp0_1_jaw','car1_plus_post')],{},set())
    assert 'clamp_changed_terminal' in judge.violations
    assert not judge.verdict()['success']


def test_unseated_approach_touch_counts_without_seated_removal():
    judge = Evaluator(0, 1)
    judge.step(.002, [('clamp0_1_jaw', 'car0_plus_post')], {}, set())
    for tick in range(2, 102):
        judge.step(tick*.002, [], {}, set())
    assert len(judge.events) == 1 and not judge.violations


def test_insulated_handles_are_not_conductors():
    judge = Evaluator(0, 1)
    judge.step(.002, [('clamp0_-1_handle', 'car2_plus_post')], {}, set())
    assert not judge.events and not judge.violations


def test_missing_samples_and_incomplete_geometry_fail_closed():
    judge = Evaluator(0, 1)
    judge.step(.002, [], {}, set())
    judge.step(.006, [], {}, set(), geometry_complete=False, depth=.0011)
    assert set(judge.violations) == {'missing_physics_sample', 'incomplete_geometry', 'contact_depth_over_1mm'}


def test_simultaneous_first_contacts_fail():
    judge = Evaluator(0, 1)
    judge.step(.002, [('clamp0_1_jaw','car0_plus_post'), ('clamp1_1_jaw','car1_plus_post')], {}, set())
    assert 'simultaneous_first_contacts' in judge.violations


@pytest.mark.parametrize('level,k', [('easy',2),('hard',3)])
@pytest.mark.parametrize('name', tuple(split.RANGES))
def test_splits_and_sibling_exclusivity(level, k, name):
    lo, hi = split.RANGES[name]
    for seed in range(lo, min(lo+25, hi)):
        case = generate_test_case(seed, level=level, split=name)
        assert case.k == k
        assert case.to_dict() == generate_test_case(seed, level=level, split=name).to_dict()
        config = case.test_scene.table['jump_start']
        assert (config['template'] in split.HELDOUT_TEMPLATES) == (name == 'heldout_scene')
        assert case.test_scene.canonical_json() != case.instruction_scenes[0].canonical_json()
        for task, other in itertools.permutations(case.tasks, 2):
            a, b = task.mission, other.mission
            assert split.heldout(config['colours'], a['flat'], a['donor']) == (name == 'heldout_mission')
            judge = play(a['flat'], a['donor'], observer=Evaluator(b['flat'], b['donor']))
            assert not judge.verdict()['success']


def test_only_approved_easy_case_can_use_k2():
    case = generate_test_case(10000)
    case.validate()
    case.tasks[0].mission['family'] = 'switchboard'
    with pytest.raises(ValueError, match='K >= 3'):
        case.validate()


@pytest.mark.parametrize('name', tuple(split.RANGES))
def test_hard_siblings_balance_roles_conditioned_on_palette_and_selected_pair(name):
    counts = {}
    lo,hi = split.ranges('hard')[name]
    palettes = set()
    for seed in range(lo,hi):
        case = generate_test_case(seed, level='hard', split=name)
        colours = case.test_scene.table['jump_start']['colours']
        palette = tuple(colours)
        palettes.add(palette)
        for task in case.tasks:
            f,d = (colours[task.mission[r]] for r in ('flat','donor'))
            counts[(palette,f,d)] = counts.get((palette,f,d), 0)+1
    assert all(v == counts[(palette,d,f)] for (palette,f,d),v in counts.items())
    assert len(palettes) == (1 if name == 'heldout_mission' else len(split.TRAIN_TRIPLES))
    assert sum(counts.values()) == 3*(hi-lo)


def test_published_training_and_validation_windows_match_episode_counts():
    from vifbench.eval.splits import primary_seed_ranges, seed_ranges
    assert seed_ranges('jump_start','train') == ((10000,10900),)
    assert seed_ranges('jump_start_hard','train') == ((10000,10600),)
    assert seed_ranges('jump_start_hard','validation') == ((10900,10935),)
    assert primary_seed_ranges('jump_start_hard','validation') == ((10900,10930),)
    with pytest.raises(ValueError):
        generate_test_case(10600,level='hard',split='train')
