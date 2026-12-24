"""`_bootstrap_ci` is vectorised; its output must equal the plain Python loop exactly."""

import json
import random

import pytest

from evmax.agents.cleanup import evaluation as ev


def _loop_ci(per_game):
    """The original scalar implementation, kept as the oracle."""
    if len(per_game) < 2:
        return None
    rng = random.Random(ev.BOOTSTRAP_SEED)
    n = len(per_game)
    stats = []
    for _ in range(ev.BOOTSTRAP_REPS):
        num = den = 0.0
        for _i in range(n):
            a, b = per_game[rng.randrange(n)]
            num += a
            den += b
        if den:
            stats.append(num / den)
    if not stats:
        return None
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[min(len(stats) - 1, int(0.975 * len(stats)))]


def _assert_same(per_game):
    got, want = ev._bootstrap_ci(per_game), _loop_ci(per_game)
    assert got == want
    assert json.dumps(got) == json.dumps(want)  # also catches -0.0 vs 0.0 and numpy scalars
    assert got is None or all(type(x) is float for x in got)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 127, 128, 129, 511, 512, 513])
def test_matches_loop_around_powers_of_two(n):
    r = random.Random(n)
    _assert_same([(r.gauss(0, 3) * r.choice([1, 1e-6, 1e5]), float(r.randint(1, 12))) for _ in range(n)])


@pytest.mark.parametrize("n", [2, 37, 300])
def test_matches_loop_with_float_denominators(n):
    r = random.Random(n)
    _assert_same([(r.gauss(0, 3), r.uniform(0.01, 40)) for _ in range(n)])


def test_matches_loop_when_some_resamples_have_zero_denominator():
    _assert_same([(0.0, 0.0), (1.0, 0.0), (2.0, 1.0)])


def test_all_zero_denominators_give_none():
    assert ev._bootstrap_ci([(1.0, 0.0)] * 3) is None


def test_negative_zero_numerators_match_loop():
    _assert_same([(-0.0, 1.0)] * 4)


def test_index_stream_is_pinned():
    first = next(ev._resample_indices(10, 2, 20261018))
    assert first.tolist() == [
        [3, 5, 1, 7, 8, 8, 1, 3, 0, 9],
        [4, 4, 9, 2, 8, 8, 0, 3, 2, 1],
    ]


@pytest.mark.parametrize("n,reps", [(2, 50), (1000, 1500), (65_536, 20), (700_000, 2)])
def test_index_stream_equals_randrange_across_chunks(n, reps):
    rng = random.Random(7)
    chunks = list(ev._resample_indices(n, reps, 7))
    assert sum(len(c) for c in chunks) == reps
    for chunk in chunks:
        assert chunk.ravel().tolist() == [rng.randrange(n) for _ in range(chunk.size)]
