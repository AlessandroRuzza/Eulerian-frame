"""The compiled core (_core.CoreSim) makes exactly the same moves as sim.EulerSim.

Random op streams (CZ, Pauli measurements, re-framing, local gates, edge toggles, new
vertices) run on both; after every op the adjacency, the frame and the CZ counters must
be equal. Skipped when the core has not been built (python setup_core.py build_ext --inplace).
"""
import random

import pytest

from eulsim.frames import LGATE, VALID_PAIRS
from eulsim.sim import EulerSim

core = pytest.importorskip("eulsim._core")


def _random_state(rnd, n, p):
    adj = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rnd.random() < p:
                adj[i].add(j); adj[j].add(i)
    return adj, [rnd.choice(VALID_PAIRS) for _ in range(n)]


def _same(a: EulerSim, b) -> None:
    assert a.f == b.f
    assert a.adj == b.adj_sets()
    assert (a.n_toggle, a.n_degenerate) == (b.n_toggle, b.n_degenerate)


@pytest.mark.parametrize("rules", ["lean", "classic"])
@pytest.mark.parametrize("seed", range(60))
def test_random_streams_match(seed, rules):
    _stream(seed, rules)


def _stream(seed, rules):
    rnd = random.Random(seed)
    n = rnd.choice([2, 3, 5, 8, 16, 40])
    adj, codes = _random_state(rnd, n, rnd.choice([0.0, 0.1, 0.3, 0.7]))
    a, b = EulerSim(adj, codes, rules), core.CoreSim(adj, codes, rules)
    assert a.rules == b.rules == rules
    _same(a, b)
    gates = list(LGATE.values())
    for _ in range(400):
        r = rnd.random()
        n = len(a.f)
        if r < 0.35 and n >= 2:
            i, j = rnd.sample(range(n), 2)
            a.cz(i, j); b.cz(i, j)
        elif r < 0.55:
            v, ax, inv = rnd.randrange(n), rnd.randrange(3), rnd.random() < 0.5
            a.measure(v, ax, inv); b.measure(v, ax, inv)
        elif r < 0.65:
            v = rnd.randrange(n)
            a.reframe(v); b.reframe(v)
        elif r < 0.85:
            v, g = rnd.randrange(n), rnd.choice(gates)
            a.apply_local(v, g); b.apply_local(v, g)
        elif r < 0.95 and n >= 2:
            i, j = rnd.sample(range(n), 2)
            a.toggle_edge(i, j); b.toggle_edge(i, j)
            assert a.has_edge(i, j) == b.has_edge(i, j)
        else:
            c = rnd.choice(VALID_PAIRS)
            assert a.add_vertex(c) == b.add_vertex(c)
        _same(a, b)
        v = rnd.randrange(len(a.f))
        assert a.neighbors(v) == b.neighbors(v) and a.degree(v) == b.degree(v)


def test_dense_local_complementation():
    """High-degree LCs, the case the sorted-array merge is for."""
    rnd = random.Random(7)
    adj, codes = _random_state(rnd, 120, 0.5)
    a, b = EulerSim(adj, codes), core.CoreSim(adj, codes)
    for _ in range(200):
        v = rnd.randrange(120)
        a.reframe(v); b.reframe(v)
        _same(a, b)


# Hybrid rows: every policy must give the same moves.  "eager" turns rows into bitsets at
# degree 2 and back below 1 (constant switching), "never" keeps every row sorted.
POLICIES = {"default": (128, 512, 4), "eager": (100000, 200000, 2), "never": (1, 1, 1 << 30)}


@pytest.fixture(params=list(POLICIES))
def policy(request):
    core.set_policy(*POLICIES[request.param])
    yield request.param
    core.set_policy(*POLICIES["default"])


@pytest.mark.parametrize("rules", ["lean", "classic"])
@pytest.mark.parametrize("seed", range(12))
def test_streams_match_under_every_policy(policy, seed, rules):
    _stream(seed, rules)


def test_dense_lc_every_policy(policy):
    test_dense_local_complementation()


def _program(rnd, n, count):
    prog, gates = [], list(LGATE)
    for _ in range(count):
        r = rnd.random()
        if r < 0.4:
            i, j = rnd.sample(range(n), 2); prog.append((0, i, j, 0))
        elif r < 0.65:
            prog.append((1, rnd.randrange(n), rnd.randrange(3), rnd.random() < 0.5))
        elif r < 0.75:
            prog.append((2, rnd.randrange(n), 0, 0))
        elif r < 0.95:
            prog.append((3, rnd.randrange(n), rnd.randrange(6), 0))
        else:
            i, j = rnd.sample(range(n), 2); prog.append((4, i, j, 0))
    return prog


@pytest.mark.parametrize("seed", range(10))
def test_run_matches_calls(policy, seed):
    """The batch entry point makes exactly the moves of the per-op calls."""
    from array import array
    rnd = random.Random(1000 + seed)
    n = rnd.choice([3, 10, 70, 200])
    adj, codes = _random_state(rnd, n, rnd.choice([0.0, 0.05, 0.4]))
    prog = _program(rnd, n, 600)
    a, b = EulerSim(adj, codes), core.CoreSim(adj, codes)
    gates = [LGATE[g] for g in core.GATE_ORDER]
    for op, x, y, z in prog:
        if op == 0: a.cz(x, y)
        elif op == 1: a.measure(x, y, bool(z))
        elif op == 2: a.reframe(x)
        elif op == 3: a.apply_local(x, gates[y])
        else: a.toggle_edge(x, y)
    b.run(array("i", [int(t) for rec in prog for t in rec]))
    _same(a, b)


def test_run_rejects_bad_records():
    from array import array
    b = core.CoreSim([set(), set()], [2, 2])
    with pytest.raises(ValueError):
        b.run(array("i", [0, 0, 0, 0]))          # cz(0, 0)
    with pytest.raises(ValueError):
        b.run(array("i", [1, 5, 0, 0]))          # vertex out of range
    with pytest.raises(ValueError):
        b.run(array("i", [0, 0, 1]))             # not a multiple of 4


def test_rules_rejected():
    with pytest.raises(ValueError):
        core.CoreSim([set()], [2], rules="fast")
    with pytest.raises(ValueError):
        EulerSim([set()], [2], rules="fast")


def test_frame_property_roundtrip():
    b = core.CoreSim([{1}, {0}], [2, 2])
    b.set_frame(1, 12)
    assert b.f == [2, 12] and b.frame(1) == 12
    b.f = [8, 2]
    assert b.pair_codes() == [8, 2]


@pytest.mark.parametrize("call", [
    lambda: core.CoreSim([set(), set(), {0}], [2, 2]),       # adj longer than frame
    lambda: core.CoreSim([{1}, {0}], [2]),
    lambda: core.CoreSim([{1}, set()], [2, 2]),               # one-sided edge
    lambda: core.CoreSim([{0}], [2]),                          # loop
    lambda: core.CoreSim([{5}], [2]),                          # out of range
    lambda: core.CoreSim([set()], [7]),                        # (Y, Y): not a frame
    lambda: core.CoreSim([set()], [40]),
    lambda: core.set_policy(512, 128, 4),                      # inverted hysteresis
])
def test_constructor_and_policy_reject_bad_input(call):
    with pytest.raises(ValueError):
        call()


def test_methods_reject_bad_input():
    b = core.CoreSim([{1}, {0}], [2, 2])
    for call in (lambda: b.frame(2), lambda: b.frame(-1), lambda: b.degree(5),
                 lambda: b.has_edge(0, 9), lambda: b.get_row(-1), lambda: b.reframe(2),
                 lambda: b.measure(7, 0), lambda: b.cz(0, 3), lambda: b.toggle_edge(0, 2),
                 lambda: b.apply_local(4, LGATE["H"]), lambda: b.set_row(0, [5])):
        with pytest.raises(IndexError):
            call()
    for call in (lambda: b.set_frame(0, 300), lambda: b.add_vertex(300), lambda: b.cz(1, 1),
                 lambda: b.toggle_edge(1, 1), lambda: b.measure(0, 3),
                 lambda: b.set_row(0, [1, 1]), lambda: b.set_row(0, [0])):
        with pytest.raises(ValueError):
            call()
    assert b.f == [2, 2] and b.adj_sets() == [{1}, {0}]       # nothing half-applied
