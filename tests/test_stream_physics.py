"""The stream simulators against a dense state vector, op by op.

Random streams of CZ, Pauli measurements (forced outcome, measured qubit reset to |+>),
re-framings and local gates run on ``sim.EulerSim`` (and the compiled core when built)
and on a plain numpy state vector; after every op |G, L> must equal the vector up to a
global phase.  This checks the physics of the rules, not just agreement between cores.
"""
import random

import numpy as np
import pytest

from eulsim.frames import LGATE, PAIR_TO_MAT, VALID_PAIRS
from eulsim.sim import EulerSim

try:
    from eulsim._core import CoreSim
    CLASSES = [EulerSim, CoreSim]
except ImportError:
    CLASSES = [EulerSim]

S2 = 2 ** -0.5
GM = {
    "H": np.array([[S2, S2], [S2, -S2]]), "S": np.diag([1, 1j]), "SDG": np.diag([1, -1j]),
    "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}
PAULI = [GM["X"], GM["Y"], GM["Z"]]
PLUS = np.array([S2, S2])


def apply1(psi, n, q, m):
    """m on qubit q; bit q of the basis index is qubit q (as statevector.py)."""
    t = psi.reshape(1 << (n - q - 1), 2, 1 << q)
    return np.einsum("ab,xby->xay", m, t).reshape(-1)


def cz(psi, n, i, j):
    idx = np.arange(1 << n)
    return psi * np.where(((idx >> i) & 1) & ((idx >> j) & 1), -1, 1)


def state(adj, frame):
    n = len(frame)
    psi = np.full(1 << n, (1 << n) ** -0.5, dtype=complex)
    for i in range(n):
        for j in adj[i]:
            if i < j:
                psi = cz(psi, n, i, j)
    for q, c in enumerate(frame):
        m = PAIR_TO_MAT[c]
        psi = apply1(psi, n, q, np.array([[m[0] + 1j * m[1], m[2] + 1j * m[3]],
                                          [m[4] + 1j * m[5], m[6] + 1j * m[7]]]))
    return psi


def measure(psi, n, v, ax, invert):
    """Project qubit v on the (-1)^invert eigenspace of the Pauli (the other one when that
    is empty: deterministic outcome), then reset v to |+>."""
    w, vecs = np.linalg.eigh(PAULI[ax])
    for want in ((-1 if invert else 1), (1 if invert else -1)):
        e = vecs[:, int(np.argmin(abs(w - want)))]
        t = psi.reshape(1 << (n - v - 1), 2, 1 << v)
        rest = np.einsum("b,xby->xy", e.conj(), t)
        if np.linalg.norm(rest) > 1e-9:
            rest /= np.linalg.norm(rest)
            return np.einsum("a,xy->xay", PLUS, rest).reshape(-1)
    raise AssertionError("empty projection")


def same_ray(a, b):
    return abs(abs(np.vdot(a, b)) - 1) < 1e-8


def _rand(rnd, n, p):
    adj = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rnd.random() < p:
                adj[i].add(j); adj[j].add(i)
    return adj, [rnd.choice(VALID_PAIRS) for _ in range(n)]


@pytest.mark.parametrize("rules", ["lean", "classic"])
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
@pytest.mark.parametrize("seed", range(40))
def test_stream_matches_state_vector(cls, seed, rules):
    rnd = random.Random(seed)
    n = rnd.choice([2, 3, 4, 6, 7])
    adj, codes = _rand(rnd, n, rnd.choice([0.0, 0.3, 0.7]))
    sim, psi = cls(adj, codes, rules), state(adj, codes)
    names = list(GM)
    for _ in range(120):
        r = rnd.random()
        if r < 0.45 and n >= 2:
            i, j = rnd.sample(range(n), 2)
            sim.cz(i, j); psi = cz(psi, n, i, j)
        elif r < 0.6:
            v, ax, inv = rnd.randrange(n), rnd.randrange(3), rnd.random() < 0.5
            sim.measure(v, ax, inv); psi = measure(psi, n, v, ax, inv)
        elif r < 0.7:
            sim.reframe(rnd.randrange(n))                # state-preserving
        else:
            v, g = rnd.randrange(n), rnd.choice(names)
            sim.apply_local(v, LGATE[g]); psi = apply1(psi, n, v, GM[g])
        assert same_ray(state(sim.adj_sets(), sim.f), psi)
