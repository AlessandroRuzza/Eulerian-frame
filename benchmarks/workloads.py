#!/usr/bin/env python3
"""Application workloads for the in-place simulators: MBQC and all-photonic repeaters.

Each workload is a deterministic op stream (seeded) driven through the public
stream API shared by ``sim.EulerSim`` and ``_core.CoreSim``:
``cz``, ``measure``, ``apply_local``, ``add_vertex``.  Each run reports wall time,
the number of ops and a checksum of the final state (frame + edge set), so two
backends or two versions of a backend can be checked to produce the same state.

Workloads
---------
cluster2d   W x H 2D cluster built by CZs, then every qubit measured column by
            column in a random Pauli basis (Clifford MBQC on a full lattice).
stream2d    the same computation streamed: a register of 2W qubits, one column
            entangled while the previous one is measured, qubits recycled
            (measured qubits come back as |+>).  X/Y-heavy measurement pattern,
            so the frontier stays entangled across the W wires.
rhg         Raussendorf-Harrington-Goyal lattice (fault-tolerant MBQC), streamed
            layer by layer along z, every qubit measured in X (2% in Z: erasures).
            The surviving layer stays a surface-code state, so a good simulator
            keeps the graph sparse.
cubic3d     simple cubic 3D cluster streamed the same way (5% Z).  Here an X layer
            acts like an H + CZ layer, a scrambling Clifford circuit: the live
            layer becomes volume-law entangled and dense (stress test).
repeater    all-photonic repeater chain (Azuma et al.): N repeater graph states
            with 2m arms (K_2m core + one leaf per core qubit), linking Bell
            measurements between neighbouring arms (success prob. p, failure =
            Z on both photons), then per node one core qubit in X per side and
            all others in Z, in qubit index order.
emitter     each RGS grown around one emitter qubit (every core photon attached
            to the emitter, the core completed by CZs interleaved with emitter
            rotations, the emitter then measured out), then linked and measured
            out as in ``repeater``: the emitter is a high-degree hub.

Ops are generated up front (``Prog``), so timings exclude RNG and driver logic:
``batch`` runs the stream through ``CoreSim.run``, the other backends call one
method per op from Python.

Usage:
    workloads.py [--backends batch core classic py ref] [--scale 1] [--only rhg ...]
"""
from __future__ import annotations

import argparse
from array import array
import gc
import sys
import time
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eulsim.frames import ID_PAIR, LGATE   # noqa: E402
from eulsim.sim import EulerSim            # noqa: E402

X, Y, Z = 0, 1, 2
GH = 0                                   # gate ids: frames.LGATE order H S SDG X Y Z
GATES = [LGATE[g] for g in ("H", "S", "SDG", "X", "Y", "Z")]


class Prog:
    """An op stream on n qubits that start isolated in |+>: 4-int records
    (op, a, b, c) as in ``CoreSim.run``."""

    def __init__(self, n=0):
        self.n, self.ops = n, []

    def new(self):
        self.n += 1
        return self.n - 1

    def cz(self, i, j): self.ops.append((0, i, j, 0))
    def measure(self, v, ax, inv): self.ops.append((1, v, ax, int(inv)))
    def gate(self, v, g): self.ops.append((3, v, g, 0))

    def cnot(self, c, t):
        self.gate(t, GH); self.cz(c, t); self.gate(t, GH)


# ── workloads: each takes (rng, **size) and returns a Prog ───────────────────────

def cluster2d(rng, W, Hh):
    p = Prog(W * Hh)
    q = lambda x, y: x * W + y
    for x in range(Hh):
        for y in range(W):
            if y + 1 < W:
                p.cz(q(x, y), q(x, y + 1))
            if x + 1 < Hh:
                p.cz(q(x, y), q(x + 1, y))
    for x in range(Hh):
        for y in range(W):
            p.measure(q(x, y), rng.randrange(3), rng.random() < 0.5)
    return p


def stream2d(rng, W, L):
    p = Prog(2 * W)
    cur, nxt = list(range(W)), list(range(W, 2 * W))
    for y in range(W - 1):
        p.cz(cur[y], cur[y + 1])
    for _ in range(L):
        for y in range(W):                       # entangle the next column
            p.cz(cur[y], nxt[y])
            if y + 1 < W:
                p.cz(nxt[y], nxt[y + 1])
        for y in range(W):                       # measure the current one
            r = rng.random()
            ax = X if r < 0.45 else (Y if r < 0.85 else Z)
            p.measure(cur[y], ax, rng.random() < 0.5)
        cur, nxt = nxt, cur
    return p


def rhg(rng, L, T, pz=0.02):
    """Raussendorf-Harrington-Goyal lattice, foliated along z: qubits on the edges and
    faces of a cubic lattice (doubled coordinates with one or two odd entries), each face
    linked to its four edges.  Layer z+1 is entangled (in-plane, then to layer z) before
    layer z is measured in X (fraction pz in Z, erasures); qubits are recycled."""
    side = 2 * L + 1
    free, ops = [], Prog()

    def sites(z):
        return [(x, y) for x in range(side) for y in range(side)
                if (x & 1) + (y & 1) + (z & 1) in (1, 2)]

    def build(z):
        ids = {}
        for xy in sites(z):
            ids[xy] = free.pop() if free else ops.new()
        for (x, y), a in ids.items():
            for nb in ((x + 1, y), (x, y + 1)):
                b = ids.get(nb)
                if b is not None:
                    ops.cz(a, b)
        return ids

    cur = build(0)
    for z in range(T):
        nxt = build(z + 1)
        for xy, a in cur.items():
            b = nxt.get(xy)
            if b is not None:
                ops.cz(a, b)
        for a in cur.values():
            ops.measure(a, Z if rng.random() < pz else X, rng.random() < 0.5)
            free.append(a)
        cur = nxt
    return ops


def cubic3d(rng, Lx, T):
    n = Lx * Lx
    p = Prog(2 * n)
    cur, nxt = list(range(n)), list(range(n, 2 * n))

    def layer(lay):
        for x in range(Lx):
            for y in range(Lx):
                a = lay[x * Lx + y]
                if x + 1 < Lx:
                    p.cz(a, lay[(x + 1) * Lx + y])
                if y + 1 < Lx:
                    p.cz(a, lay[x * Lx + y + 1])
    layer(cur)
    for _ in range(T):
        layer(nxt)
        for k in range(n):
            p.cz(cur[k], nxt[k])
        for k in range(n):
            p.measure(cur[k], Z if rng.random() < 0.05 else X, rng.random() < 0.5)
        cur, nxt = nxt, cur
    return p


def _rgs(p, m):
    """RGS with 2m arms: complete core K_2m, one leaf per core qubit."""
    core = [p.new() for _ in range(2 * m)]
    leaf = [p.new() for _ in range(2 * m)]
    for i in range(2 * m):
        for j in range(i + 1, 2 * m):
            p.cz(core[i], core[j])
        p.cz(core[i], leaf[i])
    return core, leaf


def _emitted_rgs(p, m):
    """RGS emitted photon by photon from one emitter: each core photon hangs off the
    emitter, the core is completed through CZs interleaved with emitter rotations, the
    emitter is measured out, then one leaf per core photon."""
    e = p.new()
    core = []
    for _ in range(2 * m):
        ph = p.new(); p.cz(e, ph); core.append(ph)
    for k in range(2 * m):
        p.gate(e, GH)
        for c in core[k + 1:]:
            p.cz(core[k], c)
    p.measure(e, Z, False)
    leaf = []
    for c in core:
        lf = p.new(); p.cz(c, lf); leaf.append(lf)
    return core, leaf


def _bsm(p, rng, a, b, prob):
    """Linear-optics Bell measurement: success with prob. `prob`, else Z on both."""
    if rng.random() < prob:
        p.cnot(a, b)
        p.measure(a, X, rng.random() < 0.5); p.measure(b, Z, rng.random() < 0.5)
        return True
    p.measure(a, Z, rng.random() < 0.5); p.measure(b, Z, rng.random() < 0.5)
    return False


def _chain(p, rng, nodes, m, prob):
    """Link neighbouring nodes arm to arm, then per node the first core qubit of a
    successful arm per side in X and every other core qubit in Z, in index order."""
    N = len(nodes)
    oks = [([False] * m, [False] * m) for _ in range(N)]
    for r in range(N - 1):
        for j in range(m):
            ok = _bsm(p, rng, nodes[r][1][m + j], nodes[r + 1][1][j], prob)
            oks[r][1][j] = oks[r + 1][0][j] = ok
    for r in range(N):
        core = nodes[r][0]
        chosen = set()
        for side, ok in ((range(m), oks[r][0]), (range(m, 2 * m), oks[r][1])):
            for k in side:
                if ok[k - side.start]:
                    chosen.add(k); break
        for k in range(2 * m):
            p.measure(core[k], X if k in chosen else Z, rng.random() < 0.5)


def repeater(rng, N, m, prob=0.6):
    p = Prog()
    nodes = [_rgs(p, m) for _ in range(N)]
    _chain(p, rng, nodes, m, prob)
    return p


def emitter(rng, N, m, prob=0.6):
    p = Prog()
    nodes = [_emitted_rgs(p, m) for _ in range(N)]
    _chain(p, rng, nodes, m, prob)
    return p


# (name, fn, size kwargs at scale 1)
WORKLOADS = [
    ("cluster2d", cluster2d, [dict(W=32, Hh=32), dict(W=64, Hh=64), dict(W=128, Hh=128)]),
    ("stream2d", stream2d, [dict(W=16, L=2000), dict(W=64, L=500), dict(W=256, L=100)]),
    ("rhg", rhg, [dict(L=4, T=200), dict(L=8, T=50), dict(L=16, T=12)]),
    ("cubic3d", cubic3d, [dict(Lx=8, T=200), dict(Lx=16, T=50), dict(Lx=32, T=12)]),
    ("repeater", repeater, [dict(N=64, m=8), dict(N=16, m=32), dict(N=4, m=128)]),
    ("emitter", emitter, [dict(N=64, m=8), dict(N=16, m=32), dict(N=4, m=128)]),
]


def checksum(sim) -> int:
    f, h = sim.f, 0
    for v, nb in enumerate(sim.adj_sets()):
        h = (h * 1000003 + f[v] * 7919 + sum(nb) * 31 + len(nb)) & 0xFFFFFFFFFFFF
    return h


def calls(sim, ops):
    cz, ms, gt = sim.cz, sim.measure, sim.apply_local
    for op, a, b, c in ops:
        if op == 0: cz(a, b)
        elif op == 1: ms(a, b, c)
        else: gt(a, GATES[b])


def backends(names):
    """name -> (factory(n), batch?, rules)."""
    out = {}
    for b in names:
        if b in ("py", "pyclassic"):
            r = "classic" if b == "pyclassic" else "lean"
            out[b] = (lambda n, r=r: EulerSim(*_empty(n), rules=r), False, r)
        elif b in ("core", "batch", "classic"):
            from eulsim._core import CoreSim
            r = "classic" if b == "classic" else "lean"
            out[b] = (lambda n, r=r: CoreSim(*_empty(n), rules=r), b != "core", r)
        elif b == "ref":                         # frozen earlier build, if present
            from eulsim._core_ref import CoreSim as Ref
            out[b] = (lambda n: Ref(*_empty(n)), False, "ref")
    return out


def _empty(n):
    return [set() for _ in range(n)], [ID_PAIR] * n


def run(names, only, reps, budget, scale):
    bk = backends(names)
    print(f"{'workload':<10}{'size':<16}{'ops':>9}  " +
          "".join(f"{b + ' [ms]':>14}{'ns/op':>9}" for b in bk) + "  check")
    for wname, fn, sizes in WORKLOADS:
        if only and wname not in only:
            continue
        for size in sizes:
            size = {k: (max(1, int(v * scale)) if k in ("T", "L", "N") else v)
                    for k, v in size.items()}
            prog = fn(Random(f"{wname}-{size}"), **size)
            flat = array("i", [t for rec in prog.ops for t in rec])
            nops = len(prog.ops)
            cells, sums = [], {}               # checksums per rule set
            for b, (make, batch, rules) in bk.items():
                best = float("inf")
                for _ in range(reps):
                    sim = make(prog.n)
                    gc.collect(); gc.disable()
                    t0 = time.perf_counter()
                    if batch:
                        sim.run(flat)
                    else:
                        calls(sim, prog.ops)
                    dt = time.perf_counter() - t0
                    gc.enable()
                    best = min(best, dt)
                    if dt > budget:
                        break
                sums.setdefault(rules, set()).add(checksum(sim))
                cells.append(f"{best * 1e3:>14.1f}{best * 1e9 / nops:>9.0f}")
            sz = ",".join(f"{v}" for v in size.values())
            print(f"{wname:<10}{sz:<16}{nops:>9}  " + "".join(cells) +
                  ("  ok" if all(len(x) == 1 for x in sums.values()) else f"  MISMATCH {sums}"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", nargs="+", default=["batch", "core", "classic"],
                    help="batch (CoreSim.run, lean rules), core (CoreSim per call), "
                         "classic (CoreSim.run, classic rules), py / pyclassic "
                         "(EulerSim), ref (an older build saved as eulsim/_core_ref)")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiplies the stream lengths (T, L, N)")
    a = ap.parse_args()
    run(a.backends, a.only, a.reps, a.budget, a.scale)
