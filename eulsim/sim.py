"""In-place stateful simulator over the Eulerian frame.

The functional core (``graph_ops``, ``gates``) copies its inputs, because the
HTTP server is stateless and every request carries a whole state.  A long
operation *stream* — a benchmark, a protocol run — wants the opposite: one
register, mutated in place, no allocation per op.  This class is that variant,
and the direct counterpart of the ``graphsim`` backends, which are in-place for
the same reason.

Two rule sets, picked per instance with ``rules=``; both give the same physical
state, they differ in the representative (G, L) they keep and in what it costs:

``"classic"``  the algorithms documented in ``graph_ops`` and ``gates``; only the
    calling convention differs.  ``benchmarks/bench_frames.py --selftest`` runs
    it against the functional core op by op, so the two cannot drift apart.
``"lean"`` (default)  two changes that keep the graph sparser and skip local
    complementations:
    * CZ onto a Z-aligned end is a controlled Pauli on the graph state, applied
      as O(deg) edge toggles (``_cz_onto``), instead of re-framing to Z first;
    * an X-pending measurement leaves pivot_vb(G) - v rather than tau_b of it.
    ``tests/test_stream_physics.py`` checks both against a dense state vector.

The measured vertex is kept and reset to |+> rather than deleted, so the
register size stays fixed along a stream.
"""
from __future__ import annotations

from .frames import (
    ID_PAIR,
    IPROD,
    LC_CENTER,
    LC_NEIGH,
    LGATE,
    PAIR_TO_MAT,
    PEND_HSH,
    PEND_SDG,
    RV_CENTER,
    RV_NEIGH,
    XFOLD,
    ZFOLD,
)
from .graph_ops import lc_inplace, toggle_edge

LZ = LGATE["Z"]
RULES = ("lean", "classic")


class EulerSim:
    """(G, L) with G as adjacency sets and L as one Eulerian code per vertex.
    Every frame update is one table read, every semantic test an integer
    compare."""

    def __init__(self, adj: list[set], pair_codes: list[int], rules: str = "lean"):
        if rules not in RULES:
            raise ValueError(f"rules must be one of {RULES}")
        self.adj = [set(s) for s in adj]
        self.f = list(pair_codes)
        self.n_toggle = self.n_degenerate = 0
        self.classic = rules == "classic"

    @property
    def rules(self) -> str:
        return "classic" if self.classic else "lean"

    # -- graph access (the API shared with the compiled ``_core.CoreSim``) --
    def add_vertex(self, code: int) -> int:
        self.adj.append(set())
        self.f.append(code)
        return len(self.f) - 1

    def neighbors(self, i: int) -> set:
        return set(self.adj[i])

    def degree(self, i: int) -> int:
        return len(self.adj[i])

    def has_edge(self, i: int, j: int) -> bool:
        return j in self.adj[i]

    def toggle_edge(self, i: int, j: int) -> None:
        toggle_edge(self.adj, i, j)

    def adj_sets(self) -> list[set]:
        return [set(s) for s in self.adj]

    # -- single-qubit physical gate (left composition) --
    def apply_local(self, v: int, table: list) -> None:
        """``table`` is one of ``frames.LGATE``'s entries."""
        self.f[v] = table[self.f[v]]

    # -- re-framing move R_v --
    def reframe(self, v: int) -> None:
        f, rvn = self.f, RV_NEIGH
        f[v] = RV_CENTER[f[v]]
        for u in self.adj[v]:
            f[u] = rvn[f[u]]
        lc_inplace(self.adj, v)

    # -- the directed move R_v^-1 used by the CZ reduction --
    def _lc_step(self, v: int) -> None:
        f, lcn = self.f, LC_NEIGH
        for u in self.adj[v]:
            f[u] = lcn[f[u]]
        f[v] = LC_CENTER[f[v]]
        lc_inplace(self.adj, v)

    # -- Pauli measurement via the reduction chain X -> Y -> Z --
    def measure(self, v: int, ax: int, invert: bool = False) -> None:
        """``ax`` is 0, 1 or 2 for X, Y, Z.

        A measurement pending on the X axis goes through a neighbour b: R_b, R_v, delete
        v.  The lean rules then apply R_b once more, which leaves pivot_vb(G) - v (the
        Anders-Briegel / Hein graph) instead of tau_b of it: that tau_b complements the
        whole new neighbourhood of b, and on lattices it is what makes the graph fill
        in."""
        f, adj = self.f, self.adj
        b = -1
        wc, wn = divmod(f[v], 6)
        if wc % 3 == ax:                                 # transport: direct read
            sig, q = wc // 3, 0
        elif wn % 3 == ax:
            sig, q = wn // 3, 2
        else:
            wy = IPROD[wc][wn]
            sig, q = wy // 3, 1
        if q == 0:                                       # pending on the X axis
            if not adj[v]:                               # deterministic
                f[v] = ID_PAIR
                return
            b = min(adj[v], key=lambda j: (len(adj[j]), j))
            self.reframe(b)
            t = PEND_SDG[0]
            sig ^= t // 3; q = t % 3
        if q == 1:                                       # pending on the Y axis
            self.reframe(v)
            t = PEND_HSH[1]
            sig ^= t // 3; q = t % 3
        if sig ^ (1 if invert else 0):                   # Z-deletion correction
            zf = ZFOLD
            for u in adj[v]:
                f[u] = zf[f[u]]
        for u in adj[v]:
            adj[u].discard(v)
        adj[v].clear()
        f[v] = ID_PAIR
        if b >= 0 and not self.classic:
            self.reframe(b)

    # -- CZ: the Eulerian-frame rule (gates.apply_cz) --
    def _zalign(self, a: int, other: int, may_use_other: bool) -> bool:
        f, adj = self.f, self.adj
        if f[a] % 6 in (2, 5):                           # w^N_a on the Z axis
            return True
        if (f[a] // 6) % 3 == 2:                         # w^C_a on the Z axis
            nb = [u for u in adj[a] if u != other]
            if not nb and may_use_other and other in adj[a]:
                nb = [other]
            if not nb:
                return False
            self._lc_step(min(nb, key=lambda u: (len(adj[u]), u)))
        self._lc_step(a)
        return True

    def _cz_degenerate(self, i: int, j: int, stuck: int) -> None:
        f = self.f
        other = j if stuck == i else i
        neg = f[stuck] // 18 == 1                        # sign of w^C_stuck
        if self.adj[stuck]:                              # N(stuck) = {other}
            neg ^= f[other] % 6 == 5
            if not neg:                                  # +Z_iZ_j: CZ = Z_i
                f[i] = LZ[f[i]]
        elif neg:                                        # -Z_stuck
            f[other] = LZ[f[other]]

    def _cz_onto(self, a: int, b: int) -> None:
        """CZ(a, b) when w^N_b is on the Z axis, in O(deg a), no local complementation.

        With Q = L_a† Z_a L_a = ±P (P in X, Y, Z) and L_b† Z_b L_b = s Z_b, conjugating
        CZ through the frame gives  Q_a^[s<0] (|0><0|_b + |1><1|_b Q_a),  a Q_a controlled
        by b.  On the graph state X_a|G> = Z_N(a)|G> and Y_a|G> = -i Z_a Z_N(a)|G>, so the
        controlled Pauli is a product of CZ_bu, u in T, times diag(1, c) on b:
            P = Z:  T = {a}                c = ±1
            P = X:  T = N(a) - {b}         c = ±1, sign flipped when b in N(a)
            P = Y:  T = N[a] - {b}         c = ±i, sign flipped when b in N(a)
        Each CZ_bu on a graph state toggles the edge bu; diag(1, c) and Q_a fold into the
        frames of b and a.  For P = Z this is the plain edge toggle."""
        f, adj = self.f, self.adj
        wc, wn = divmod(f[a], 6)
        if wn % 3 == 2:
            p, sig = 2, wn // 3
        elif wc % 3 == 2:
            p, sig = 0, wc // 3
        else:
            p, sig = 1, IPROD[wc][wn] // 3
        if p == 2:
            t, ph = [a], 2 * sig                         # c = i^ph
        else:
            t = [u for u in adj[a] if u != b]
            ph = 2 * sig + (2 if b in adj[a] else 0)
            if p == 1:
                t.append(a)
                ph += 3                                  # -i
        for u in t:
            toggle_edge(adj, b, u)
        ph %= 4
        if ph:
            f[b] = (RV_NEIGH, ZFOLD, LC_NEIGH)[ph - 1][f[b]]     # ·S, ·Z, ·S†
        if f[b] % 6 == 5:                                # s = -1: fold Q into a
            if p != 2:
                f[a] = XFOLD[f[a]]
            if p != 0:
                f[a] = ZFOLD[f[a]]

    def cz(self, i: int, j: int) -> None:
        """Physical CZ.  If either end has w^N on the Z axis, ``_cz_onto`` it in O(deg).
        Otherwise one end is first brought there by local complementation: a vertex
        whose w^C is off the Z axis needs one (at itself; the lower degree of the two is
        chosen, ties to i), else i is aligned as by ``_zalign`` (neighbour, then i), with
        the degenerate fallback when i has no usable neighbour."""
        if self.classic:
            return self._cz_classic(i, j)
        f, adj = self.f, self.adj
        if f[j] % 6 in (2, 5):
            self.n_toggle += 1
            self._cz_onto(i, j)
            return
        if f[i] % 6 in (2, 5):
            self.n_toggle += 1
            self._cz_onto(j, i)
            return
        ci, cj = (f[i] // 6) % 3 != 2, (f[j] // 6) % 3 != 2  # aligned by one LC
        if ci or cj:
            x = i if ci and (not cj or len(adj[i]) <= len(adj[j])) else j
            self._lc_step(x)
            self.n_toggle += 1
            self._cz_onto(j if x == i else i, x)
            return
        if not self._zalign(i, j, True):
            self.n_degenerate += 1
            self._cz_degenerate(i, j, i)
            return
        self.n_toggle += 1
        self._cz_onto(j, i)

    def _cz_classic(self, i: int, j: int) -> None:
        """gates.apply_cz: re-frame both ends to the Z axis, then toggle the edge."""
        if not self._zalign(i, j, True):
            self.n_degenerate += 1
            self._cz_degenerate(i, j, i)
            return
        if not self._zalign(j, i, False):
            self.n_degenerate += 1
            self._cz_degenerate(i, j, j)
            return
        self.n_toggle += 1
        f = self.f
        toggle_edge(self.adj, i, j)
        wni, wnj = f[i] % 6, f[j] % 6
        if wni == 5:                                     # w^N_i = -Z
            f[j] = ZFOLD[f[j]]
        if wnj == 5:
            f[i] = ZFOLD[f[i]]

    def pair_codes(self) -> list[int]:
        return list(self.f)

    def matrices(self) -> list[list[float]]:
        """The frame as 8-float matrices (display / wire)."""
        return [list(PAIR_TO_MAT[c]) for c in self.f]
