# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Compiled counterpart of ``sim.EulerSim``: same rules, same tables, same choices.

The whole state lives in C++ (``_eulcore.hpp``): the frame is one byte per vertex and the
adjacency is hybrid row by row, a sorted int array while a vertex is sparse and a bitset
over the register once its degree is a sizeable fraction of it, so local complementation
is a sorted merge on sparse rows and a word-wise XOR on dense ones.

Every rule table is copied at import from ``frames`` (the machine-verified ones), and
every free choice (min-degree neighbour, ties by index) is made as in ``sim.py``, under
either rule set (``rules="lean"``, the default, or ``"classic"``), so the two cores
produce the same representative op by op (``tests/test_core.py`` checks this on random
streams).

``f`` is a property: reading it gives a fresh list of codes, assigning a whole list
replaces the frame, but ``sim.f[v] = c`` writes into that copy and is lost; use
``set_frame(v, c)``.  ``run(prog)`` executes a whole op stream without returning to
Python between ops (see ``Core::run`` for the record format).
"""
from libcpp cimport bool as cbool
from libcpp.vector cimport vector

from .sim import RULES
from .frames import (ID_PAIR, IPROD, LC_CENTER, LC_NEIGH, LGATE, PEND_HSH, PEND_SDG, RV_CENTER,
                     RV_NEIGH, VALID_PAIRS, XFOLD, ZFOLD)


cdef extern from "_eulcore.hpp" namespace "eul":
    cdef cppclass Tables:
        int rvc[36]
        int rvn[36]
        int lcc[36]
        int lcn[36]
        int zf[36]
        int xf[36]
        int lz[36]
        int iprod[36]
        int lgate[6][36]
        int id_pair, pend_sdg_x, pend_hsh_y

    Tables& tables()

    cdef cppclass Policy:
        int on_div, off_div, min_dense

    Policy& policy()

    cdef cppclass Graph:
        int n, W
        vector[int] deg
        vector[unsigned char] dense
        cbool has(int, int)
        void toggle(int, int)
        void collect(int, vector[int]&)
        void set_row(int, const vector[int]&)
        void rebalance(int)

    cdef cppclass Core:
        Graph g
        vector[unsigned char] f
        long long n_toggle, n_degenerate
        cbool classic
        void resize(int)
        int add_vertex(int)
        void apply_gate(int, int)
        void reframe(int)
        void measure(int, int, cbool)
        void cz(int, int)
        long long run(const int*, long long)


GATE_ORDER = ("H", "S", "SDG", "X", "Y", "Z")
_GATE_ID = {id(LGATE[g]): k for k, g in enumerate(GATE_ORDER)}


cdef void _fill(int* dst, list src):
    cdef int k
    for k in range(36):
        dst[k] = -1 if src[k] is None else src[k]


cdef bint _VALID[36]
for _k in range(36):
    _VALID[_k] = _k in VALID_PAIRS


cdef inline unsigned char _code(c) except? 0:
    """A frame code, checked: one of the 24 valid Eulerian codes."""
    if not (0 <= c < 36 and _VALID[<int>c]):
        raise ValueError(f"invalid frame code {c!r}")
    return <unsigned char>c


cdef Tables* _T = &tables()
_fill(_T.rvc, RV_CENTER)
_fill(_T.rvn, RV_NEIGH)
_fill(_T.lcc, LC_CENTER)
_fill(_T.lcn, LC_NEIGH)
_fill(_T.zf, ZFOLD)
_fill(_T.xf, XFOLD)
_fill(_T.lz, LGATE["Z"])
_fill(_T.iprod, [IPROD[p][q] for p in range(6) for q in range(6)])
for _k, _g in enumerate(GATE_ORDER):
    _fill(_T.lgate[_k], LGATE[_g])
_T.id_pair = ID_PAIR
_T.pend_sdg_x = PEND_SDG[0]
_T.pend_hsh_y = PEND_HSH[1]


def set_policy(int on_div=128, int off_div=512, int min_dense=4):
    """Density thresholds of the hybrid rows (benchmark knob): a row becomes a bitset when
    deg > n_cap/on_div and deg >= min_dense, and goes back below n_cap/off_div.  Needs
    off_div >= on_div >= 1 (else a row could flip on every update) and min_dense >= 1."""
    if not (1 <= on_div <= off_div and min_dense >= 1):
        raise ValueError("need 1 <= on_div <= off_div and min_dense >= 1")
    policy().on_div, policy().off_div, policy().min_dense = on_div, off_div, min_dense


cdef class CoreSim:
    """(G, L) held in C++: G as hybrid sorted-array / bitset rows, L as one byte per vertex."""
    cdef Core c

    def __init__(self, adj, pair_codes, rules="lean"):
        cdef int i, n
        cdef vector[int] row
        if rules not in RULES:
            raise ValueError(f"rules must be one of {RULES}")
        self.c.classic = rules == "classic"
        codes = [_code(c) for c in pair_codes]
        adj = [set(nb) for nb in adj]
        n = len(codes)
        if len(adj) != n:
            raise ValueError("adj and pair_codes must have one entry per vertex")
        for i, nb in enumerate(adj):
            for u in nb:
                if not 0 <= u < n or u == i or i not in adj[u]:
                    raise ValueError(f"bad edge {{{i}, {u}}}: out of range, loop or one-sided")
        self.c.resize(n)
        for i in range(n):
            self.c.f[i] = codes[i]
        for i, nb in enumerate(adj):
            row.clear()
            for u in sorted(nb):
                row.push_back(u)
            self.c.g.set_row(i, row)

    cdef inline int _v(self, Py_ssize_t v) except -1:
        """A vertex index, checked."""
        if v < 0 or v >= self.c.g.n:
            raise IndexError(f"vertex {v} out of range (n = {self.c.g.n})")
        return <int>v

    # ── frame ──────────────────────────────────────────────────────────────────
    @property
    def f(self) -> list:
        """Copy of the frame codes; assign a whole list to replace the frame."""
        return [c for c in self.c.f]

    @f.setter
    def f(self, codes):
        codes = list(codes)
        if len(codes) != <Py_ssize_t>self.c.f.size():
            raise ValueError("frame length must equal the vertex count")
        codes = [_code(c) for c in codes]
        for i, c in enumerate(codes):
            self.c.f[i] = c

    def frame(self, v) -> int:
        return self.c.f[self._v(v)]

    def set_frame(self, v, code):
        self.c.f[self._v(v)] = _code(code)

    @property
    def rules(self) -> str:
        return "classic" if self.c.classic else "lean"

    @property
    def n_toggle(self) -> int:
        return self.c.n_toggle

    @property
    def n_degenerate(self) -> int:
        return self.c.n_degenerate

    # ── graph access (the Python-facing API shared with EulerSim) ────────────────
    def add_vertex(self, code) -> int:
        return self.c.add_vertex(_code(code))

    def neighbors(self, i) -> set:
        return set(self.get_row(i))

    def degree(self, i) -> int:
        return self.c.g.deg[self._v(i)]

    def has_edge(self, i, j) -> bool:
        return self.c.g.has(self._v(i), self._v(j))

    def toggle_edge(self, i, j):
        if self._v(i) == self._v(j):
            raise ValueError("no self-loops")
        self.c.g.toggle(i, j)

    def get_row(self, i) -> list:
        """Neighbours of i, sorted (benchmark support: snapshot / restore a neighbourhood)."""
        cdef vector[int] row
        self.c.g.collect(self._v(i), row)
        return [u for u in row]

    def set_row(self, i, row):
        """Overwrite the neighbours of i with the strictly increasing iterable `row` of
        vertices other than i.  No symmetry check: restoring a snapshot goes row by row,
        and the caller must leave the graph symmetric before the next operation."""
        cdef vector[int] r
        cdef int prev = -1
        self._v(i)
        for u in row:
            if u <= prev or u == i:
                raise ValueError("row must be strictly increasing and must not contain i")
            r.push_back(self._v(u))
            prev = u
        self.c.g.set_row(i, r)

    def adj_sets(self) -> list:
        return [set(self.get_row(i)) for i in range(self.c.g.n)]

    @property
    def adj(self) -> list:
        """Copy of the adjacency as Python sets (read-only snapshot, O(n + m))."""
        return self.adj_sets()

    def dense_rows(self) -> int:
        """How many rows are currently held as bitsets."""
        cdef int k, c = 0
        for k in range(self.c.g.n):
            c += self.c.g.dense[k]
        return c

    # ── operations ──────────────────────────────────────────────────────────────
    def apply_local(self, v, table):
        """``table`` is one of ``frames.LGATE``'s entries (any 36-entry code map)."""
        self._v(v)
        g = _GATE_ID.get(id(table))
        if g is not None:
            self.c.apply_gate(v, g)
        else:
            self.c.f[v] = _code(table[self.c.f[v]])

    cpdef void reframe(self, int v) except *:
        self.c.reframe(self._v(v))

    cpdef void measure(self, int v, int ax, bint invert=False) except *:
        if not 0 <= ax <= 2:
            raise ValueError("ax must be 0, 1 or 2 (X, Y, Z)")
        self.c.measure(self._v(v), ax, invert)

    cpdef void cz(self, int i, int j) except *:
        if self._v(i) == self._v(j):
            raise ValueError("cz needs two distinct qubits")
        self.c.cz(i, j)

    def run(self, const int[::1] prog not None):
        """Execute a flat int32 array of 4-int records (op, a, b, c) without returning to
        Python between ops: 0 cz(a,b), 1 measure(a, axis b, invert c), 2 reframe(a),
        3 gate b on a (H S SDG X Y Z), 4 toggle edge (a,b).  Raises ValueError at the first
        malformed record (the records before it have run)."""
        if prog.shape[0] % 4:
            raise ValueError("program length must be a multiple of 4")
        cdef long long bad
        if prog.shape[0] == 0:
            return
        bad = self.c.run(&prog[0], prog.shape[0] // 4)
        if bad >= 0:
            raise ValueError(f"bad op record {bad}: {list(prog[4 * bad:4 * bad + 4])}")

    def pair_codes(self) -> list:
        return self.f
