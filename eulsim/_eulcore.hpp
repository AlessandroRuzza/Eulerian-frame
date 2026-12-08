// Compiled Eulerian-frame core: graph + frame + the stream operations, in C++.
//
// Same rules, same tables, same free choices as sim.EulerSim (min-degree neighbour, ties
// by index), so the two produce the same representative op by op.  Wrapped by _core.pyx.
//
// Adjacency is hybrid, row by row: a row is a sorted int array while the vertex is sparse
// and a bitset over the register once its degree passes a fraction of the register size
// (hysteresis on the way back).  Local complementation tau_v then costs, per neighbour u,
//   v sparse, u sparse:  a merge, O(deg u + deg v)
//   v sparse, u dense:   deg v bit flips
//   v dense:             one word-wise XOR of the two rows, O(n / 64)
// so dense neighbourhoods (volume-law states: deep MBQC, repeater cores) pay O(deg v * n/64)
// for an LC instead of O(deg v * (deg u + deg v)), and sparse ones keep the merge.
#pragma once

#include <algorithm>
#include <initializer_list>
#include <iterator>
#include <cstdint>
#include <vector>

namespace eul {

using u64 = std::uint64_t;

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static inline int popc(u64 x) { return (int)__popcnt64(x); }
static inline int ctz(u64 x) { unsigned long i; _BitScanForward64(&i, x); return (int)i; }
#else
static inline int popc(u64 x) { return __builtin_popcountll(x); }
static inline int ctz(u64 x) { return __builtin_ctzll(x); }
#endif

struct Tables {
    int rvc[36], rvn[36], lcc[36], lcn[36], zf[36], xf[36], lz[36], iprod[36];
    int lgate[6][36];   // H, S, SDG, X, Y, Z  (frames.LGATE order)
    int id_pair, pend_sdg_x, pend_hsh_y;
};

inline Tables& tables() {
    static Tables t;
    return t;
}

// Density policy: a row turns into a bitset when deg * on_div > 64 * W (W words per bitset
// row, 64 * W >= n) and deg >= min_dense, and back into a sorted array when
// deg * off_div < 64 * W.  With on_div = 128 a bitset row holds at most 4x the bytes of
// the sorted array it replaces, and an XOR of W words beats a merge of ~deg ints well
// before that (benchmarks/workloads.py, swept over on_div 16..256).
struct Policy {
    int on_div = 128;
    int off_div = 512;
    int min_dense = 4;
};

inline Policy& policy() {
    static Policy p;
    return p;
}

class Graph {
public:
    int n = 0;
    int W = 0;  // words per dense row (capacity = 64 * W >= n)
    std::vector<std::vector<int>> sp;  // sorted neighbours (rows that are not dense)
    std::vector<std::vector<u64>> bs;  // bitsets (dense rows)
    std::vector<unsigned char> dense;
    std::vector<int> deg;
    std::vector<int> mbuf;  // merge scratch

    void resize(int m) {
        n = m;
        sp.resize(m);
        bs.resize(m);
        dense.resize(m, 0);
        deg.resize(m, 0);
        if (64 * W < m) {
            int nw = std::max((m + 63) / 64, 2 * W);
            for (int v = 0; v < (int)bs.size(); ++v)
                if (dense[v]) bs[v].resize(nw, 0);
            W = nw;
        }
    }

    int add_vertex() {
        resize(n + 1);
        return n - 1;
    }

    // ── row primitives ─────────────────────────────────────────────────────
    bool has(int i, int j) const {
        if (dense[i]) return (bs[i][j >> 6] >> (j & 63)) & 1;
        const std::vector<int>& a = sp[i];
        auto it = std::lower_bound(a.begin(), a.end(), j);
        return it != a.end() && *it == j;
    }

    // set / clear one directed entry; returns whether it changed
    void flip1(int i, int j) {
        if (dense[i]) {
            u64& w = bs[i][j >> 6];
            u64 b = u64(1) << (j & 63);
            deg[i] += (w & b) ? -1 : 1;
            w ^= b;
            return;
        }
        std::vector<int>& a = sp[i];
        auto it = std::lower_bound(a.begin(), a.end(), j);
        if (it != a.end() && *it == j) {
            a.erase(it);
            --deg[i];
        } else {
            a.insert(it, j);
            ++deg[i];
        }
    }

    void erase1(int i, int j) {
        if (dense[i]) {
            u64& w = bs[i][j >> 6];
            u64 b = u64(1) << (j & 63);
            if (w & b) {
                w ^= b;
                --deg[i];
            }
            return;
        }
        std::vector<int>& a = sp[i];
        auto it = std::lower_bound(a.begin(), a.end(), j);
        if (it != a.end() && *it == j) {
            a.erase(it);
            --deg[i];
        }
    }

    void toggle(int i, int j) {
        flip1(i, j);
        flip1(j, i);
        rebalance(i);
        rebalance(j);
    }

    // sorted neighbour list of v into out (cleared first)
    void collect(int v, std::vector<int>& out) const {
        out.clear();
        if (!dense[v]) {
            out.assign(sp[v].begin(), sp[v].end());
            return;
        }
        out.reserve(deg[v]);
        const u64* w = bs[v].data();
        for (int k = 0; k < W; ++k) {
            u64 x = w[k];
            while (x) {
                out.push_back(k * 64 + ctz(x));
                x &= x - 1;
            }
        }
    }

    void clear_row(int v) {
        if (dense[v]) {
            std::vector<u64>().swap(bs[v]);
            dense[v] = 0;
        }
        sp[v].clear();
        deg[v] = 0;
    }

    void set_row(int v, const std::vector<int>& row) {  // sorted, no symmetry check
        if (dense[v]) {
            std::vector<u64>().swap(bs[v]);
            dense[v] = 0;
        }
        sp[v] = row;
        deg[v] = (int)row.size();
        rebalance(v);
    }

    // ── representation switches ────────────────────────────────────────────
    bool want_dense(int d) const {
        const Policy& p = policy();
        return d >= p.min_dense && (long long)d * p.on_div > 64LL * W;
    }
    bool want_sparse(int d) const {
        const Policy& p = policy();
        return d < p.min_dense / 2 || (long long)d * p.off_div < 64LL * W;
    }

    void to_dense(int v) {
        if (dense[v]) return;
        std::vector<u64> b(W, 0);
        for (int u : sp[v]) b[u >> 6] |= u64(1) << (u & 63);
        bs[v].swap(b);
        std::vector<int>().swap(sp[v]);
        dense[v] = 1;
    }

    void to_sparse(int v) {
        if (!dense[v]) return;
        std::vector<int> a;
        collect(v, a);
        sp[v].swap(a);
        std::vector<u64>().swap(bs[v]);
        dense[v] = 0;
    }

    void rebalance(int v) {
        if (dense[v]) {
            if (want_sparse(deg[v])) to_sparse(v);
        } else if (want_dense(deg[v])) {
            to_dense(v);
        }
    }

    // ── row XOR: N(u) ^= mask \ {skip} ─────────────────────────────────────────
    // ml is the mask as a sorted list; mb, when given, the same mask as a bitset of W
    // words (worth it for big masks: the row then goes dense and takes a word-wise XOR).
    void xor_row(int u, const std::vector<int>& ml, const u64* mb, int skip) {
        if (mb) {
            to_dense(u);
            u64* ru = bs[u].data();
            int c = 0;
            for (int k = 0; k < W; ++k) {
                u64 x = ru[k] ^ mb[k];
                ru[k] = x;
                c += popc(x);
            }
            deg[u] = c;
            if (skip >= 0 && ((mb[skip >> 6] >> (skip & 63)) & 1)) {
                u64 m = u64(1) << (skip & 63);
                deg[u] += (ru[skip >> 6] & m) ? -1 : 1;
                ru[skip >> 6] ^= m;
            }
        } else if (dense[u]) {
            u64* ru = bs[u].data();
            int d = deg[u];
            for (int w : ml) {
                if (w == skip) continue;
                u64 b = u64(1) << (w & 63);
                d += (ru[w >> 6] & b) ? -1 : 1;
                ru[w >> 6] ^= b;
            }
            deg[u] = d;
        } else {
            const std::vector<int>& a = sp[u];
            const int na = (int)a.size(), nn = (int)ml.size();
            mbuf.clear();
            mbuf.reserve(na + nn);
            int i = 0, k = 0;
            while (i < na && k < nn) {
                int x = a[i], y = ml[k];
                if (y == skip) { ++k; continue; }
                if (x < y) { mbuf.push_back(x); ++i; }
                else if (y < x) { mbuf.push_back(y); ++k; }
                else { ++i; ++k; }
            }
            while (i < na) mbuf.push_back(a[i++]);
            for (; k < nn; ++k)
                if (ml[k] != skip) mbuf.push_back(ml[k]);
            sp[u].swap(mbuf);
            deg[u] = (int)sp[u].size();
        }
        rebalance(u);
    }

    // a bitset copy of the sorted list ml when it is big enough to be worth one
    const u64* mask_bits(const std::vector<int>& ml, std::vector<u64>& store) const {
        if (!want_dense((int)ml.size())) return nullptr;
        store.assign(W, 0);
        for (int w : ml) store[w >> 6] |= u64(1) << (w & 63);
        return store.data();
    }

    // ── local complementation: N(u) ^= N(v) \ {u} for every u in N(v) ─────────
    // nb must be the sorted N(v) (callers already hold it for the frame update).
    void lc(int v, const std::vector<int>& nb) {
        if (nb.size() < 2) return;
        const u64* mb = dense[v] ? bs[v].data() : nullptr;  // row v is not touched
        for (int u : nb) xor_row(u, nb, mb, u);
    }

    // toggle the edges {b, u} for every u in the sorted list t (b not in t)
    void toggle_star(int b, const std::vector<int>& t) {
        if (t.empty()) return;
        if (dense[b]) {
            u64* rb = bs[b].data();
            int d = deg[b];
            for (int u : t) {
                u64 m = u64(1) << (u & 63);
                d += (rb[u >> 6] & m) ? -1 : 1;
                rb[u >> 6] ^= m;
            }
            deg[b] = d;
        } else {
            const std::vector<int>& a = sp[b];
            const int na = (int)a.size(), nt = (int)t.size();
            mbuf.clear();
            mbuf.reserve(na + nt);
            int i = 0, k = 0;
            while (i < na && k < nt) {
                int x = a[i], y = t[k];
                if (x < y) { mbuf.push_back(x); ++i; }
                else if (y < x) { mbuf.push_back(y); ++k; }
                else { ++i; ++k; }
            }
            while (i < na) mbuf.push_back(a[i++]);
            while (k < nt) mbuf.push_back(t[k++]);
            sp[b].swap(mbuf);
            deg[b] = (int)sp[b].size();
        }
        rebalance(b);
        for (int u : t) { flip1(u, b); rebalance(u); }
    }

    int min_neighbor(int a, int skip) const {
        int best = -1, bd = 0;
        auto visit = [&](int u) {
            if (u == skip) return;
            int d = deg[u];
            if (best < 0 || d < bd) { best = u; bd = d; }
        };
        if (!dense[a]) {
            for (int u : sp[a]) visit(u);
        } else {
            const u64* w = bs[a].data();
            for (int k = 0; k < W; ++k) {
                u64 x = w[k];
                while (x) { visit(k * 64 + ctz(x)); x &= x - 1; }
            }
        }
        return best;
    }
};

class Core {
public:
    Graph g;
    std::vector<unsigned char> f;
    long long n_toggle = 0, n_degenerate = 0;
    bool classic = false;  // rules: false = "lean", true = "classic" (see sim.py)
    std::vector<int> nb;  // scratch: N(v) of the move in progress

    void resize(int m) {
        g.resize(m);
        f.resize(m, (unsigned char)tables().id_pair);
    }

    int add_vertex(int code) {
        int v = g.add_vertex();
        f.push_back((unsigned char)code);
        return v;
    }

    void apply_gate(int v, int gate) { f[v] = (unsigned char)tables().lgate[gate][f[v]]; }

    // re-framing move R_v
    void reframe(int v) {
        const Tables& t = tables();
        f[v] = (unsigned char)t.rvc[f[v]];
        g.collect(v, nb);
        for (int u : nb) f[u] = (unsigned char)t.rvn[f[u]];
        g.lc(v, nb);
    }

    // the directed move R_v^-1 used by the CZ reduction
    void lc_step(int v) {
        const Tables& t = tables();
        g.collect(v, nb);
        for (int u : nb) f[u] = (unsigned char)t.lcn[f[u]];
        f[v] = (unsigned char)t.lcc[f[v]];
        g.lc(v, nb);
    }

    // Pauli measurement via the reduction chain X -> Y -> Z; ax in {0,1,2}
    void measure(int v, int ax, bool invert) {
        const Tables& t = tables();
        int code = f[v], wc = code / 6, wn = code % 6, sig, q;
        if (wc % 3 == ax) { sig = wc / 3; q = 0; }
        else if (wn % 3 == ax) { sig = wn / 3; q = 2; }
        else { int wy = t.iprod[6 * wc + wn]; sig = wy / 3; q = 1; }
        if (q == 0 && classic) {
            if (g.deg[v] == 0) { f[v] = (unsigned char)t.id_pair; return; }
            reframe(g.min_neighbor(v, -1));
            sig ^= t.pend_sdg_x / 3; q = t.pend_sdg_x % 3;
        }
        if (q == 0) {
            if (g.deg[v] == 0) { f[v] = (unsigned char)t.id_pair; return; }
            sig ^= t.pend_sdg_x / 3 ^ t.pend_hsh_y / 3;  // the chain X -> Y -> Z
            measure_pivot(v, g.min_neighbor(v, -1), (sig ^ (invert ? 1 : 0)) != 0);
            return;
        }
        if (q == 1) {
            reframe(v);
            sig ^= t.pend_hsh_y / 3; q = t.pend_hsh_y % 3;
        }
        g.collect(v, nb);
        if (sig ^ (invert ? 1 : 0))
            for (int u : nb) f[u] = (unsigned char)t.zf[f[u]];
        for (int u : nb) { g.erase1(u, v); g.rebalance(u); }
        g.clear_row(v);
        f[v] = (unsigned char)t.id_pair;
    }

    // X-pending measurement of v through its neighbour b in one pass: the net effect of
    // R_b, R_v, Z-deletion of v (Z-fold on its neighbours when zfold), R_b, as in
    // sim.EulerSim.measure.  The graph is pivot_vb(G) - v: with A = N(v)-b, B = N(b)-v,
    //   u in A-B:  N(u) ^= B + {b, v}     u in B-A:  N(u) ^= A + {b}
    //   u in A&B:  N(u) ^= (A^B) + {v}    N(b) = A,  N(v) = {}
    // and each class gets the frame folds of the moves it took part in.
    std::vector<int> pa, pb, c1, c2, c3, m1, m2, m3;
    std::vector<u64> s1, s2, s3;
    void measure_pivot(int v, int b, bool zfold) {
        const Tables& t = tables();
        g.collect(v, pa);
        auto drop = [](std::vector<int>& a, int x) {  // rows are symmetric; guard anyway
            auto it = std::lower_bound(a.begin(), a.end(), x);
            if (it != a.end() && *it == x) a.erase(it);
        };
        drop(pa, b);
        g.collect(b, pb);
        drop(pb, v);
        c1.clear(); c2.clear(); c3.clear();
        std::set_difference(pa.begin(), pa.end(), pb.begin(), pb.end(), std::back_inserter(c1));
        std::set_difference(pb.begin(), pb.end(), pa.begin(), pa.end(), std::back_inserter(c2));
        std::set_intersection(pa.begin(), pa.end(), pb.begin(), pb.end(), std::back_inserter(c3));
        auto fold = [&](int u, const int* tab) { f[u] = (unsigned char)tab[f[u]]; };
        fold(b, t.rvc); fold(b, t.rvn); if (zfold) fold(b, t.zf); fold(b, t.rvc);
        for (int u : c1) { fold(u, t.rvn); if (zfold) fold(u, t.zf); fold(u, t.rvn); }
        for (int u : c2) { fold(u, t.rvn); fold(u, t.rvn); if (zfold) fold(u, t.zf); }
        for (int u : c3) { fold(u, t.rvn); fold(u, t.rvn); }
        auto with = [](const std::vector<int>& a, std::initializer_list<int> extra,
                       std::vector<int>& out) {
            out.assign(a.begin(), a.end());
            for (int x : extra) out.insert(std::lower_bound(out.begin(), out.end(), x), x);
        };
        with(pb, {b, v}, m1);
        with(pa, {b}, m2);
        m3.clear();
        std::set_union(c1.begin(), c1.end(), c2.begin(), c2.end(), std::back_inserter(m3));
        m3.insert(std::lower_bound(m3.begin(), m3.end(), v), v);
        if (!c1.empty()) { const u64* mb = g.mask_bits(m1, s1); for (int u : c1) g.xor_row(u, m1, mb, -1); }
        if (!c2.empty()) { const u64* mb = g.mask_bits(m2, s2); for (int u : c2) g.xor_row(u, m2, mb, -1); }
        if (!c3.empty()) { const u64* mb = g.mask_bits(m3, s3); for (int u : c3) g.xor_row(u, m3, mb, -1); }
        g.set_row(b, pa);
        g.clear_row(v);
        f[v] = (unsigned char)t.id_pair;
    }

    bool zalign(int a, int other, bool may_use_other) {
        int code = f[a];
        if (code % 6 == 2 || code % 6 == 5) return true;
        if ((code / 6) % 3 == 2) {
            int u = g.min_neighbor(a, other);
            if (u < 0 && may_use_other && g.has(a, other)) u = other;
            if (u < 0) return false;
            lc_step(u);
        }
        lc_step(a);
        return true;
    }

    void cz_degenerate(int i, int j, int stuck) {
        const Tables& t = tables();
        int other = stuck == i ? j : i;
        bool neg = f[stuck] / 18 == 1;
        if (g.deg[stuck] != 0) {
            neg ^= f[other] % 6 == 5;
            if (!neg) f[i] = (unsigned char)t.lz[f[i]];
        } else if (neg) {
            f[other] = (unsigned char)t.lz[f[other]];
        }
    }

    // CZ(a, b) with w^N_b on the Z axis, O(deg a): see sim.EulerSim._cz_onto.
    std::vector<int> star;
    void cz_onto(int a, int b) {
        const Tables& t = tables();
        int wc = f[a] / 6, wn = f[a] % 6, p, sig, ph;
        if (wn % 3 == 2) { p = 2; sig = wn / 3; }
        else if (wc % 3 == 2) { p = 0; sig = wc / 3; }
        else { p = 1; sig = t.iprod[6 * wc + wn] / 3; }
        if (p == 2) {
            g.toggle(a, b);
            ph = 2 * sig;
        } else {
            ph = 2 * sig + (g.has(a, b) ? 2 : 0) + (p == 1 ? 3 : 0);
            g.collect(a, nb);
            star.clear();
            star.reserve(nb.size() + 1);
            bool put_a = p == 1;
            for (int u : nb) {
                if (put_a && a < u) { star.push_back(a); put_a = false; }
                if (u != b) star.push_back(u);
            }
            if (put_a) star.push_back(a);
            g.toggle_star(b, star);
        }
        switch (ph & 3) {
            case 1: f[b] = (unsigned char)t.rvn[f[b]]; break;   // .S
            case 2: f[b] = (unsigned char)t.zf[f[b]]; break;    // .Z
            case 3: f[b] = (unsigned char)t.lcn[f[b]]; break;   // .S^dag
        }
        if (f[b] % 6 == 5) {                                    // s = -1: fold Q into a
            if (p != 2) f[a] = (unsigned char)t.xf[f[a]];
            if (p != 0) f[a] = (unsigned char)t.zf[f[a]];
        }
    }

    void cz_classic(int i, int j) {
        const Tables& t = tables();
        if (!zalign(i, j, true)) { ++n_degenerate; cz_degenerate(i, j, i); return; }
        if (!zalign(j, i, false)) { ++n_degenerate; cz_degenerate(i, j, j); return; }
        ++n_toggle;
        g.toggle(i, j);
        int wni = f[i] % 6, wnj = f[j] % 6;
        if (wni == 5) f[j] = (unsigned char)t.zf[f[j]];
        if (wnj == 5) f[i] = (unsigned char)t.zf[f[i]];
    }

    void cz(int i, int j) {
        if (classic) { cz_classic(i, j); return; }
        if (f[j] % 6 == 2 || f[j] % 6 == 5) { ++n_toggle; cz_onto(i, j); return; }
        if (f[i] % 6 == 2 || f[i] % 6 == 5) { ++n_toggle; cz_onto(j, i); return; }
        bool ci = (f[i] / 6) % 3 != 2, cj = (f[j] / 6) % 3 != 2;
        if (ci || cj) {
            int x = (ci && (!cj || g.deg[i] <= g.deg[j])) ? i : j;
            lc_step(x);
            ++n_toggle;
            cz_onto(x == i ? j : i, x);
            return;
        }
        if (!zalign(i, j, true)) { ++n_degenerate; cz_degenerate(i, j, i); return; }
        ++n_toggle;
        cz_onto(j, i);
    }

    // Batch: prog is a flat array of 4-int records (op, a, b, c):
    //   0 cz(a, b)   1 measure(a, axis b, invert c)   2 reframe(a)
    //   3 gate b on a (frames.LGATE order H S SDG X Y Z)   4 toggle edge (a, b)
    // Returns the index of the first bad record, or -1 when all ran.
    long long run(const int* prog, long long nrec) {
        for (long long r = 0; r < nrec; ++r) {
            const int* p = prog + 4 * r;
            int a = p[1], b = p[2];
            if (a < 0 || a >= g.n) return r;
            switch (p[0]) {
                case 0: if (b < 0 || b >= g.n || b == a) return r; cz(a, b); break;
                case 1: if (b < 0 || b > 2) return r; measure(a, b, p[3] != 0); break;
                case 2: reframe(a); break;
                case 3: if (b < 0 || b > 5) return r; apply_gate(a, b); break;
                case 4: if (b < 0 || b >= g.n || b == a) return r; g.toggle(a, b); break;
                default: return r;
            }
        }
        return -1;
    }
};

}  // namespace eul
