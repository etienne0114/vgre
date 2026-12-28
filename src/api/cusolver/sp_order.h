// Fill-reducing and bandwidth-reducing orderings for cuSolverSP, from scratch, on the graph of
// A + A^T (no self loops):
//   rcm   reverse Cuthill-McKee, each component started at a George-Liu pseudo-peripheral node
//   mdq   minimum degree on the quotient graph with exact external degrees (George and Liu)
//   amd   minimum degree on the quotient graph with Amestoy-Davis-Duff approximate degrees
//   nd    nested dissection: recursive bisection by a middle BFS level from a pseudo-peripheral
//         node, the separator trimmed to the vertices touching the far side and numbered last,
//         parts under 64 vertices ordered by mdq
// Each returns perm with perm[new] = old, i.e. cuSOLVER's p for A(p, p) = P A P^T. Ties go to the
// smaller vertex number, so the orderings are deterministic.
#pragma once

#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace vgre_sp {

using Graph = std::vector<std::vector<int>>;

// the symmetric pattern of A + A^T from a 0-based CSR, without the diagonal, each list sorted
inline Graph symGraph(int n, const int* rp, const int* ci) {
    Graph g(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r)
        for (int q = rp[r]; q < rp[r + 1]; ++q) {
            const int c = ci[q];
            if (c == r || c < 0 || c >= n) continue;
            g[static_cast<size_t>(r)].push_back(c);
            g[static_cast<size_t>(c)].push_back(r);
        }
    for (auto& a : g) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }
    return g;
}

namespace detail {
// BFS level structure from root over the vertices with inSet[v] == tag
inline std::vector<std::vector<int>> levels(const Graph& g, int root, const std::vector<int>& inSet, int tag, std::vector<int>& seen,
                                            int stamp) {
    std::vector<std::vector<int>> lv;
    std::vector<int> cur{root};
    seen[static_cast<size_t>(root)] = stamp;
    while (!cur.empty()) {
        lv.push_back(cur);
        std::vector<int> next;
        for (int v : cur)
            for (int w : g[static_cast<size_t>(v)])
                if (inSet[static_cast<size_t>(w)] == tag && seen[static_cast<size_t>(w)] != stamp) {
                    seen[static_cast<size_t>(w)] = stamp;
                    next.push_back(w);
                }
        cur.swap(next);
    }
    return lv;
}
inline int degreeIn(const Graph& g, int v, const std::vector<int>& inSet, int tag) {
    int d = 0;
    for (int w : g[static_cast<size_t>(v)]) d += inSet[static_cast<size_t>(w)] == tag;
    return d;
}
// George-Liu pseudo-peripheral node finder in the component of start
inline int pseudoPeripheral(const Graph& g, int start, const std::vector<int>& inSet, int tag, std::vector<int>& seen, int& stamp) {
    int r = start;
    auto lv = levels(g, r, inSet, tag, seen, ++stamp);
    for (;;) {
        int best = -1, bestDeg = 0;
        for (int v : lv.back()) {
            const int d = degreeIn(g, v, inSet, tag);
            if (best < 0 || d < bestDeg || (d == bestDeg && v < best)) { best = v; bestDeg = d; }
        }
        auto lv2 = levels(g, best, inSet, tag, seen, ++stamp);
        if (lv2.size() <= lv.size()) return r;
        r = best;
        lv.swap(lv2);
    }
}
}   // namespace detail

inline std::vector<int> rcm(const Graph& g) {
    const int n = static_cast<int>(g.size());
    std::vector<int> order, all(static_cast<size_t>(n), 0), seen(static_cast<size_t>(n), 0), placed(static_cast<size_t>(n), 0);
    order.reserve(static_cast<size_t>(n));
    int stamp = 0;
    for (;;) {
        int start = -1, sd = 0;   // the unplaced vertex of least degree starts the next component
        for (int v = 0; v < n; ++v)
            if (!placed[static_cast<size_t>(v)]) {
                const int d = static_cast<int>(g[static_cast<size_t>(v)].size());
                if (start < 0 || d < sd) { start = v; sd = d; }
            }
        if (start < 0) break;
        const int root = detail::pseudoPeripheral(g, start, all, 0, seen, stamp);
        size_t head = order.size();
        order.push_back(root);
        placed[static_cast<size_t>(root)] = 1;
        while (head < order.size()) {   // Cuthill-McKee: neighbours by increasing degree
            const int v = order[head++];
            std::vector<int> nb;
            for (int w : g[static_cast<size_t>(v)])
                if (!placed[static_cast<size_t>(w)]) { placed[static_cast<size_t>(w)] = 1; nb.push_back(w); }
            std::stable_sort(nb.begin(), nb.end(),
                             [&](int a, int b) { return g[static_cast<size_t>(a)].size() < g[static_cast<size_t>(b)].size(); });
            order.insert(order.end(), nb.begin(), nb.end());
        }
    }
    std::reverse(order.begin(), order.end());
    return order;
}

// Minimum degree on the quotient graph. approximate = false: exact external degree
// |A_i ∪ (∪_{e ∈ E_i} L_e)| - 1; true: AMD's bound
// min(n - k, d_i + |L_p \ i|, |A_i \ i| + |L_p \ i| + Σ_{e ∈ E_i \ p} |L_e \ L_p|).
inline std::vector<int> minimumDegree(const Graph& g, bool approximate) {
    const int n = static_cast<int>(g.size());
    std::vector<std::vector<int>> A(g.begin(), g.end()), E(static_cast<size_t>(n)), L(static_cast<size_t>(n));
    std::vector<char> elim(static_cast<size_t>(n), 0), absorbed(static_cast<size_t>(n), 0);
    std::vector<int> deg(static_cast<size_t>(n)), mark(static_cast<size_t>(n), 0), w(static_cast<size_t>(n), -1), order;
    order.reserve(static_cast<size_t>(n));
    int stamp = 0;
    std::set<std::pair<int, int>> pq;
    for (int i = 0; i < n; ++i) {
        deg[static_cast<size_t>(i)] = static_cast<int>(A[static_cast<size_t>(i)].size());
        pq.insert({deg[static_cast<size_t>(i)], i});
    }
    for (int k = 0; k < n; ++k) {
        const int p = pq.begin()->second;
        pq.erase(pq.begin());
        order.push_back(p);
        elim[static_cast<size_t>(p)] = 1;
        // L_p = (A_p ∪ ∪_{e ∈ E_p} L_e) \ p, live variables only
        ++stamp;
        mark[static_cast<size_t>(p)] = stamp;
        std::vector<int> Lp;
        for (int v : A[static_cast<size_t>(p)])
            if (!elim[static_cast<size_t>(v)] && mark[static_cast<size_t>(v)] != stamp) { mark[static_cast<size_t>(v)] = stamp; Lp.push_back(v); }
        for (int e : E[static_cast<size_t>(p)]) {
            if (absorbed[static_cast<size_t>(e)]) continue;
            for (int v : L[static_cast<size_t>(e)])
                if (!elim[static_cast<size_t>(v)] && mark[static_cast<size_t>(v)] != stamp) { mark[static_cast<size_t>(v)] = stamp; Lp.push_back(v); }
            absorbed[static_cast<size_t>(e)] = 1;   // e's variables are all in L_p now
        }
        std::sort(Lp.begin(), Lp.end());
        const int lpMark = stamp;
        A[static_cast<size_t>(p)].clear();
        E[static_cast<size_t>(p)].clear();
        L[static_cast<size_t>(p)] = Lp;
        // update each i in L_p: p joins E_i, absorbed elements leave, variables of L_p leave A_i
        for (int i : Lp) {
            auto& Ai = A[static_cast<size_t>(i)];
            Ai.erase(std::remove_if(Ai.begin(), Ai.end(),
                                    [&](int v) { return v == p || elim[static_cast<size_t>(v)] || mark[static_cast<size_t>(v)] == lpMark; }),
                     Ai.end());
            auto& Ei = E[static_cast<size_t>(i)];
            Ei.erase(std::remove_if(Ei.begin(), Ei.end(), [&](int e) { return absorbed[static_cast<size_t>(e)] != 0; }), Ei.end());
            Ei.push_back(p);
        }
        if (approximate) {   // w(e) = |L_e \ L_p| for the elements adjacent to L_p
            for (int i : Lp)
                for (int e : E[static_cast<size_t>(i)]) {
                    if (e == p) continue;
                    if (w[static_cast<size_t>(e)] < 0) {
                        int live = 0;
                        for (int v : L[static_cast<size_t>(e)]) live += !elim[static_cast<size_t>(v)];
                        w[static_cast<size_t>(e)] = live;
                    }
                    --w[static_cast<size_t>(e)];
                }
        }
        const int remaining = n - k - 1;
        for (int i : Lp) {
            int d;
            if (approximate) {
                int s = static_cast<int>(A[static_cast<size_t>(i)].size()) + static_cast<int>(Lp.size()) - 1;
                for (int e : E[static_cast<size_t>(i)])
                    if (e != p) s += std::max(0, w[static_cast<size_t>(e)]);
                d = std::min({remaining - 1, deg[static_cast<size_t>(i)] + static_cast<int>(Lp.size()) - 1, s});
            } else {
                ++stamp;
                mark[static_cast<size_t>(i)] = stamp;
                d = 0;
                for (int v : A[static_cast<size_t>(i)])
                    if (!elim[static_cast<size_t>(v)] && mark[static_cast<size_t>(v)] != stamp) { mark[static_cast<size_t>(v)] = stamp; ++d; }
                for (int e : E[static_cast<size_t>(i)])
                    for (int v : L[static_cast<size_t>(e)])
                        if (!elim[static_cast<size_t>(v)] && mark[static_cast<size_t>(v)] != stamp) { mark[static_cast<size_t>(v)] = stamp; ++d; }
            }
            d = std::max(d, 0);
            pq.erase({deg[static_cast<size_t>(i)], i});
            deg[static_cast<size_t>(i)] = d;
            pq.insert({d, i});
        }
        if (approximate)
            for (int i : Lp)
                for (int e : E[static_cast<size_t>(i)]) w[static_cast<size_t>(e)] = -1;
        // the variables of L_p no longer count p's own entry in L_p (p is eliminated); keep L_p
        // as the element's live list for later degree updates
        (void)lpMark;
    }
    return order;
}

namespace detail {
// order the vertices of `part` (all tagged `tag` in inSet) by nested dissection into out
inline void dissect(const Graph& g, std::vector<int> part, std::vector<int>& inSet, int& nextTag, std::vector<int>& seen, int& stamp,
                    std::vector<int>& out) {
    if (part.empty()) return;
    const int tag = inSet[static_cast<size_t>(part[0])];
    if (part.size() < 64) {   // small: minimum degree on the induced subgraph
        std::vector<int> local(g.size(), -1);
        for (size_t i = 0; i < part.size(); ++i) local[static_cast<size_t>(part[i])] = static_cast<int>(i);
        Graph sub(part.size());
        for (size_t i = 0; i < part.size(); ++i)
            for (int w : g[static_cast<size_t>(part[i])])
                if (inSet[static_cast<size_t>(w)] == tag) sub[i].push_back(local[static_cast<size_t>(w)]);
        for (int v : minimumDegree(sub, false)) out.push_back(part[static_cast<size_t>(v)]);
        return;
    }
    // one component at a time
    const int root = pseudoPeripheral(g, part[0], inSet, tag, seen, stamp);
    auto lv = levels(g, root, inSet, tag, seen, ++stamp);
    size_t reached = 0;
    for (auto& l : lv) reached += l.size();
    if (reached < part.size()) {   // disconnected: split off this component
        std::vector<int> comp, rest;
        const int ct = ++nextTag, rt = ++nextTag;
        for (auto& l : lv)
            for (int v : l) comp.push_back(v);
        for (int v : comp) inSet[static_cast<size_t>(v)] = ct;
        for (int v : part)
            if (inSet[static_cast<size_t>(v)] == tag) { inSet[static_cast<size_t>(v)] = rt; rest.push_back(v); }
        dissect(g, comp, inSet, nextTag, seen, stamp, out);
        dissect(g, rest, inSet, nextTag, seen, stamp, out);
        return;
    }
    if (lv.size() < 3) {   // too dense to split by levels
        std::vector<int> local(g.size(), -1);
        for (size_t i = 0; i < part.size(); ++i) local[static_cast<size_t>(part[i])] = static_cast<int>(i);
        Graph sub(part.size());
        for (size_t i = 0; i < part.size(); ++i)
            for (int w : g[static_cast<size_t>(part[i])])
                if (inSet[static_cast<size_t>(w)] == tag) sub[i].push_back(local[static_cast<size_t>(w)]);
        for (int v : minimumDegree(sub, false)) out.push_back(part[static_cast<size_t>(v)]);
        return;
    }
    // the middle level: the first whose cumulative size reaches half
    size_t acc = 0, mid = 1;
    for (size_t l = 0; l < lv.size(); ++l) {
        acc += lv[l].size();
        if (acc * 2 >= part.size()) { mid = std::min(std::max<size_t>(l, 1), lv.size() - 2); break; }
    }
    const int lowT = ++nextTag, highT = ++nextTag, sepT = ++nextTag;
    for (size_t l = 0; l < lv.size(); ++l)
        for (int v : lv[l]) inSet[static_cast<size_t>(v)] = l < mid ? lowT : l > mid ? highT : sepT;
    // trim: a middle-level vertex with no neighbour above joins the lower part
    std::vector<int> sep, low, high;
    for (int v : lv[mid]) {
        bool touchesHigh = false;
        for (int w : g[static_cast<size_t>(v)]) touchesHigh |= inSet[static_cast<size_t>(w)] == highT;
        if (!touchesHigh) inSet[static_cast<size_t>(v)] = lowT;
    }
    for (int v : part) {
        const int t = inSet[static_cast<size_t>(v)];
        (t == lowT ? low : t == highT ? high : sep).push_back(v);
    }
    dissect(g, low, inSet, nextTag, seen, stamp, out);
    dissect(g, high, inSet, nextTag, seen, stamp, out);
    std::sort(sep.begin(), sep.end());
    out.insert(out.end(), sep.begin(), sep.end());
}
}   // namespace detail

inline std::vector<int> nestedDissection(const Graph& g) {
    const int n = static_cast<int>(g.size());
    std::vector<int> inSet(static_cast<size_t>(n), 0), seen(static_cast<size_t>(n), 0), out, part(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) part[static_cast<size_t>(i)] = i;
    int nextTag = 0, stamp = 0;
    out.reserve(static_cast<size_t>(n));
    detail::dissect(g, part, inSet, nextTag, seen, stamp, out);
    return out;
}

// reorder 0 natural, 1 symrcm, 2 symamd, 3 metisnd (cuSolverSP's `reorder` argument)
inline std::vector<int> ordering(int reorder, int n, const int* rp, const int* ci) {
    if (reorder == 0) {
        std::vector<int> p(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) p[static_cast<size_t>(i)] = i;
        return p;
    }
    const Graph g = symGraph(n, rp, ci);
    return reorder == 1 ? rcm(g) : reorder == 2 ? minimumDegree(g, true) : nestedDissection(g);
}

}   // namespace vgre_sp
