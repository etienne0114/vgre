// In-tree sparse direct solver — see sparse_lu.h.
//
// Left-looking sparse LU with partial pivoting (Gilbert & Peierls, 1988), in the
// formulation popularized by CSparse (Davis, "Direct Methods for Sparse Linear
// Systems", 2006): column k of L and U comes from one sparse triangular solve
// L·x = A(:,k) whose nonzero pattern is found by a depth-first search over the
// graph of L, so the work is proportional to the floating-point operations.

#include "sparse_lu.h"

#include <algorithm>
#include <cmath>
#include <queue>

namespace vgre {
namespace cusolver_sparse {

namespace {

template <typename T>
struct Csc {           // compressed sparse column
    int n = 0;
    std::vector<int> p, i;
    std::vector<T> x;
};

// CSR (rows) → CSC (columns) of the same matrix, with rows/cols renumbered by
// the symmetric permutation `perm` (new index = inv[old]).
template <typename T>
Csc<T> permutedCsc(int n, const T* val, const int* rowPtr, const int* colInd,
                   const std::vector<int>& inv) {
    Csc<T> A;
    A.n = n;
    A.p.assign((size_t)n + 1, 0);
    for (int r = 0; r < n; ++r)
        for (int q = rowPtr[r]; q < rowPtr[r + 1]; ++q) ++A.p[(size_t)inv[colInd[q]] + 1];
    for (int c = 0; c < n; ++c) A.p[(size_t)c + 1] += A.p[(size_t)c];
    const int nz = A.p[(size_t)n];
    A.i.resize((size_t)nz);
    A.x.resize((size_t)nz);
    std::vector<int> next(A.p.begin(), A.p.end() - 1);
    for (int r = 0; r < n; ++r)
        for (int q = rowPtr[r]; q < rowPtr[r + 1]; ++q) {
            const int dst = next[(size_t)inv[colInd[q]]]++;
            A.i[(size_t)dst] = inv[r];
            A.x[(size_t)dst] = val[q];
        }
    return A;
}

// Reverse Cuthill–McKee ordering of the pattern of A + Aᵀ (bandwidth reduction
// → less fill). Handles disconnected graphs; each component starts from a
// minimum-degree vertex. Returns perm (perm[new] = old).
std::vector<int> rcm(int n, const int* rowPtr, const int* colInd) {
    std::vector<std::vector<int>> adj((size_t)n);
    for (int r = 0; r < n; ++r)
        for (int q = rowPtr[r]; q < rowPtr[r + 1]; ++q) {
            const int c = colInd[q];
            if (c == r) continue;
            adj[(size_t)r].push_back(c);
            adj[(size_t)c].push_back(r);
        }
    for (auto& a : adj) {
        std::sort(a.begin(), a.end());
        a.erase(std::unique(a.begin(), a.end()), a.end());
    }
    std::vector<int> order;
    order.reserve((size_t)n);
    std::vector<char> seen((size_t)n, 0);
    std::vector<int> byDegree((size_t)n);
    for (int v = 0; v < n; ++v) byDegree[(size_t)v] = v;
    std::stable_sort(byDegree.begin(), byDegree.end(),
                     [&](int a, int b) { return adj[(size_t)a].size() < adj[(size_t)b].size(); });
    for (int start : byDegree) {
        if (seen[(size_t)start]) continue;
        std::queue<int> q;
        q.push(start);
        seen[(size_t)start] = 1;
        while (!q.empty()) {
            const int v = q.front();
            q.pop();
            order.push_back(v);
            std::vector<int> nb;
            for (int w : adj[(size_t)v]) if (!seen[(size_t)w]) { seen[(size_t)w] = 1; nb.push_back(w); }
            std::sort(nb.begin(), nb.end(),
                      [&](int a, int b) { return adj[(size_t)a].size() < adj[(size_t)b].size(); });
            for (int w : nb) q.push(w);
        }
    }
    std::reverse(order.begin(), order.end());
    return order;
}

// Depth-first search from node j over the graph of L (columns indexed by pivot
// step through pinv). Pushes finished nodes onto xi[--top] (reverse postorder).
template <typename T>
int dfs(int j, const Csc<T>& L, int top, std::vector<int>& xi, std::vector<int>& pstack,
        const std::vector<int>& pinv, std::vector<char>& marked) {
    int head = 0;
    std::vector<int>& stack = pstack;   // node stack in the first half, positions in the second
    const int n = L.n;
    stack[0] = j;
    while (head >= 0) {
        j = stack[(size_t)head];
        const int jnew = pinv[(size_t)j];
        if (!marked[(size_t)j]) {
            marked[(size_t)j] = 1;
            stack[(size_t)n + head] = (jnew < 0) ? 0 : L.p[(size_t)jnew];
        }
        bool done = true;
        const int p2 = (jnew < 0) ? 0 : L.p[(size_t)jnew + 1];
        for (int p = stack[(size_t)n + head]; p < p2; ++p) {
            const int i = L.i[(size_t)p];
            if (marked[(size_t)i]) continue;
            stack[(size_t)n + head] = p;
            stack[(size_t)++head] = i;
            done = false;
            break;
        }
        if (done) {
            --head;
            xi[(size_t)--top] = j;
        }
    }
    return top;
}

}  // namespace

template <typename T>
int solveCsr(int n, const T* csrVal, const int* csrRowPtr, const int* csrColInd,
             const T* b, T tol, int reorder, Pivoting piv, T* x) {
    // Symmetric permutation: perm[new] = old, inv[old] = new.
    std::vector<int> perm((size_t)n), inv((size_t)n);
    if (reorder != 0) perm = rcm(n, csrRowPtr, csrColInd);
    else for (int v = 0; v < n; ++v) perm[(size_t)v] = v;
    for (int v = 0; v < n; ++v) inv[(size_t)perm[(size_t)v]] = v;
    const Csc<T> A = permutedCsc(n, csrVal, csrRowPtr, csrColInd, inv);

    Csc<T> L, U;
    L.n = U.n = n;
    L.p.assign((size_t)n + 1, 0);
    U.p.assign((size_t)n + 1, 0);
    const size_t guess = (size_t)A.p[(size_t)n] * 4 + (size_t)n;
    L.i.reserve(guess); L.x.reserve(guess); U.i.reserve(guess); U.x.reserve(guess);

    std::vector<int> pinv((size_t)n, -1);     // pinv[row] = pivot step, -1 while unpivoted
    std::vector<int> xi((size_t)n), stack((size_t)2 * n);
    std::vector<char> marked((size_t)n, 0);
    std::vector<T> work((size_t)n, T(0));

    for (int k = 0; k < n; ++k) {
        L.p[(size_t)k] = (int)L.i.size();
        U.p[(size_t)k] = (int)U.i.size();

        // Sparse triangular solve work = L \ A(:,k): pattern by DFS, values left-looking.
        int top = n;
        for (int q = A.p[(size_t)k]; q < A.p[(size_t)k + 1]; ++q)
            if (!marked[(size_t)A.i[(size_t)q]]) top = dfs(A.i[(size_t)q], L, top, xi, stack, pinv, marked);
        for (int q = top; q < n; ++q) marked[(size_t)xi[(size_t)q]] = 0;
        for (int q = top; q < n; ++q) work[(size_t)xi[(size_t)q]] = T(0);
        for (int q = A.p[(size_t)k]; q < A.p[(size_t)k + 1]; ++q)
            work[(size_t)A.i[(size_t)q]] = A.x[(size_t)q];
        for (int q = top; q < n; ++q) {
            const int j = xi[(size_t)q];
            const int J = pinv[(size_t)j];
            if (J < 0) continue;                           // not yet a pivot row
            const T xj = work[(size_t)j];                  // L has a unit diagonal (stored first)
            for (int p = L.p[(size_t)J] + 1; p < L.p[(size_t)J + 1]; ++p)
                work[(size_t)L.i[(size_t)p]] -= L.x[(size_t)p] * xj;
        }

        // Choose the pivot among the rows not yet pivotal; pivotal rows go to U.
        int ipiv = -1;
        T best = T(-1);
        for (int q = top; q < n; ++q) {
            const int i = xi[(size_t)q];
            if (pinv[(size_t)i] < 0) {
                const T a = std::fabs(work[(size_t)i]);
                if (a > best) { best = a; ipiv = i; }
            } else {
                U.i.push_back(pinv[(size_t)i]);
                U.x.push_back(work[(size_t)i]);
            }
        }
        if (piv == Pivoting::Diagonal) {
            // SPD path: the diagonal must be the pivot and must stay positive.
            if (pinv[(size_t)k] >= 0 || !(work[(size_t)k] > tol)) return k;
            ipiv = k;
        } else {
            if (ipiv < 0 || !(best > tol)) return k;
            if (pinv[(size_t)k] < 0 && std::fabs(work[(size_t)k]) >= best) ipiv = k;   // prefer diagonal on ties
        }
        const T pivot = work[(size_t)ipiv];
        U.i.push_back(k);                   // diagonal last in each U column
        U.x.push_back(pivot);
        pinv[(size_t)ipiv] = k;
        L.i.push_back(ipiv);                // unit diagonal first in each L column
        L.x.push_back(T(1));
        for (int q = top; q < n; ++q) {
            const int i = xi[(size_t)q];
            if (pinv[(size_t)i] < 0) {
                L.i.push_back(i);
                L.x.push_back(work[(size_t)i] / pivot);
            }
            work[(size_t)i] = T(0);
        }
    }
    L.p[(size_t)n] = (int)L.i.size();
    U.p[(size_t)n] = (int)U.i.size();
    for (int& r : L.i) r = pinv[(size_t)r];   // L rows in pivot order

    // Solve (P·A_perm) = L·U  →  L·y = P·b_perm,  U·z = y,  x[perm] = z.
    std::vector<T> y((size_t)n);
    for (int v = 0; v < n; ++v) y[(size_t)pinv[(size_t)inv[(size_t)v]]] = b[v];
    for (int j = 0; j < n; ++j) {
        const T yj = y[(size_t)j];
        for (int p = L.p[(size_t)j] + 1; p < L.p[(size_t)j + 1]; ++p)
            y[(size_t)L.i[(size_t)p]] -= L.x[(size_t)p] * yj;
    }
    for (int j = n - 1; j >= 0; --j) {
        y[(size_t)j] /= U.x[(size_t)U.p[(size_t)j + 1] - 1];
        const T yj = y[(size_t)j];
        for (int p = U.p[(size_t)j]; p < U.p[(size_t)j + 1] - 1; ++p)
            y[(size_t)U.i[(size_t)p]] -= U.x[(size_t)p] * yj;
    }
    for (int v = 0; v < n; ++v) x[perm[(size_t)v]] = y[(size_t)v];
    return -1;
}

template int solveCsr<float>(int, const float*, const int*, const int*, const float*, float, int,
                             Pivoting, float*);
template int solveCsr<double>(int, const double*, const int*, const int*, const double*, double, int,
                              Pivoting, double*);

}  // namespace cusolver_sparse
}  // namespace vgre
