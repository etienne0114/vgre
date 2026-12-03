// In-tree sparse direct solver for the cusolverSp `csrlsvlu` / `csrlsvchol`
// entry points: a left-looking (Gilbert–Peierls) sparse LU factorization that
// only ever touches the nonzeros of L and U, with optional symmetric reverse
// Cuthill–McKee reordering to limit fill-in. Memory and time scale with the
// factor's nonzeros instead of m² / m³ like a dense factorization.
#pragma once

#include <vector>

namespace vgre {
namespace cusolver_sparse {

enum class Pivoting {
    Partial,   // LU: largest-magnitude pivot in the column (diagonal preferred on ties)
    Diagonal,  // Cholesky-class (SPD): diagonal pivots only, each must be > tol
};

// Solve A·x = b for square CSR A (0-based indices). `reorder` != 0 applies a
// symmetric reverse Cuthill–McKee permutation first. Returns -1 on success, or
// the elimination step at which A was found singular (|pivot| <= tol, or for
// Diagonal pivoting a pivot <= tol), matching cuSOLVER's `singularity` output;
// `x` is written only on success.
template <typename T>
int solveCsr(int n, const T* csrVal, const int* csrRowPtr, const int* csrColInd,
             const T* b, T tol, int reorder, Pivoting piv, T* x);

}  // namespace cusolver_sparse
}  // namespace vgre
