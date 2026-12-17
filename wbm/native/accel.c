// Apple Accelerate sparse LDLᵀ for the hybrid FE–WB method (macOS). Accelerate's sparse solvers
// are real-only, so the complex symmetric FE matrix A = Ar + i·Ai is solved through the real
// symmetric (indefinite) system [Ar Ai; Ai −Ar] [xr; −xi] = [br; bi] of twice the size.
#include <Accelerate/Accelerate.h>
#include <mach/mach.h>
#include <stdlib.h>

typedef struct {
    SparseOpaqueSymbolicFactorization sym;
} WbmAccelSymbolic;

typedef struct {
    SparseOpaqueFactorization_Double fac;
} WbmAccelFactor;

static SparseMatrixStructure structure(int n, long* colstarts, int* rowind) {
    SparseMatrixStructure s;
    s.rowCount = n;
    s.columnCount = n;
    s.columnStarts = colstarts;
    s.rowIndices = rowind;
    s.attributes.transpose = false;
    s.attributes.triangle = SparseLowerTriangle;
    s.attributes.kind = SparseSymmetric;
    s.attributes._reserved = 0;
    s.attributes._allocatedBySparse = false;
    s.blockSize = 1;
    return s;
}

// Symbolic LDLᵀ of a lower-triangle CSC pattern: unpivoted (fast) or with threshold partial
// pivoting (robust for indefinite matrices); NULL on failure.
void* wbm_accel_symbolic(int n, long* colstarts, int* rowind, int pivoted) {
    SparseFactorization_t type = pivoted ? SparseFactorizationLDLTTPP : SparseFactorizationLDLTUnpivoted;
    SparseOpaqueSymbolicFactorization sym = SparseFactor(type, structure(n, colstarts, rowind));
    if (sym.status != SparseStatusOK)
        return NULL;
    WbmAccelSymbolic* h = (WbmAccelSymbolic*)malloc(sizeof(WbmAccelSymbolic));
    h->sym = sym;
    return h;
}

void wbm_accel_free(void* h) {
    if (!h)
        return;
    SparseCleanup(((WbmAccelSymbolic*)h)->sym);
    free(h);
}

// Numeric factorization with the symbolic one and solve of nrhs right-hand sides in place
// (b: n × nrhs, column major). Returns 0 on success.
int wbm_accel_solve(void* h, int n, long* colstarts, int* rowind, double* vals, int nrhs, double* b) {
    if (!h)
        return -1;
    SparseMatrix_Double A;
    A.structure = structure(n, colstarts, rowind);
    A.data = vals;
    SparseOpaqueFactorization_Double f = SparseFactor(((WbmAccelSymbolic*)h)->sym, A);
    if (f.status != SparseStatusOK) {
        SparseCleanup(f);
        return -2;
    }
    DenseMatrix_Double X;
    X.rowCount = n;
    X.columnCount = nrhs;
    X.columnStride = n;
    X.attributes.transpose = false;
    X.attributes.triangle = SparseLowerTriangle;
    X.attributes.kind = SparseOrdinary;
    X.attributes._reserved = 0;
    X.attributes._allocatedBySparse = false;
    X.data = b;
    SparseSolve(f, X);
    SparseCleanup(f);
    return 0;
}

// Numeric factorization returning an opaque reusable handle so multiple RHS batches can be
// solved against one factorization without re-factoring; NULL on failure.
void* wbm_accel_factor(void* sym_h, int n, long* colstarts, int* rowind, double* vals) {
    if (!sym_h)
        return NULL;
    SparseMatrix_Double A;
    A.structure = structure(n, colstarts, rowind);
    A.data = vals;
    SparseOpaqueFactorization_Double f = SparseFactor(((WbmAccelSymbolic*)sym_h)->sym, A);
    if (f.status != SparseStatusOK) {
        SparseCleanup(f);
        return NULL;
    }
    WbmAccelFactor* h = (WbmAccelFactor*)malloc(sizeof(WbmAccelFactor));
    if (!h) {
        SparseCleanup(f);
        return NULL;
    }
    h->fac = f;
    return h;
}

// Solves nrhs right-hand sides in place (b: n x nrhs, column major) using a numeric factor from
// wbm_accel_factor. Returns 0 on success.
int wbm_accel_solve_factored(void* fac_h, int n, int nrhs, double* b) {
    if (!fac_h || nrhs <= 0)
        return fac_h ? 0 : -1;
    DenseMatrix_Double X;
    X.rowCount = n;
    X.columnCount = nrhs;
    X.columnStride = n;
    X.attributes.transpose = false;
    X.attributes.triangle = SparseLowerTriangle;
    X.attributes.kind = SparseOrdinary;
    X.attributes._reserved = 0;
    X.attributes._allocatedBySparse = false;
    X.data = b;
    SparseSolve(((WbmAccelFactor*)fac_h)->fac, X);
    return 0;
}

void wbm_accel_free_factor(void* fac_h) {
    if (!fac_h)
        return;
    SparseCleanup(((WbmAccelFactor*)fac_h)->fac);
    free(fac_h);
}

// Current process physical memory footprint in bytes (0 if unavailable).
unsigned long long wbm_process_footprint_bytes(void) {
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        if (vm_info.phys_footprint > 0)
            return (unsigned long long)vm_info.phys_footprint;
        return (unsigned long long)vm_info.resident_size;
    }
    return 0ULL;
}
