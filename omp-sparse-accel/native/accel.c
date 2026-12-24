// Shared Apple Accelerate sparse/dense kernels (macOS) for OpenMultiPhysics (`omp-sparse-accel`).
// Zero Chrono dependency: exposes both:
//   1. Reusable symbolic/numeric symmetric LDLᵀ handles for the 2n real representation of complex
//      symmetric FE systems [Ar Ai; Ai -Ar] [xr; -xi] = [br; bi] (used by `wbm`).
//   2. General real sparse Cholesky / LDLᵀ / LU (macOS 15.5+) / QR direct solvers with numeric
//      refactorization plus BLAS-3 `cblas_dgemm` and LAPACK `dposv`/`dgesv` (used by `omp-core`).
//   3. Physical process memory footprint query via `task_info(TASK_VM_INFO)`.

#ifdef __APPLE__

#include <Availability.h>
#if defined(__MAC_13_3) && defined(__MAC_OS_X_VERSION_MIN_REQUIRED) && __MAC_OS_X_VERSION_MIN_REQUIRED >= __MAC_13_3
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#endif
#include <Accelerate/Accelerate.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef ACCELERATE_NEW_LAPACK
typedef __LAPACK_int omp_sa_lapack_int;
#else
typedef __CLPK_integer omp_sa_lapack_int;
#endif

// Accelerate's symbolic LU factorization (macOS 15.5+) is not re-entrant: concurrent calls crash
// inside libSparse. Serialize symbolic creation and cleanup across threads while allowing numeric
// refactorization and solves to run concurrently. When `libomp_chrono` is loaded in the same
// process, delegate to its mutex so both callers share one process-wide lock.
static pthread_mutex_t g_omp_sa_sym_mu = PTHREAD_MUTEX_INITIALIZER;
typedef void (*omp_sa_lock_fn)(void);
static pthread_once_t g_omp_sa_lock_once = PTHREAD_ONCE_INIT;
static omp_sa_lock_fn g_omp_sa_ext_lock = NULL;
static omp_sa_lock_fn g_omp_sa_ext_unlock = NULL;

static void omp_sa_init_sym_lock(void) {
    omp_sa_lock_fn lk = (omp_sa_lock_fn)dlsym(RTLD_DEFAULT, "omp_accel_sym_lock");
    omp_sa_lock_fn ul = (omp_sa_lock_fn)dlsym(RTLD_DEFAULT, "omp_accel_sym_unlock");
    if (lk && ul) {
        g_omp_sa_ext_lock = lk;
        g_omp_sa_ext_unlock = ul;
    }
}

static void omp_sa_sym_lock(void) {
    pthread_once(&g_omp_sa_lock_once, omp_sa_init_sym_lock);
    if (g_omp_sa_ext_lock)
        g_omp_sa_ext_lock();
    else
        pthread_mutex_lock(&g_omp_sa_sym_mu);
}

static void omp_sa_sym_unlock(void) {
    pthread_once(&g_omp_sa_lock_once, omp_sa_init_sym_lock);
    if (g_omp_sa_ext_unlock)
        g_omp_sa_ext_unlock();
    else
        pthread_mutex_unlock(&g_omp_sa_sym_mu);
}

static int omp_sa_have_lu(void) {
#if defined(__MAC_15_5) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_5
    if (__builtin_available(macOS 15.5, *))
        return 1;
#endif
    return 0;
}

static SparseFactorization_t omp_sa_lu_type(void) {
#if defined(__MAC_15_5) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_5
    if (__builtin_available(macOS 15.5, *))
        return SparseFactorizationLUTPP;
#endif
    return SparseFactorizationQR;
}

// =============================================================================
// 1. Symmetric LDLᵀ reusable symbolic/numeric handles (2n complex-symmetric FE)
// =============================================================================

typedef struct {
    SparseOpaqueSymbolicFactorization sym;
} OmpSaSymHandle;

typedef struct {
    SparseOpaqueFactorization_Double fac;
} OmpSaSymFactor;

static SparseMatrixStructure omp_sa_sym_structure(int n, long* colstarts, int* rowind) {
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

void* omp_sa_sym_create(int n, long* colstarts, int* rowind, int pivoted) {
    SparseFactorization_t type = pivoted ? SparseFactorizationLDLTTPP : SparseFactorizationLDLTUnpivoted;
    omp_sa_sym_lock();
    SparseOpaqueSymbolicFactorization sym = SparseFactor(type, omp_sa_sym_structure(n, colstarts, rowind));
    omp_sa_sym_unlock();
    if (sym.status != SparseStatusOK)
        return NULL;
    OmpSaSymHandle* h = (OmpSaSymHandle*)malloc(sizeof(OmpSaSymHandle));
    if (!h) {
        omp_sa_sym_lock();
        SparseCleanup(sym);
        omp_sa_sym_unlock();
        return NULL;
    }
    h->sym = sym;
    return h;
}

void omp_sa_sym_free(void* h) {
    if (!h)
        return;
    omp_sa_sym_lock();
    SparseCleanup(((OmpSaSymHandle*)h)->sym);
    omp_sa_sym_unlock();
    free(h);
}

void* omp_sa_sym_factor(void* sym_h, int n, long* colstarts, int* rowind, double* vals) {
    if (!sym_h)
        return NULL;
    SparseMatrix_Double A;
    A.structure = omp_sa_sym_structure(n, colstarts, rowind);
    A.data = vals;
    SparseOpaqueFactorization_Double f = SparseFactor(((OmpSaSymHandle*)sym_h)->sym, A);
    if (f.status != SparseStatusOK) {
        omp_sa_sym_lock();
        SparseCleanup(f);
        omp_sa_sym_unlock();
        return NULL;
    }
    OmpSaSymFactor* h = (OmpSaSymFactor*)malloc(sizeof(OmpSaSymFactor));
    if (!h) {
        omp_sa_sym_lock();
        SparseCleanup(f);
        omp_sa_sym_unlock();
        return NULL;
    }
    h->fac = f;
    return h;
}

int omp_sa_sym_solve_factored(void* fac_h, int n, int nrhs, double* b) {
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
    SparseSolve(((OmpSaSymFactor*)fac_h)->fac, X);
    return 0;
}

void omp_sa_sym_free_factor(void* fac_h) {
    if (!fac_h)
        return;
    omp_sa_sym_lock();
    SparseCleanup(((OmpSaSymFactor*)fac_h)->fac);
    omp_sa_sym_unlock();
    free(fac_h);
}

// =============================================================================
// 2. General real sparse Cholesky / LDLᵀ / LU / QR with refactorization
// =============================================================================

typedef struct {
    int32_t n;
    int64_t nnz;
    int sym_lower;
    long* starts;
    int* rows;
    double* vals;
    SparseOpaqueSymbolicFactorization sym;
    SparseOpaqueFactorization_Double num;
    int have_sym;
    int have_num;
} OmpSaRealHandle;

static void omp_sa_real_free_contents(OmpSaRealHandle* h) {
    if (h->have_num || h->have_sym) {
        omp_sa_sym_lock();
        if (h->have_num) {
            SparseCleanup(h->num);
            h->have_num = 0;
        }
        if (h->have_sym) {
            SparseCleanup(h->sym);
            h->have_sym = 0;
        }
        omp_sa_sym_unlock();
    }
    free(h->starts);
    free(h->rows);
    free(h->vals);
    h->starts = NULL;
    h->rows = NULL;
    h->vals = NULL;
}

void omp_sa_sparse_free(void* handle) {
    if (!handle)
        return;
    OmpSaRealHandle* h = (OmpSaRealHandle*)handle;
    omp_sa_real_free_contents(h);
    free(h);
}

void* omp_sa_sparse_factor(int32_t n, const int64_t* col_ptr, const int32_t* row_idx, const double* vals,
                           int32_t kind, int32_t* out_actual_kind) {
    if (n <= 0 || !col_ptr || col_ptr[0] != 0)
        return NULL;
    int64_t nnz = col_ptr[n];
    if (nnz <= 0 || !row_idx || !vals)
        return NULL;

    SparseFactorization_t ftype;
    int sym_lower = 0;
    int32_t actual = 0;
    switch (kind) {
        case 0:
            ftype = SparseFactorizationCholesky;
            sym_lower = 1;
            actual = 0;
            break;
        case 1:
            ftype = SparseFactorizationLDLTTPP;
            sym_lower = 1;
            actual = 1;
            break;
        case 2:
            if (omp_sa_have_lu()) {
                ftype = omp_sa_lu_type();
                actual = 2;
            } else {
                ftype = SparseFactorizationQR;
                actual = 3;
            }
            sym_lower = 0;
            break;
        default:
            return NULL;
    }

    OmpSaRealHandle* h = (OmpSaRealHandle*)calloc(1, sizeof(OmpSaRealHandle));
    if (!h)
        return NULL;
    h->n = n;
    h->nnz = nnz;
    h->sym_lower = sym_lower;
    h->starts = (long*)malloc(((size_t)n + 1) * sizeof(long));
    h->rows = (int*)malloc((size_t)nnz * sizeof(int));
    h->vals = (double*)malloc((size_t)nnz * sizeof(double));
    if (!h->starts || !h->rows || !h->vals) {
        omp_sa_sparse_free(h);
        return NULL;
    }
    for (int32_t j = 0; j <= n; ++j)
        h->starts[j] = (long)col_ptr[j];
    memcpy(h->rows, row_idx, (size_t)nnz * sizeof(int));
    memcpy(h->vals, vals, (size_t)nnz * sizeof(double));

    SparseAttributes_t att;
    memset(&att, 0, sizeof(att));
    att.kind = sym_lower ? SparseSymmetric : SparseOrdinary;
    att.triangle = SparseLowerTriangle;

    SparseMatrixStructure st;
    st.rowCount = n;
    st.columnCount = n;
    st.columnStarts = h->starts;
    st.rowIndices = h->rows;
    st.attributes = att;
    st.blockSize = 1;

    SparseMatrix_Double A;
    A.structure = st;
    A.data = h->vals;

    omp_sa_sym_lock();
    h->sym = SparseFactor(ftype, A.structure);
    omp_sa_sym_unlock();
    h->have_sym = (h->sym.status == SparseStatusOK);
    if (!h->have_sym) {
        omp_sa_sparse_free(h);
        return NULL;
    }

    h->num = SparseFactor(h->sym, A);
    h->have_num = 1;
    if (h->num.status != SparseStatusOK) {
        omp_sa_sparse_free(h);
        return NULL;
    }

    if (out_actual_kind)
        *out_actual_kind = actual;
    return h;
}

int omp_sa_sparse_refactor(void* handle, const double* vals, int nnz) {
    if (!handle || !vals || nnz <= 0)
        return -1;
    OmpSaRealHandle* h = (OmpSaRealHandle*)handle;
    if (!h->have_sym || (int64_t)nnz != h->nnz)
        return -1;

    memcpy(h->vals, vals, (size_t)nnz * sizeof(double));

    SparseAttributes_t att;
    memset(&att, 0, sizeof(att));
    att.kind = h->sym_lower ? SparseSymmetric : SparseOrdinary;
    att.triangle = SparseLowerTriangle;

    SparseMatrixStructure st;
    st.rowCount = h->n;
    st.columnCount = h->n;
    st.columnStarts = h->starts;
    st.rowIndices = h->rows;
    st.attributes = att;
    st.blockSize = 1;

    SparseMatrix_Double A;
    A.structure = st;
    A.data = h->vals;

    if (h->have_num) {
        SparseRefactor(A, &h->num);
    } else {
        h->num = SparseFactor(h->sym, A);
        h->have_num = 1;
    }
    if (h->num.status != SparseStatusOK) {
        omp_sa_sym_lock();
        SparseCleanup(h->num);
        omp_sa_sym_unlock();
        h->have_num = 0;
        return -2;
    }
    return 0;
}

int32_t omp_sa_sparse_solve(void* handle, int32_t n, int32_t nrhs, const double* rhs_col_major,
                            double* sol_col_major) {
    if (!handle || n <= 0 || nrhs <= 0 || !rhs_col_major || !sol_col_major)
        return -1;
    OmpSaRealHandle* h = (OmpSaRealHandle*)handle;
    if (n != h->n || !h->have_num)
        return -2;

    size_t total = (size_t)n * (size_t)nrhs;
    double* b_copy = (double*)malloc(total * sizeof(double));
    if (!b_copy)
        return -3;
    memcpy(b_copy, rhs_col_major, total * sizeof(double));

    DenseMatrix_Double B;
    memset(&B, 0, sizeof(B));
    B.rowCount = n;
    B.columnCount = nrhs;
    B.columnStride = n;
    B.data = b_copy;

    DenseMatrix_Double X;
    memset(&X, 0, sizeof(X));
    X.rowCount = n;
    X.columnCount = nrhs;
    X.columnStride = n;
    X.data = sol_col_major;

    SparseSolve(h->num, B, X);
    free(b_copy);
    return 0;
}

// =============================================================================
// 3. Dense BLAS-3 / LAPACK (Accelerate AMX / SME) & threading control
// =============================================================================

int32_t omp_sa_dense_dgemm(int32_t m, int32_t n, int32_t k, double alpha, const double* a_col, int32_t lda,
                           const double* b_col, int32_t ldb, double beta, double* c_col, int32_t ldc) {
    if (m < 0 || n < 0 || k < 0)
        return -1;
    if (m == 0 || n == 0)
        return 0;
    if (!c_col || lda < m || ldc < m || (k > 0 && (ldb < k || !a_col || !b_col)))
        return -1;
    if (k == 0) {
        for (int32_t j = 0; j < n; ++j) {
            double* col = c_col + (size_t)j * (size_t)ldc;
            if (beta == 0.0) {
                memset(col, 0, (size_t)m * sizeof(double));
            } else if (beta != 1.0) {
                for (int32_t i = 0; i < m; ++i)
                    col[i] *= beta;
            }
        }
        return 0;
    }
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, m, n, k, alpha, a_col, lda, b_col, ldb, beta, c_col, ldc);
    return 0;
}

int32_t omp_sa_dense_solve(int32_t n, int32_t nrhs, double* a_col_inout, double* b_col_inout, int32_t spd) {
    if (n <= 0 || nrhs <= 0 || !a_col_inout || !b_col_inout)
        return -1;
    omp_sa_lapack_int nn = (omp_sa_lapack_int)n;
    omp_sa_lapack_int nnrhs = (omp_sa_lapack_int)nrhs;
    omp_sa_lapack_int lda = nn;
    omp_sa_lapack_int ldb = nn;
    omp_sa_lapack_int info = 0;

    if (spd != 0) {
        size_t mat_len = (size_t)n * (size_t)n;
        double* a_backup = (double*)malloc(mat_len * sizeof(double));
        if (!a_backup)
            return -3;
        memcpy(a_backup, a_col_inout, mat_len * sizeof(double));
        char uplo = 'L';
        dposv_(&uplo, &nn, &nnrhs, a_col_inout, &lda, b_col_inout, &ldb, &info);
        if (info == 0) {
            free(a_backup);
            return 0;
        }
        memcpy(a_col_inout, a_backup, mat_len * sizeof(double));
        free(a_backup);
    }

    omp_sa_lapack_int* ipiv = (omp_sa_lapack_int*)malloc((size_t)n * sizeof(omp_sa_lapack_int));
    if (!ipiv)
        return -3;
    info = 0;
    dgesv_(&nn, &nnrhs, a_col_inout, &lda, ipiv, b_col_inout, &ldb, &info);
    free(ipiv);
    return (int32_t)info;
}

void omp_sa_set_blas_single_threaded(int single) {
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (__builtin_available(macOS 15.0, *)) {
        BLASSetThreading(single ? BLAS_THREADING_SINGLE_THREADED : BLAS_THREADING_MULTI_THREADED);
    }
#else
    (void)single;
#endif
}

// Current process physical memory footprint in bytes (0 if unavailable).
unsigned long long omp_sa_process_footprint_bytes(void) {
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        if (vm_info.phys_footprint > 0)
            return (unsigned long long)vm_info.phys_footprint;
        return (unsigned long long)vm_info.resident_size;
    }
    return 0ULL;
}

#endif  // __APPLE__
