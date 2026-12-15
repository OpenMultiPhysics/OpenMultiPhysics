/* OpenMultiPhysics user-code plugin ABI, version 1 (C header for guest modules).
 *
 * One source serves both targets:
 *   native shared library:  cc -shared -fPIC -O2 -I. -o plugin.so  example_pi.c      (macOS: -dynamiclib, Windows: cl /LD)
 *                           run with OMP_ALLOW_NATIVE_USERCODE=1; not sandboxed
 *   WebAssembly (sandboxed): clang --target=wasm32 -O2 -nostdlib -I. -Wl,--no-entry -Wl,--export-dynamic \
 *                                  -o plugin.wasm example_pi.c
 *                           (no libc, no imports: a module that imports anything is rejected)
 *
 * Every entry point is  int omp_<entry>(const double *in, int in_len, double *out, int out_len)  and returns 0 on
 * success. The lengths count doubles. Entry points: omp_init, omp_step, omp_property, omp_htc, omp_friction,
 * omp_source, omp_kpi; export the ones the module implements. Their inputs and outputs are listed in the
 * documentation of the `usercode` module (omp/src/usercode/mod.rs).
 */
#ifndef OMP_USERCODE_H
#define OMP_USERCODE_H

#define OMP_ABI_VERSION 1

#if defined(_WIN32)
#define OMP_EXPORT __declspec(dllexport)
#elif defined(__wasm__)
#define OMP_EXPORT __attribute__((visibility("default"))) __attribute__((used))
#else
#define OMP_EXPORT __attribute__((visibility("default")))
#endif

/* Declares an entry point. */
#define OMP_ENTRY(name) OMP_EXPORT int name(const double *in, int in_len, double *out, int out_len)

/* Required export: the ABI version this module was written for. */
#define OMP_DECLARE_ABI() OMP_EXPORT int omp_abi_version(void) { return OMP_ABI_VERSION; }

#if defined(__wasm__)
/* WebAssembly modules also export omp_alloc: the host asks for room for `n` doubles (inputs first, outputs behind them)
 * and keeps it until the next call. A static scratch area is enough. */
#ifndef OMP_SCRATCH_DOUBLES
#define OMP_SCRATCH_DOUBLES 4096
#endif
static double omp_scratch[OMP_SCRATCH_DOUBLES];
OMP_EXPORT int omp_alloc(int n) { return (n < 0 || n > OMP_SCRATCH_DOUBLES) ? 0 : (int)(__UINTPTR_TYPE__)omp_scratch; }
#endif

#endif /* OMP_USERCODE_H */
