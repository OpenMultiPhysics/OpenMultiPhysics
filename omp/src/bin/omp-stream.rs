#[cfg(any(target_os = "linux", target_os = "windows"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    omp::entrypoints::stream::main();
}
