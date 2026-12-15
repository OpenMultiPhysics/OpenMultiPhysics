fn main() {
    if !omp::entrypoints::dispatch_multicall() {
        omp::entrypoints::cli::main();
    }
}
