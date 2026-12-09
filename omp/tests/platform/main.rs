//! Platform tests: the `omp-worker` daemon and its pool client, signed evidence packs (`omp-cli attest`) and the
//! package registry (`omp-cli pkg`).

#[path = "../common/mod.rs"]
mod common;

mod attest_check_and_tamper;
mod pkg_publish_install_resolve;
mod worker_round_trip;
