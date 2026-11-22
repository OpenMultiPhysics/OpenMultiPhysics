//! base64 roundtrip.

mod common;

#[test]
fn base64_roundtrip() {
    for n in 0..40usize {
        let data: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
        let e = omp::model::base64_encode(&data);
        assert_eq!(e.len() % 4, 0);
        assert_eq!(omp::model::base64_decode(&e).unwrap(), data, "n = {n}");
    }
    assert_eq!(omp::model::base64_encode(b"Man"), "TWFu");
    assert_eq!(omp::model::base64_encode(b"Ma"), "TWE=");
}
