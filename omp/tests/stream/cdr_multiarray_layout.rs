//! ROS 2 CDR `std_msgs/Float64MultiArray` (empty layout) and `std_msgs/Float64`, little-endian. Layout after the 4-byte
//! header `00 01 00 00`: dim length u32 = 0, data_offset u32 = 0, data length u32 = n, 4 bytes padding (doubles are
//! 8-aligned relative to the start of the body), n doubles: 20 + 8 n bytes.

use omp::stream::codec::{
    decode_cdr_float64_multiarray, decode_for_topic, encode_cdr_float64, encode_cdr_float64_multiarray,
};
use omp::stream::{Format, Frame, Kind, Message};

#[test]
fn cdr_float64_multiarray_layout_and_round_trip() {
    let v = [1.0, -2.5, 1e-300];
    let b = encode_cdr_float64_multiarray(&v);
    assert_eq!(b.len(), 20 + 8 * 3);
    assert_eq!(&b[..4], &[0, 1, 0, 0]);
    assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 0, "no dimensions");
    assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), 0, "data_offset");
    assert_eq!(u32::from_le_bytes(b[12..16].try_into().unwrap()), 3, "sequence length");
    assert_eq!(f64::from_le_bytes(b[20..28].try_into().unwrap()), 1.0);
    assert_eq!((20 - 4) % 8, 0, "first double 8-aligned in the body");
    assert_eq!(decode_cdr_float64_multiarray(&b).unwrap(), v);
    assert!(decode_cdr_float64_multiarray(&b[..b.len() - 1]).is_err());

    let s = encode_cdr_float64(3.0);
    assert_eq!((s.len(), f64::from_le_bytes(s[4..12].try_into().unwrap())), (12, 3.0));

    // a CDR payload on <prefix>/u is an input frame; the format refuses what CDR cannot carry
    match decode_for_topic("omp/u", &b).unwrap() {
        Message::Frame(f) => assert_eq!((f.kind, f.values), (Kind::Input, v.to_vec())),
        other => panic!("{other:?}"),
    }
    assert!(decode_for_topic("omp/y", &b).is_err());
    let (payload, text) = Format::Cdr.encode_frame(&Frame::dense(Kind::Data, 1, 0.0, v.to_vec())).unwrap();
    assert_eq!((payload, text), (b, false));
    assert!(Format::Cdr.encode_frame(&Frame::indexed(Kind::Data, 1, 0.0, vec![0], vec![1.0])).is_err());
}
