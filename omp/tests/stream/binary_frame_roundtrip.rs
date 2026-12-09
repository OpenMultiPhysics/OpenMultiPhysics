//! Binary frame: header layout, dense and indexed round trip (index list padded to 8 bytes), exact length checks.
//! Size of a dense frame is 24 + 8 n bytes, of an indexed one 24 + 2 n rounded up to a multiple of 8 + 8 n.

use omp::stream::codec::{HEADER_LEN, decode_any, decode_binary, encode_binary};
use omp::stream::{Frame, Kind, Message};

#[test]
fn binary_frames_round_trip_with_the_documented_layout() {
    let f = Frame::dense(Kind::Data, 7, 0.125, vec![1.5, -2.25, f64::NAN, f64::INFINITY]);
    let b = encode_binary(&f).unwrap();
    assert_eq!(b.len(), HEADER_LEN + 8 * 4);
    assert_eq!(&b[0..2], b"OS");
    assert_eq!(b[2], 1, "version");
    assert_eq!(b[3], 1, "kind data");
    assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 7);
    assert_eq!(f64::from_le_bytes(b[8..16].try_into().unwrap()), 0.125);
    assert_eq!(u16::from_le_bytes(b[16..18].try_into().unwrap()), 4);
    assert_eq!(u16::from_le_bytes(b[18..20].try_into().unwrap()), 0, "dense");
    assert_eq!(f64::from_le_bytes(b[24..32].try_into().unwrap()), 1.5);
    let back = decode_binary(&b).unwrap();
    assert_eq!(back.values[..2], f.values[..2]);
    assert!(back.values[2].is_nan(), "NaN survives");
    assert_eq!(back.values[3], f64::INFINITY);
    assert_eq!((back.kind, back.seq, back.t, back.idx.clone()), (Kind::Data, 7, 0.125, None));

    // indexed, 3 values: 6 bytes of indices padded to 8
    let g = Frame::indexed(Kind::Input, u32::MAX, 3.0, vec![9, 0, 65535], vec![0.1, 0.2, 0.3]);
    let b = encode_binary(&g).unwrap();
    assert_eq!(b.len(), HEADER_LEN + 8 + 24);
    assert_eq!(u16::from_le_bytes(b[18..20].try_into().unwrap()), 1, "indexed flag");
    assert_eq!(u16::from_le_bytes(b[24..26].try_into().unwrap()), 9);
    assert_eq!(&b[30..32], &[0, 0], "padding");
    match decode_any(&b).unwrap() {
        Message::Frame(h) => assert_eq!(h, g),
        other => panic!("{other:?}"),
    }
    assert_eq!(g.pairs(), vec![(9, 0.1), (0, 0.2), (65535, 0.3)]);

    // truncated, wrong magic, wrong length, unknown kind
    assert!(decode_binary(&b[..b.len() - 1]).is_err());
    assert!(decode_binary(&b[..10]).is_err());
    let mut bad = b.clone();
    bad[0] = b'X';
    assert!(decode_binary(&bad).is_err());
    let mut bad = b.clone();
    bad[3] = 99;
    assert!(decode_binary(&bad).is_err());
    let mut longer = b.clone();
    longer.push(0);
    assert!(decode_binary(&longer).is_err());
    // indices and values must have the same length
    assert!(encode_binary(&Frame::indexed(Kind::Input, 0, 0.0, vec![1], vec![1.0, 2.0])).is_err());
}

#[test]
fn a_command_frame_decodes_to_a_command() {
    let f = Frame::dense(Kind::Ctl, 0, 0.0, vec![4.0]);
    let b = encode_binary(&f).unwrap();
    assert_eq!(decode_any(&b).unwrap(), Message::Command(omp::stream::Command::Stop));
}
