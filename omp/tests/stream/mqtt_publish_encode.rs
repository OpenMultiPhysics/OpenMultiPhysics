//! MQTT 3.1.1 PUBLISH packet produced for a frame, checked without a broker: fixed header 0x30 (QoS 0, no retain; 0x31
//! with retain), remaining length = 2 + topic + payload (one byte below 128, two bytes above), a round trip through the
//! decoder, and the frame inside the payload.

use omp::stream::codec::{decode_any, encode_binary};
use omp::stream::mqtt::{decode_publish, encode_publish};
use omp::stream::{Frame, Kind, Message};

#[test]
fn publish_packet_layout_and_round_trip() {
    let topic = "omp/rig/y";
    let payload = vec![7u8; 20];
    let p = encode_publish(topic, &payload, false).unwrap();
    assert_eq!(p[0], 0x30);
    assert_eq!(p[1] as usize, 2 + topic.len() + payload.len());
    assert_eq!(u16::from_be_bytes([p[2], p[3]]) as usize, topic.len());
    assert_eq!(&p[4..4 + topic.len()], topic.as_bytes());
    assert_eq!(&p[4 + topic.len()..], &payload[..]);
    assert_eq!(decode_publish(&p).unwrap(), (topic.to_string(), payload.clone(), false));

    assert_eq!(encode_publish(topic, &payload, true).unwrap()[0], 0x31, "retain bit");

    // a 300 byte payload needs a two-byte remaining length (variable length integer)
    let big = vec![1u8; 300];
    let p = encode_publish(topic, &big, false).unwrap();
    let rem = 2 + topic.len() + 300;
    assert_eq!(p[1], (rem % 128) as u8 | 0x80);
    assert_eq!(p[2], (rem / 128) as u8);
    assert_eq!(decode_publish(&p).unwrap().1, big);

    // a frame through MQTT and back
    let f = Frame::dense(Kind::Data, 5, 0.5, vec![1.0, 2.0, 3.0]);
    let p = encode_publish("omp/y", &encode_binary(&f).unwrap(), false).unwrap();
    let (_, body, _) = decode_publish(&p).unwrap();
    assert_eq!(decode_any(&body).unwrap(), Message::Frame(f));

    // wildcards belong to subscriptions, not to published topics; garbage does not decode
    assert!(encode_publish("omp/#", &[1], false).is_err());
    assert!(decode_publish(&[0x30]).is_err());
}
