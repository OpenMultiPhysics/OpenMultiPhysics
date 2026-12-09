//! JSON messages: frames, null for non-finite values, named inputs, commands, hello, format sniffing, topic names.

use omp::stream::codec::{decode_any, decode_for_topic, decode_json, encode_command_json, encode_json};
use omp::stream::runner::{Topics, slug, unique_slugs};
use omp::stream::{ChannelInfo, Command, Frame, Hello, Kind, Message};

#[test]
fn json_messages_round_trip() {
    let f = Frame::indexed(Kind::Meas, 3, 1.25, vec![2, 0], vec![0.1 + 0.2, f64::NAN]);
    let s = encode_json(&f).unwrap();
    assert!(s.contains("\"type\":\"meas\"") && s.contains("null"), "{s}");
    match decode_any(s.as_bytes()).unwrap() {
        Message::Frame(g) => {
            assert_eq!((g.kind, g.seq, g.t, g.idx.clone()), (Kind::Meas, 3, 1.25, Some(vec![2, 0])));
            assert_eq!(g.values[0], 0.1 + 0.2, "shortest round-trip float text");
            assert!(g.values[1].is_nan(), "null is read back as NaN");
        }
        other => panic!("{other:?}"),
    }

    match decode_json(r#"{"type":"u","v":{"Heater | Heat flow":120.0,"b":-1}}"#).unwrap() {
        Message::Named { kind, values, .. } => {
            assert_eq!(kind, Kind::Input);
            assert_eq!(values.len(), 2);
            assert!(values.contains(&("Heater | Heat flow".to_string(), 120.0)));
        }
        other => panic!("{other:?}"),
    }
    for c in [Command::Pause, Command::Resume, Command::Reset, Command::Stop] {
        assert_eq!(decode_json(&encode_command_json(c)).unwrap(), Message::Command(c));
    }
    assert!(decode_json(r#"{"type":"u","v":[1],"idx":[1,2]}"#).is_err(), "index count");
    assert!(decode_json(r#"{"type":"u","v":[70000.5],"idx":[70000]}"#).is_err(), "index beyond u16");
    assert!(decode_json(r#"{"type":"zzz","v":[]}"#).is_err());
    assert!(decode_json("not json").is_err());
    assert!(decode_any(b"  \x01\x02").is_err());

    let h = Hello {
        model: "m".into(),
        dt: 0.001,
        rate_hz: 50.0,
        speed: 1.0,
        prefix: "omp".into(),
        inputs: vec![ChannelInfo { name: "u".into(), unit: "V".into(), min: Some(0.0), max: Some(5.0) }],
        outputs: vec![ChannelInfo::new("y", "A")],
    };
    match decode_json(&h.to_json()).unwrap() {
        Message::Hello(g) => assert_eq!(g, h),
        other => panic!("{other:?}"),
    }
    // JSON on a topic goes through the same decoder
    assert!(matches!(decode_for_topic("omp/u", br#"{"type":"u","v":[1.0]}"#).unwrap(), Message::Frame(_)));
}

#[test]
fn topics_and_channel_slugs() {
    let t = Topics::new("/omp/rig1/");
    assert_eq!(t.y(), "omp/rig1/y");
    assert_eq!(t.channel("a"), "omp/rig1/y/a");
    assert_eq!(t.subscriptions(), vec!["omp/rig1/u", "omp/rig1/meas", "omp/rig1/r", "omp/rig1/ctl"]);
    assert_eq!(slug("Heater | Heat flow"), "heater_heat_flow");
    assert_eq!(slug("  --  "), "ch");
    let names = ["T [K]".to_string(), "T (K)".to_string(), "p".to_string()];
    assert_eq!(unique_slugs(&names), vec!["t_k", "t_k_2", "p"]);
}
