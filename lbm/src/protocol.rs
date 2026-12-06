//! Protocol v3 line parser, binary payload framing, and `@@OMP` reply emitter (`lbm/PROTOCOL.md`).

use std::io::{self, BufRead, ErrorKind, Write};

use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::runtime::available_runtimes;
use crate::host::engine::{LbmEngine, parse_i64};
use crate::host::objects::ObjectGeomKind;

/// Known v2/v3 protocol commands deferred to Phase 4+.
const PHASE4_PLUS_COMMANDS: &[&str] = &[
    "TWALL", "SCALARS", "SPINIT", "SPFACE", "SOURCE", "QWALL", "REACT", "IBM", "IBMCFG", "SAVE",
    "RESTORE", "FILL", "SURFTENS", "PSEED", "PREMOVE",
];

/// Runs the blocking Protocol v3 stdin/stdout command loop until `QUIT`, EOF, or error.
///
/// Protocol and GPU errors emit `@@OMP ERR <message>` without exiting the process.
/// Unrecoverable stdin binary payload framing errors emit `@@OMP ERR <message>` and
/// return an `io::Error` so the binary exits with non-zero status.
pub fn run_stdio_loop() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_loop(stdin.lock(), io::BufWriter::new(stdout.lock()))
}

enum FrameErr {
    Framing(String),
    Io(io::Error),
}

impl From<io::Error> for FrameErr {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Generic `BufRead` / `Write` command loop (testable without spawning a subprocess).
pub fn run_loop<R: BufRead, W: Write>(mut reader: R, mut writer: W) -> io::Result<()> {
    let mut engine: Option<LbmEngine> = None;
    let mut raw = Vec::new();

    loop {
        raw.clear();
        let n = reader.read_until(b'\n', &mut raw)?;
        if n == 0 {
            return Ok(());
        }

        let line = String::from_utf8_lossy(&raw);
        let trimmed = line.trim_end_matches(['\r', '\n']).trim();
        if trimmed.is_empty() {
            continue;
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let cmd = tokens[0];

        let outcome = handle_command(cmd, &tokens, &mut reader, &mut writer, &mut engine);
        match outcome {
            Ok(true) => return Ok(()),
            Ok(false) => {
                writer.flush()?;
            }
            Err(FrameErr::Framing(msg)) => {
                let _ = write_err(&mut writer, &msg);
                let _ = writer.flush();
                return Err(io::Error::new(ErrorKind::InvalidData, msg));
            }
            Err(FrameErr::Io(err)) => return Err(err),
        }
    }
}

/// Returns `Ok(true)` on `QUIT`, `Ok(false)` on normal command completion.
fn handle_command<R: BufRead, W: Write>(
    cmd: &str,
    tokens: &[&str],
    reader: &mut R,
    writer: &mut W,
    engine: &mut Option<LbmEngine>,
) -> Result<bool, FrameErr> {
    match cmd {
        "QUIT" => return Ok(true),
        "HELLO" => {
            if tokens.len() != 1 {
                write_err(
                    writer,
                    &format!("HELLO expects 0 arguments, got {}", tokens.len() - 1),
                )?;
            } else {
                let runtimes = available_runtimes().join(",");
                write_hello(writer, &runtimes)?;
            }
        }
        "DEVICES" => {
            if tokens.len() != 1 {
                write_err(
                    writer,
                    &format!("DEVICES expects 0 arguments, got {}", tokens.len() - 1),
                )?;
            } else {
                match enumerate_devices() {
                    Ok(devices) => write_devices(writer, &devices)?,
                    Err(err) => write_err(writer, &format!("DEVICES: {err}"))?,
                }
            }
        }
        "INIT" => {
            if engine.is_some() {
                write_err(writer, "INIT: the lattice exists already")?;
            } else {
                match LbmEngine::init(tokens) {
                    Ok(eng) => {
                        let ok = eng.ok_info();
                        *engine = Some(eng);
                        writeln!(
                            writer,
                            "@@OMP OK {} {} {} {} {} {} {} {}",
                            ok.nx,
                            ok.ny,
                            ok.nz,
                            ok.device_id,
                            ok.device_memory_mb,
                            ok.host_bytes_per_cell,
                            ok.device_bytes_per_cell,
                            ok.device_name
                        )?;
                        writeln!(writer, "@@OMP END")?;
                    }
                    Err(err) => write_err(writer, &err)?,
                }
            }
        }
        "BOUNDARY" => match engine.as_mut() {
            None => write_err(writer, "BOUNDARY needs INIT first")?,
            Some(eng) => match eng.set_boundary(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "INITFLOW" => match engine.as_mut() {
            None => write_err(writer, "INITFLOW needs INIT first")?,
            Some(eng) => match eng.set_initflow(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "FARFIELD" => match engine.as_mut() {
            None => write_err(writer, "FARFIELD needs INIT first")?,
            Some(eng) => match eng.set_farfield(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "GFORCE" => match engine.as_mut() {
            None => write_err(writer, "GFORCE needs INIT first")?,
            Some(eng) => match eng.set_gforce(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "OBJECT" => {
            if tokens.len() < 3 {
                return Err(FrameErr::Framing(
                    "OBJECT: expected OBJECT id kind marker and a payload".to_string(),
                ));
            }
            let (kind, keyword, stride) = match tokens[2] {
                "mesh" => (ObjectGeomKind::Mesh, "MESH", 9usize),
                "poly" => (ObjectGeomKind::Poly, "POLY", 2usize),
                other => {
                    return Err(FrameErr::Framing(format!(
                        "OBJECT: unknown kind {other} (mesh poly)"
                    )));
                }
            };
            let geom = read_mesh_or_poly_payload("OBJECT", keyword, stride, reader)?;
            if tokens.len() != 4 {
                write_err(
                    writer,
                    &format!("OBJECT expects 3 arguments, got {}", tokens.len() - 1),
                )?;
            } else {
                match engine.as_mut() {
                    None => write_err(writer, "OBJECT needs INIT first")?,
                    Some(eng) => match (parse_i64("OBJECT", tokens[1]), parse_i64("OBJECT", tokens[3]))
                    {
                        (Ok(id), Ok(marker)) => match eng.set_object(id, kind, marker, geom) {
                            Ok(()) => writeln!(writer, "@@OMP END")?,
                            Err(err) => write_err(writer, &err)?,
                        },
                        (Err(err), _) | (_, Err(err)) => write_err(writer, &err)?,
                    },
                }
            }
        }
        "POSE" => match engine.as_mut() {
            None => write_err(writer, "POSE needs INIT first")?,
            Some(eng) => match eng.set_pose(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "PROBES" => {
            if tokens.len() != 2 {
                return Err(FrameErr::Framing(
                    "PROBES: expected PROBES n and a payload".to_string(),
                ));
            }
            let Ok(n) = tokens[1].parse::<i64>() else {
                return Err(FrameErr::Framing(format!(
                    "PROBES: bad count {}",
                    tokens[1]
                )));
            };
            if !(0..=10_000_000).contains(&n) {
                return Err(FrameErr::Framing(format!(
                    "PROBES: bad count {}",
                    tokens[1]
                )));
            }
            let payload = read_f32_payload(reader, (n as usize) * 3)?;
            match engine.as_mut() {
                None => write_err(writer, "PROBES needs INIT first")?,
                Some(eng) => match eng.set_probes(&payload) {
                    Ok(()) => writeln!(writer, "@@OMP END")?,
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        "VFORCE" => {
            if tokens.len() != 3 {
                return Err(FrameErr::Framing(
                    "VFORCE: expected VFORCE id n and a payload".to_string(),
                ));
            }
            let Ok(n) = tokens[2].parse::<i64>() else {
                return Err(FrameErr::Framing(format!(
                    "VFORCE: bad count {}",
                    tokens[2]
                )));
            };
            if !(0..=100_000_000).contains(&n) {
                return Err(FrameErr::Framing(format!(
                    "VFORCE: bad count {}",
                    tokens[2]
                )));
            }
            let payload = read_f32_payload(reader, (n as usize) * 6)?;
            match engine.as_mut() {
                None => write_err(writer, "VFORCE needs INIT first")?,
                Some(eng) => match parse_i64("VFORCE", tokens[1]) {
                    Ok(id) => match eng.set_vforce(id, n as usize, &payload) {
                        Ok(()) => writeln!(writer, "@@OMP END")?,
                        Err(err) => write_err(writer, &err)?,
                    },
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        "SLICE" => match engine.as_mut() {
            None => write_err(writer, "SLICE needs INIT first")?,
            Some(eng) => match eng.set_slice(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "VOLUME" => match engine.as_mut() {
            None => write_err(writer, "VOLUME needs INIT first")?,
            Some(eng) => match eng.set_volume(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "START" => {
            if tokens.len() != 1 {
                write_err(
                    writer,
                    &format!("START expects 0 arguments, got {}", tokens.len() - 1),
                )?;
            } else {
                match engine.as_mut() {
                    None => write_err(writer, "START needs INIT first")?,
                    Some(eng) => match eng.start() {
                        Ok(info) => {
                            writeln!(writer, "@@OMP STARTED {}", info.total_memory_mb)?;
                            writeln!(writer, "@@OMP DOMAINS 1 1 1 1")?;
                            writeln!(
                                writer,
                                "@@OMP DOMAIN 0 {} {} 0 0 0 {} {} {} {}",
                                info.device_id,
                                info.runtime,
                                info.nx,
                                info.ny,
                                info.nz,
                                info.total_memory_mb
                            )?;
                            writeln!(writer, "@@OMP END")?;
                        }
                        Err(err) => write_err(writer, &err)?,
                    },
                }
            }
        }
        "STEP" => match engine.as_mut() {
            None => write_err(writer, "STEP needs INIT first")?,
            Some(eng) => match eng.step(tokens) {
                Ok(out) => {
                    writeln!(
                        writer,
                        "@@OMP STEP {} {} {}",
                        out.t,
                        fmt_f32(out.max_u),
                        fmt_f64(out.mlups)
                    )?;
                    for (id, f, tq, q) in &out.forces {
                        writeln!(
                            writer,
                            "@@OMP F {id} {} {} {} {} {} {} {}",
                            fmt_f32(f[0]),
                            fmt_f32(f[1]),
                            fmt_f32(f[2]),
                            fmt_f32(tq[0]),
                            fmt_f32(tq[1]),
                            fmt_f32(tq[2]),
                            fmt_f32(*q)
                        )?;
                    }
                    for (idx, p) in out.probes.iter().enumerate() {
                        writeln!(
                            writer,
                            "@@OMP P {idx} {} {} {} {} {}",
                            fmt_f32(p[0]),
                            fmt_f32(p[1]),
                            fmt_f32(p[2]),
                            fmt_f32(p[3]),
                            fmt_f32(p[4])
                        )?;
                    }
                    if let Some((w, h, payload)) = out.field {
                        let bytes = payload.len() * std::mem::size_of::<f32>();
                        writeln!(writer, "@@OMP FIELD {w} {h} {bytes}")?;
                        write_f32_le(writer, &payload)?;
                    }
                    if let Some((w, h, d, payload)) = out.volume {
                        let bytes = payload.len() * std::mem::size_of::<f32>();
                        writeln!(writer, "@@OMP VOLUME {w} {h} {d} {bytes}")?;
                        write_f32_le(writer, &payload)?;
                    }
                    writeln!(writer, "@@OMP END")?;
                }
                Err(err) => write_err(writer, &err)?,
            },
        },
        "BUDGET" => match engine.as_ref() {
            None => write_err(writer, "BUDGET needs INIT first")?,
            Some(eng) => match eng.budget(tokens) {
                Ok(b) => {
                    writeln!(
                        writer,
                        "@@OMP BUDGET {} {} {} {} {} {} {} {}",
                        fmt_f64(b[0]),
                        fmt_f64(b[1]),
                        fmt_f64(b[2]),
                        fmt_f64(b[3]),
                        fmt_f64(b[4]),
                        fmt_f64(b[5]),
                        fmt_f64(b[6]),
                        fmt_f64(b[7])
                    )?;
                    writeln!(writer, "@@OMP END")?;
                }
                Err(err) => write_err(writer, &err)?,
            },
        },
        _ if PHASE4_PLUS_COMMANDS.contains(&cmd) => {
            drain_unimplemented_payload(cmd, tokens, reader)?;
            write_err(writer, &format!("{cmd}: not implemented yet (Phase 4+)"))?;
        }
        _ => {
            write_err(writer, &format!("unknown command {cmd}"))?;
        }
    }

    Ok(false)
}

fn drain_unimplemented_payload<R: BufRead>(
    cmd: &str,
    tokens: &[&str],
    reader: &mut R,
) -> Result<(), FrameErr> {
    match cmd {
        "FILL" if tokens.len() >= 2 && (tokens[1] == "mesh" || tokens[1] == "poly") => {
            let keyword = if tokens[1] == "mesh" { "MESH" } else { "POLY" };
            let stride = if tokens[1] == "mesh" { 9 } else { 2 };
            let _ = read_mesh_or_poly_payload(cmd, keyword, stride, reader)?;
        }
        "SOURCE" if tokens.len() >= 3 => {
            if let Ok(n) = tokens[2].parse::<i64>() {
                if (0..=10_000_000).contains(&n) {
                    let _ = read_f32_payload(reader, (n as usize) * 3)?;
                }
            }
        }
        "IBM" if tokens.len() >= 3 => {
            if let Ok(n) = tokens[2].parse::<i64>() {
                if (0..=100_000_000).contains(&n) {
                    let _ = read_f32_payload(reader, (n as usize) * 10)?;
                }
            }
        }
        "PSEED" if tokens.len() >= 3 => {
            if let Ok(n) = tokens[2].parse::<i64>() {
                if (0..=100_000_000).contains(&n) {
                    let _ = read_f32_payload(reader, (n as usize) * 3)?;
                }
            }
        }
        "REACT" if tokens.len() >= 2 => {
            if let Ok(nr) = tokens[1].parse::<i64>() {
                if (1..=4).contains(&nr) {
                    let _ = read_f32_payload(reader, 64 + (nr as usize) * 10)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn read_mesh_or_poly_payload<R: BufRead>(
    cmd: &str,
    keyword: &str,
    stride: usize,
    reader: &mut R,
) -> Result<Vec<f32>, FrameErr> {
    let mut header_buf = Vec::new();
    let n = reader.read_until(b'\n', &mut header_buf)?;
    if n == 0 {
        return Err(FrameErr::Framing(format!("{cmd}: missing {keyword} line")));
    }
    let header = String::from_utf8_lossy(&header_buf);
    let h: Vec<&str> = header
        .trim_end_matches(['\r', '\n'])
        .split_whitespace()
        .collect();
    if h.len() != 2 || h[0] != keyword {
        return Err(FrameErr::Framing(format!(
            "{cmd}: expected \"{keyword} <count>\", got \"{}\"",
            header.trim()
        )));
    }
    let Ok(count) = h[1].parse::<i64>() else {
        return Err(FrameErr::Framing(format!(
            "{cmd}: bad {keyword} count {}",
            h[1]
        )));
    };
    if !(0..=50_000_000).contains(&count) {
        return Err(FrameErr::Framing(format!(
            "{cmd}: bad {keyword} count {}",
            h[1]
        )));
    }
    read_f32_payload(reader, (count as usize) * stride)
}

fn read_f32_payload<R: BufRead>(reader: &mut R, count: usize) -> Result<Vec<f32>, FrameErr> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut bytes = vec![0_u8; count * 4];
    match reader.read_exact(&mut bytes) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
            return Err(FrameErr::Framing(format!(
                "payload ended early (expected {count} float32)"
            )));
        }
        Err(e) => return Err(FrameErr::Io(e)),
    }
    let floats = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(floats)
}

fn write_f32_le<W: Write>(writer: &mut W, data: &[f32]) -> io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        writer.write_all(bytemuck::cast_slice(data))
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data {
            writer.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

#[inline]
fn fmt_f32(v: f32) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v == 0.0 {
        "0".to_string()
    } else {
        format!("{v}")
    }
}

#[inline]
fn fmt_f64(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v == 0.0 {
        "0".to_string()
    } else {
        format!("{v}")
    }
}

pub fn format_hello(version: &str, runtimes: &str) -> String {
    format!(
        "@@OMP HELLO proto=3 engine=omp-lbm/{version} runtimes={runtimes} \
         lattices=D2Q9,D3Q19,D3Q27 fp=FP32,FP16S fs=1 part=1 mgpu=1 \
         volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1"
    )
}

pub fn format_device_line(dev: &DeviceInfo) -> String {
    format!(
        "@@OMP DEVICE {} {} {} {} {} runtime={} backend={}",
        dev.id,
        dev.memory_mb,
        dev.compute_units,
        u8::from(dev.is_gpu),
        dev.name,
        dev.runtime,
        dev.backend
    )
}

fn write_hello<W: Write>(writer: &mut W, runtimes: &str) -> io::Result<()> {
    writeln!(writer, "{}", format_hello(crate::VERSION, runtimes))?;
    writeln!(writer, "@@OMP END")
}

fn write_devices<W: Write>(writer: &mut W, devices: &[DeviceInfo]) -> io::Result<()> {
    writeln!(writer, "@@OMP DEVICES {}", devices.len())?;
    for dev in devices {
        writeln!(writer, "{}", format_device_line(dev))?;
    }
    writeln!(writer, "@@OMP END")
}

fn write_err<W: Write>(writer: &mut W, message: &str) -> io::Result<()> {
    let clean = message.replace(['\r', '\n'], " ");
    writeln!(writer, "@@OMP ERR {clean}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn protocol_hello_phase4_and_unknown_errors() {
        let input = b"HELLO\nTWALL 0 1.5\nOBJECT 0 mesh 0\nMESH 0\nBOGUS 1 2\nQUIT\n";
        let mut out = Vec::new();
        run_loop(Cursor::new(&input[..]), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();

        assert!(lines[0].starts_with("@@OMP HELLO proto=3 engine=omp-lbm/"));
        assert!(lines[0].contains("runtimes=wgpu"));
        assert!(lines[0].contains(
            "lattices=D2Q9,D3Q19,D3Q27 fp=FP32,FP16S fs=1 part=1 mgpu=1 \
             volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1"
        ));
        assert_eq!(lines[1], "@@OMP END");
        assert_eq!(lines[2], "@@OMP ERR TWALL: not implemented yet (Phase 4+)");
        assert_eq!(lines[3], "@@OMP ERR OBJECT needs INIT first");
        assert_eq!(lines[4], "@@OMP ERR unknown command BOGUS");
        assert_eq!(lines.len(), 5);
    }

    #[test]
    fn protocol_probes_consumes_payload_before_state_error() {
        let mut input = Vec::new();
        input.extend_from_slice(b"PROBES 1\n");
        input.extend_from_slice(&1.5_f32.to_le_bytes());
        input.extend_from_slice(&2.5_f32.to_le_bytes());
        input.extend_from_slice(&0.5_f32.to_le_bytes());
        input.extend_from_slice(b"BOGUS\nQUIT\n");

        let mut out = Vec::new();
        run_loop(Cursor::new(&input), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "@@OMP ERR PROBES needs INIT first");
        assert_eq!(lines[1], "@@OMP ERR unknown command BOGUS");
        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn protocol_truncated_payload_returns_framing_error() {
        let input = b"PROBES 2\n\x00\x00\x00\x00";
        let mut out = Vec::new();
        let err = run_loop(Cursor::new(&input[..]), &mut out).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("@@OMP ERR payload ended early"));
    }

    #[test]
    fn protocol_eof_exits_cleanly() {
        let mut out = Vec::new();
        run_loop(Cursor::new(&b""[..]), &mut out).unwrap();
        assert!(out.is_empty());
    }
}
