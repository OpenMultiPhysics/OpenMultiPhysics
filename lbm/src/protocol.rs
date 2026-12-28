//! Protocol v3 line parser, binary payload framing, and `@@OMP` reply emitter (`lbm/PROTOCOL.md`).

use std::borrow::Cow;
use std::fmt;
use std::io::{self, BufRead, ErrorKind, Write};
use std::path::Path;
use std::time::Instant;

use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::runtime::available_runtimes;
use crate::host::engine::{LbmEngine, StepTimingBreakdown, parse_i64, step_timing_enabled};
use crate::host::objects::ObjectGeomKind;
use crate::shm::ShmChannel;

/// Optional command-loop configuration flags passed by `omp-lbm` CLI options.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProtocolOpts {
    /// When `true`, `INIT` defaults to `FP16S` shifted-population storage unless the caller
    /// explicitly specifies `fp=` (so `fp=FP32` still locks FP32).
    pub default_fp16s: bool,
}

/// Runs the blocking Protocol v3 stdin/stdout command loop until `QUIT`, EOF, or error.
///
/// Protocol and GPU errors emit `@@OMP ERR <message>` without exiting the process.
/// Unrecoverable stdin binary payload framing errors emit `@@OMP ERR <message>` and
/// return an `io::Error` so the binary exits with non-zero status.
pub fn run_stdio_loop() -> io::Result<()> {
    run_stdio_loop_with_opts(ProtocolOpts::default())
}

/// Runs the blocking Protocol v3 stdin/stdout command loop with explicit [`ProtocolOpts`].
pub fn run_stdio_loop_with_opts(opts: ProtocolOpts) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_loop_with_opts(stdin.lock(), io::BufWriter::new(stdout.lock()), opts)
}

#[derive(Debug)]
enum FrameErr {
    Framing(String),
    Io(io::Error),
}

impl From<io::Error> for FrameErr {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

struct LoopState {
    engine: Option<LbmEngine>,
    shm: Option<ShmChannel>,
    /// Pending Host -> Helper Region A descriptor from a `SHM <offset> <bytes>` framing line.
    pending_shm_in: Option<(usize, usize)>,
    /// Reusable line scratch buffer for `OBJECT`/`FILL` `MESH`/`POLY` sub-headers.
    header_buf: Vec<u8>,
    opts: ProtocolOpts,
    /// Optional `OMP_LBM_STEP_TIMING=1` accumulators between consecutive `STEP` calls.
    idle_wait_us: u64,
    pre_cmds_count: u32,
    pre_cmds_us: u64,
    last_step_timing: Option<(u64, f64, StepTimingBreakdown, Instant)>,
}

impl LoopState {
    fn new(opts: ProtocolOpts) -> Self {
        Self {
            engine: None,
            shm: None,
            pending_shm_in: None,
            header_buf: Vec::with_capacity(128),
            opts,
            idle_wait_us: 0,
            pre_cmds_count: 0,
            pre_cmds_us: 0,
            last_step_timing: None,
        }
    }
}

/// Generic `BufRead` / `Write` command loop (testable without spawning a subprocess).
pub fn run_loop<R: BufRead, W: Write>(reader: R, writer: W) -> io::Result<()> {
    run_loop_with_opts(reader, writer, ProtocolOpts::default())
}

/// Generic `BufRead` / `Write` command loop with explicit [`ProtocolOpts`].
pub fn run_loop_with_opts<R: BufRead, W: Write>(mut reader: R, mut writer: W, opts: ProtocolOpts) -> io::Result<()> {
    let mut state = LoopState::new(opts);
    let mut raw = Vec::with_capacity(256);

    let timing_on = step_timing_enabled();
    loop {
        raw.clear();
        let t_read0 = timing_on.then(Instant::now);
        let n = reader.read_until(b'\n', &mut raw)?;
        if let Some(tr0) = t_read0 {
            state.idle_wait_us = state.idle_wait_us.saturating_add(tr0.elapsed().as_micros() as u64);
        }
        if n == 0 {
            return Ok(());
        }

        let line = match std::str::from_utf8(&raw) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => String::from_utf8_lossy(&raw),
        };
        let trimmed = line.trim_end_matches(['\r', '\n']).trim();
        if trimmed.is_empty() {
            continue;
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        let cmd = tokens[0];

        if cmd == "SHM" {
            match parse_shm_descriptor(&tokens, state.shm.as_ref()) {
                Ok(desc) => {
                    if state.pending_shm_in.is_some() {
                        let msg = "SHM: duplicate descriptor before payload command".to_string();
                        let _ = write_err(&mut writer, &msg);
                        let _ = writer.flush();
                        return Err(io::Error::new(ErrorKind::InvalidData, msg));
                    }
                    state.pending_shm_in = Some(desc);
                    continue;
                }
                Err(msg) => {
                    let _ = write_err(&mut writer, &msg);
                    let _ = writer.flush();
                    return Err(io::Error::new(ErrorKind::InvalidData, msg));
                }
            }
        }

        let t_cmd0 = (timing_on && cmd != "STEP").then(Instant::now);
        let outcome = handle_command(cmd, trimmed, &tokens, &mut reader, &mut writer, &mut state);
        match outcome {
            Ok(true) => return Ok(()),
            Ok(false) => {
                if state.pending_shm_in.is_some() {
                    let msg = format!("SHM: unused descriptor before command {cmd}");
                    let _ = write_err(&mut writer, &msg);
                    let _ = writer.flush();
                    return Err(io::Error::new(ErrorKind::InvalidData, msg));
                }
                writer.flush()?;
                if let Some(tc0) = t_cmd0 {
                    state.pre_cmds_count = state.pre_cmds_count.saturating_add(1);
                    state.pre_cmds_us = state.pre_cmds_us.saturating_add(tc0.elapsed().as_micros() as u64);
                } else if let Some((t_cur, mlups, tb, t_rep0)) = state.last_step_timing.take() {
                    let reply_us = t_rep0.elapsed().as_micros() as u64;
                    eprintln!(
                        "[omp-lbm timing] t={t_cur} n={} field={} pre_cmds={}({:.3}ms) idle={:.3}ms \
                         setup={:.3}ms kernels={:.3}ms post_gpu={:.3}ms readback={:.3}ms \
                         post_cpu={:.3}ms reply={:.3}ms step_total={:.3}ms mlups={mlups:.1}",
                        tb.n_steps,
                        u8::from(tb.field),
                        state.pre_cmds_count,
                        state.pre_cmds_us as f64 * 1e-3,
                        state.idle_wait_us as f64 * 1e-3,
                        tb.setup_us as f64 * 1e-3,
                        tb.kernels_us as f64 * 1e-3,
                        tb.post_gpu_us as f64 * 1e-3,
                        tb.readback_us as f64 * 1e-3,
                        tb.post_cpu_us as f64 * 1e-3,
                        reply_us as f64 * 1e-3,
                        tb.total_us as f64 * 1e-3,
                    );
                    state.idle_wait_us = 0;
                    state.pre_cmds_count = 0;
                    state.pre_cmds_us = 0;
                }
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

fn parse_shm_descriptor(tokens: &[&str], shm: Option<&ShmChannel>) -> Result<(usize, usize), String> {
    let ch = shm.ok_or_else(|| "SHM: shared-memory channel is not attached".to_string())?;
    if tokens.len() != 3 {
        return Err(format!("SHM: expected \"SHM <offset> <bytes>\", got {} tokens", tokens.len()));
    }
    let offset = tokens[1].parse::<usize>().map_err(|_| format!("SHM: bad offset {}", tokens[1]))?;
    let bytes = tokens[2].parse::<usize>().map_err(|_| format!("SHM: bad byte length {}", tokens[2]))?;
    let end = offset.checked_add(bytes).ok_or_else(|| "SHM: offset + bytes overflow".to_string())?;
    if end > ch.half_bytes() {
        return Err(format!("SHM: descriptor {offset}..{end} exceeds Region A capacity {}", ch.half_bytes()));
    }
    Ok((offset, bytes))
}

/// Returns `Ok(true)` on `QUIT`, `Ok(false)` on normal command completion.
fn handle_command<R: BufRead, W: Write>(
    cmd: &str,
    trimmed_line: &str,
    tokens: &[&str],
    reader: &mut R,
    writer: &mut W,
    state: &mut LoopState,
) -> Result<bool, FrameErr> {
    let engine = &mut state.engine;
    match cmd {
        "QUIT" => return Ok(true),
        "SHM_ATTACH" => {
            if tokens.len() < 3 {
                write_err(writer, "SHM_ATTACH expects <total_bytes> <path>")?;
            } else {
                let rest = trimmed_line.strip_prefix("SHM_ATTACH").map(str::trim_start).unwrap_or("");
                let Some((size_tok, path_raw)) = rest.split_once(char::is_whitespace) else {
                    write_err(writer, "SHM_ATTACH expects <total_bytes> <path>")?;
                    return Ok(false);
                };
                let path_str = path_raw.trim();
                match size_tok.parse::<usize>() {
                    Err(_) => write_err(writer, &format!("SHM_ATTACH: bad size {size_tok}"))?,
                    Ok(total_bytes) => match ShmChannel::open(Path::new(path_str), total_bytes) {
                        Ok(ch) => {
                            let half = ch.half_bytes();
                            state.shm = Some(ch);
                            writeln!(writer, "@@OMP SHM OK {half}")?;
                            writeln!(writer, "@@OMP END")?;
                        }
                        Err(err) => write_err(writer, &format!("SHM_ATTACH: {err}"))?,
                    },
                }
            }
        }
        "HELLO" => {
            if tokens.len() != 1 {
                write_err(writer, &format!("HELLO expects 0 arguments, got {}", tokens.len() - 1))?;
            } else {
                let runtimes = available_runtimes().join(",");
                write_hello(writer, &runtimes)?;
            }
        }
        "DEVICES" => {
            if tokens.len() != 1 {
                write_err(writer, &format!("DEVICES expects 0 arguments, got {}", tokens.len() - 1))?;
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
                let init_res = if state.opts.default_fp16s
                    && tokens.len() >= 11
                    && !tokens[11..].iter().any(|kv| kv.starts_with("fp="))
                {
                    let mut owned: Vec<&str> = Vec::with_capacity(tokens.len() + 1);
                    owned.extend_from_slice(tokens);
                    owned.push("fp=FP16S");
                    LbmEngine::init(&owned)
                } else {
                    LbmEngine::init(tokens)
                };
                match init_res {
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
        "WALL_FORCE" => match engine.as_mut() {
            None => write_err(writer, "WALL_FORCE needs INIT first")?,
            Some(eng) => match eng.set_wall_force(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "IBB" => match engine.as_mut() {
            None => write_err(writer, "IBB needs INIT first")?,
            Some(eng) if tokens.len() == 2 && tokens[1] == "STATS" => match eng.ibb_stats_lines() {
                Ok(lines) => {
                    for line in lines {
                        writeln!(writer, "@@OMP {line}")?;
                    }
                    writeln!(writer, "@@OMP END")?;
                }
                Err(err) => write_err(writer, &err)?,
            },
            Some(eng) => match eng.set_ibb(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "LEVEL" => match engine.as_mut() {
            None => write_err(writer, "LEVEL needs INIT first")?,
            Some(eng) if tokens.len() == 2 && tokens[1] == "STATS" => match eng.level_stats_lines() {
                Ok(lines) => {
                    for line in lines {
                        writeln!(writer, "@@OMP {line}")?;
                    }
                    writeln!(writer, "@@OMP END")?;
                }
                Err(err) => write_err(writer, &err)?,
            },
            Some(eng) => match eng.set_level(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "PROBEMODE" => match engine.as_mut() {
            None => write_err(writer, "PROBEMODE needs INIT first")?,
            Some(eng) => match eng.set_probe_mode(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "STARTUP" => match engine.as_mut() {
            None => write_err(writer, "STARTUP needs INIT first")?,
            Some(eng) => match eng.set_startup(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "OBJECT" => {
            if tokens.len() < 3 {
                return Err(FrameErr::Framing("OBJECT: expected OBJECT id kind marker and a payload".to_string()));
            }
            let (kind, keyword, stride) = match tokens[2] {
                "mesh" => (ObjectGeomKind::Mesh, "MESH", 9usize),
                "poly" => (ObjectGeomKind::Poly, "POLY", 2usize),
                other => {
                    return Err(FrameErr::Framing(format!("OBJECT: unknown kind {other} (mesh poly)")));
                }
            };
            let geom = read_mesh_or_poly_payload(
                "OBJECT",
                keyword,
                stride,
                reader,
                state.shm.as_ref(),
                &mut state.pending_shm_in,
                &mut state.header_buf,
            )?;
            if tokens.len() != 4 {
                write_err(writer, &format!("OBJECT expects 3 arguments, got {}", tokens.len() - 1))?;
            } else {
                match engine.as_mut() {
                    None => write_err(writer, "OBJECT needs INIT first")?,
                    Some(eng) => match (parse_i64("OBJECT", tokens[1]), parse_i64("OBJECT", tokens[3])) {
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
        "TWALL" => match engine.as_mut() {
            None => write_err(writer, "TWALL needs INIT first")?,
            Some(eng) => match eng.set_twall(tokens) {
                Ok(Some((id, cells))) => {
                    writeln!(writer, "@@OMP TWALL {id} {cells}")?;
                    writeln!(writer, "@@OMP END")?;
                }
                Ok(None) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "TWALL_FIELD" => {
            // Supports `TWALL_FIELD <id> off`, inline values `TWALL_FIELD <id> nx ny nz ox oy oz dx v0 ...`,
            // or binary/SHM payload immediately following `TWALL_FIELD <id> nx ny nz ox oy oz dx`.
            let payload_opt = if tokens.len() == 9 && tokens[2] != "off" {
                let mut dims = [0_usize; 3];
                for (k, tok) in tokens[2..5].iter().enumerate() {
                    let Ok(d) = tok.parse::<i64>() else {
                        return Err(FrameErr::Framing(format!("TWALL_FIELD: bad grid dim {tok}")));
                    };
                    if !(1..=256).contains(&d) {
                        return Err(FrameErr::Framing(format!("TWALL_FIELD: grid dim out of range: {d}")));
                    }
                    dims[k] = d as usize;
                }
                let count = dims[0]
                    .checked_mul(dims[1])
                    .and_then(|v| v.checked_mul(dims[2]))
                    .filter(|&n| n <= 1_000_000)
                    .ok_or_else(|| FrameErr::Framing("TWALL_FIELD: grid cell count exceeds 1,000,000".to_string()))?;
                Some(read_f32_payload_or_shm(reader, count, state.shm.as_ref(), &mut state.pending_shm_in)?)
            } else {
                None
            };
            match engine.as_mut() {
                None => write_err(writer, "TWALL_FIELD needs INIT first")?,
                Some(eng) => match eng.set_twall_field(tokens, payload_opt.as_deref()) {
                    Ok(Some((id, cells))) => {
                        writeln!(writer, "@@OMP TWALL_FIELD {id} {cells}")?;
                        writeln!(writer, "@@OMP END")?;
                    }
                    Ok(None) => writeln!(writer, "@@OMP END")?,
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        "SCALAR_SOURCE" => match engine.as_mut() {
            None => write_err(writer, "SCALAR_SOURCE needs INIT first")?,
            Some(eng) => match eng.set_scalar_source(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "SC_T" => match engine.as_mut() {
            None => write_err(writer, "SC_T needs INIT first")?,
            Some(eng) => match eng.set_sc_t(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "ABL_INLET" => match engine.as_mut() {
            None => write_err(writer, "ABL_INLET needs INIT first")?,
            Some(eng) => match eng.set_abl_inlet(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "WALL_VEL" => match engine.as_mut() {
            None => write_err(writer, "WALL_VEL needs INIT first")?,
            Some(eng) => match eng.set_wall_vel(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "SCALARS" => match engine.as_mut() {
            None => write_err(writer, "SCALARS needs INIT first")?,
            Some(eng) => match eng.set_scalars(tokens) {
                Ok((ns, nt, bpc)) => {
                    writeln!(writer, "@@OMP SCALARS {ns} {nt} {bpc}")?;
                    writeln!(writer, "@@OMP END")?;
                }
                Err(err) => write_err(writer, &err)?,
            },
        },
        "SPINIT" => match engine.as_mut() {
            None => write_err(writer, "SPINIT needs INIT first")?,
            Some(eng) => match eng.set_spinit(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "SPFACE" => match engine.as_mut() {
            None => write_err(writer, "SPFACE needs INIT first")?,
            Some(eng) => match eng.set_spface(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "SOURCE" => {
            if tokens.len() < 6 {
                return Err(FrameErr::Framing("SOURCE: expected SOURCE id n m h T Y... and a payload".to_string()));
            }
            let Ok(n) = tokens[2].parse::<i64>() else {
                return Err(FrameErr::Framing(format!("SOURCE: bad count {}", tokens[2])));
            };
            if !(0..=10_000_000).contains(&n) {
                return Err(FrameErr::Framing(format!("SOURCE: bad count {}", tokens[2])));
            }
            let payload =
                read_f32_payload_or_shm(reader, (n as usize) * 3, state.shm.as_ref(), &mut state.pending_shm_in)?;
            match engine.as_mut() {
                None => write_err(writer, "SOURCE needs INIT first")?,
                Some(eng) => match eng.set_source(tokens, &payload) {
                    Ok(Some(cells)) => {
                        let id = tokens[1].parse::<i64>().unwrap_or(0);
                        writeln!(writer, "@@OMP SOURCE {id} {cells}")?;
                        writeln!(writer, "@@OMP END")?;
                    }
                    Ok(None) => writeln!(writer, "@@OMP END")?,
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        "QWALL" => match engine.as_mut() {
            None => write_err(writer, "QWALL needs INIT first")?,
            Some(eng) => match eng.set_qwall(tokens) {
                Ok(Some((id, cells))) => {
                    writeln!(writer, "@@OMP QWALL {id} {cells}")?;
                    writeln!(writer, "@@OMP END")?;
                }
                Ok(None) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "REACT" => {
            if tokens.len() < 2 {
                return Err(FrameErr::Framing(
                    "REACT: expected REACT nr p dt cap th_lo th_hi winv_rest smax and a payload".to_string(),
                ));
            }
            let Ok(nr) = tokens[1].parse::<i64>() else {
                return Err(FrameErr::Framing(format!("REACT: bad reaction count {}", tokens[1])));
            };
            if !(0..=4).contains(&nr) {
                return Err(FrameErr::Framing("REACT: the number of reactions must be 0 ... 4".to_string()));
            }
            let sc_ns = engine.as_ref().map_or(0, LbmEngine::scalars_ns) as usize;
            let n_floats = if nr > 0 { 64 + sc_ns + (nr as usize) * (10 + sc_ns) } else { 0 };
            let payload = read_f32_payload_or_shm(reader, n_floats, state.shm.as_ref(), &mut state.pending_shm_in)?;
            match engine.as_mut() {
                None => write_err(writer, "REACT needs INIT first")?,
                Some(eng) => match eng.set_react(tokens, &payload) {
                    Ok(()) => writeln!(writer, "@@OMP END")?,
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        "IBMCFG" => match engine.as_mut() {
            None => write_err(writer, "IBMCFG needs INIT first")?,
            Some(eng) => match eng.set_ibmcfg(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "IBM" => {
            if tokens.len() != 13 {
                return Err(FrameErr::Framing(
                    "IBM: expected IBM id n cx cy cz vx vy vz wx wy wz mode and a payload".to_string(),
                ));
            }
            let Ok(n) = tokens[2].parse::<i64>() else {
                return Err(FrameErr::Framing(format!("IBM: bad count {}", tokens[2])));
            };
            if !(0..=50_000_000).contains(&n) {
                return Err(FrameErr::Framing(format!("IBM: bad count {}", tokens[2])));
            }
            let payload =
                read_f32_payload_or_shm(reader, (n as usize) * 10, state.shm.as_ref(), &mut state.pending_shm_in)?;
            match engine.as_mut() {
                None => write_err(writer, "IBM needs INIT first")?,
                Some(eng) => match eng.set_ibm(tokens, payload) {
                    Ok(()) => writeln!(writer, "@@OMP END")?,
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        "SAVE" => match engine.as_mut() {
            None => write_err(writer, "SAVE needs INIT first")?,
            Some(eng) => match eng.save_state(tokens) {
                Ok(bytes) => {
                    writeln!(writer, "@@OMP SAVED {bytes}")?;
                    writeln!(writer, "@@OMP END")?;
                }
                Err(err) => write_err(writer, &err)?,
            },
        },
        "RESTORE" => match engine.as_mut() {
            None => write_err(writer, "RESTORE needs INIT first")?,
            Some(eng) => match eng.restore_state(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "PROBES" => {
            if tokens.len() != 2 {
                return Err(FrameErr::Framing("PROBES: expected PROBES n and a payload".to_string()));
            }
            let Ok(n) = tokens[1].parse::<i64>() else {
                return Err(FrameErr::Framing(format!("PROBES: bad count {}", tokens[1])));
            };
            if !(0..=10_000_000).contains(&n) {
                return Err(FrameErr::Framing(format!("PROBES: bad count {}", tokens[1])));
            }
            let payload =
                read_f32_payload_or_shm(reader, (n as usize) * 3, state.shm.as_ref(), &mut state.pending_shm_in)?;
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
                return Err(FrameErr::Framing("VFORCE: expected VFORCE id n and a payload".to_string()));
            }
            let Ok(n) = tokens[2].parse::<i64>() else {
                return Err(FrameErr::Framing(format!("VFORCE: bad count {}", tokens[2])));
            };
            if !(0..=100_000_000).contains(&n) {
                return Err(FrameErr::Framing(format!("VFORCE: bad count {}", tokens[2])));
            }
            let payload =
                read_f32_payload_or_shm(reader, (n as usize) * 6, state.shm.as_ref(), &mut state.pending_shm_in)?;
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
                write_err(writer, &format!("START expects 0 arguments, got {}", tokens.len() - 1))?;
            } else {
                match engine.as_mut() {
                    None => write_err(writer, "START needs INIT first")?,
                    Some(eng) => match eng.start() {
                        Ok(info) => {
                            writeln!(writer, "@@OMP STARTED {}", info.total_memory_mb)?;
                            writeln!(
                                writer,
                                "@@OMP DOMAINS {} {} {} {}",
                                info.domains.len(),
                                info.split[0],
                                info.split[1],
                                info.split[2]
                            )?;
                            for dom in &info.domains {
                                writeln!(
                                    writer,
                                    "@@OMP DOMAIN {} {} {} {} {} {} {} {} {} {}",
                                    dom.sid,
                                    dom.device_id,
                                    dom.runtime,
                                    dom.ox,
                                    dom.oy,
                                    dom.oz,
                                    dom.inx,
                                    dom.iny,
                                    dom.inz,
                                    dom.memory_mb
                                )?;
                            }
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
                    if let Some(tb) = out.timing {
                        state.last_step_timing = Some((out.t, out.mlups, tb, Instant::now()));
                    }
                    if let Some(ch) = state.shm.as_mut() {
                        ch.reset_tx_cursor();
                    }
                    writeln!(writer, "@@OMP STEP {} {} {}", out.t, fmt_f32(out.max_u), fmt_f64(out.mlups))?;
                    if let Some(heat) = out.heat {
                        writeln!(writer, "@@OMP HEAT {}", fmt_f64(heat))?;
                    }
                    if let Some((tmin, tmax)) = out.trange {
                        writeln!(writer, "@@OMP TRANGE {} {}", fmt_f64(tmin), fmt_f64(tmax))?;
                    }
                    if let Some((rlo, rhi, mahi)) = out.comp_extrema {
                        writeln!(writer, "@@OMP COMP {:e} {:e} {:e}", rlo, rhi, mahi)?;
                    }
                    if let Some(fs) = &out.fs {
                        writeln!(
                            writer,
                            "@@OMP FS {} {} {}",
                            fmt_f64(fs.liquid_volume),
                            fmt_f64(fs.liquid_mass),
                            fmt_f64(fs.interface_area)
                        )?;
                    }
                    if let Some((sub_max, fl, fin)) = &out.scal {
                        write!(writer, "@@OMP SCAL {sub_max}")?;
                        for &x in fl {
                            write!(writer, " {}", fmt_f64(x))?;
                        }
                        writeln!(writer)?;
                        write!(writer, "@@OMP SCALIN")?;
                        for &x in fin {
                            write!(writer, " {}", fmt_f64(x))?;
                        }
                        writeln!(writer)?;
                    }
                    if let Some((sub_max, burned)) = &out.chem {
                        write!(writer, "@@OMP CHEM {}", fmt_f32(*sub_max))?;
                        for &x in burned {
                            write!(writer, " {}", fmt_f64(x))?;
                        }
                        writeln!(writer)?;
                    }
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
                    for (id, dims, qbins) in &out.qfields {
                        let bytes = qbins.len() * std::mem::size_of::<f32>();
                        write_step_f32_payload(
                            writer,
                            state.shm.as_mut(),
                            &format!("@@OMP QFIELD {id} {} {} {} {bytes}", dims[0], dims[1], dims[2]),
                            qbins,
                        )?;
                    }
                    if let Some((wf, wt)) = out.wall_force {
                        writeln!(
                            writer,
                            "@@OMP FWALL {} {} {} {} {} {}",
                            fmt_f32(wf[0]),
                            fmt_f32(wf[1]),
                            fmt_f32(wf[2]),
                            fmt_f32(wt[0]),
                            fmt_f32(wt[1]),
                            fmt_f32(wt[2])
                        )?;
                    }
                    for ibm in &out.ibm {
                        writeln!(
                            writer,
                            "@@OMP IBMT {} {} {} {} {} {} {}",
                            ibm.id,
                            fmt_f64(ibm.force[0]),
                            fmt_f64(ibm.force[1]),
                            fmt_f64(ibm.force[2]),
                            fmt_f64(ibm.torque[0]),
                            fmt_f64(ibm.torque[1]),
                            fmt_f64(ibm.torque[2])
                        )?;
                        if let Some(enc) = ibm.enclosed {
                            writeln!(
                                writer,
                                "@@OMP IBMP {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                                ibm.id,
                                fmt_f64(enc.vol),
                                fmt_f64(enc.p0[0]),
                                fmt_f64(enc.p0[1]),
                                fmt_f64(enc.p0[2]),
                                fmt_f64(enc.l0[0]),
                                fmt_f64(enc.l0[1]),
                                fmt_f64(enc.l0[2]),
                                fmt_f64(enc.p1[0]),
                                fmt_f64(enc.p1[1]),
                                fmt_f64(enc.p1[2]),
                                fmt_f64(enc.l1[0]),
                                fmt_f64(enc.l1[1]),
                                fmt_f64(enc.l1[2])
                            )?;
                        }
                        let bytes = ibm.mean.len() * std::mem::size_of::<f32>();
                        let n_mk = ibm.mean.len() / crate::host::ibm::IBM_MS_STRIDE;
                        write_step_f32_payload(
                            writer,
                            state.shm.as_mut(),
                            &format!("@@OMP IBMF {} {n_mk} {bytes}", ibm.id),
                            &ibm.mean,
                        )?;
                    }
                    for ps in &out.part_stats {
                        let m = &ps.metrics;
                        writeln!(
                            writer,
                            "@@OMP PSTATS {} {} {} {} {} {} {} {} {} {} {} {}",
                            ps.id,
                            m.active_count,
                            fmt_f64(m.sum_pos[0]),
                            fmt_f64(m.sum_pos[1]),
                            fmt_f64(m.sum_pos[2]),
                            fmt_f64(m.sum_vel[0]),
                            fmt_f64(m.sum_vel[1]),
                            fmt_f64(m.sum_vel[2]),
                            fmt_f64(m.sum_speed),
                            fmt_f64(m.max_speed),
                            fmt_f64(m.sum_v2),
                            u8::from(m.non_finite),
                        )?;
                    }
                    for part in &out.part {
                        let bytes = part.data.len() * std::mem::size_of::<f32>();
                        write_step_f32_payload(
                            writer,
                            state.shm.as_mut(),
                            &format!("@@OMP PART {} {} {bytes} {}", part.id, part.n_out, part.stride),
                            &part.data,
                        )?;
                    }
                    for (idx, p) in out.probes.iter().enumerate() {
                        write!(writer, "@@OMP P {idx}")?;
                        for &v in p {
                            write!(writer, " {}", fmt_f32(v))?;
                        }
                        writeln!(writer)?;
                    }
                    if let Some((w, h, payload)) = out.field {
                        let bytes = payload.len() * std::mem::size_of::<f32>();
                        write_step_f32_payload(
                            writer,
                            state.shm.as_mut(),
                            &format!("@@OMP FIELD {w} {h} {bytes}"),
                            &payload,
                        )?;
                    }
                    if let Some((w, h, d, payload)) = out.volume {
                        let bytes = payload.len() * std::mem::size_of::<f32>();
                        write_step_f32_payload(
                            writer,
                            state.shm.as_mut(),
                            &format!("@@OMP VOLUME {w} {h} {d} {bytes}"),
                            &payload,
                        )?;
                    }
                    writeln!(writer, "@@OMP END")?;
                }
                Err(err) => write_err(writer, &err)?,
            },
        },
        "BUDGET" => match engine.as_mut() {
            None => write_err(writer, "BUDGET needs INIT first")?,
            Some(eng) => match eng.budget(tokens) {
                Ok(b) => {
                    write!(writer, "@@OMP BUDGET")?;
                    for &v in &b.vals {
                        write!(writer, " {}", fmt_f64(v))?;
                    }
                    writeln!(writer)?;
                    if let Some(sb) = b.scal_budget {
                        write!(writer, "@@OMP SCALBUDGET")?;
                        for &v in &sb {
                            write!(writer, " {}", fmt_f64(v))?;
                        }
                        writeln!(writer)?;
                    }
                    writeln!(writer, "@@OMP END")?;
                }
                Err(err) => write_err(writer, &err)?,
            },
        },
        "FILL" => {
            let geom = if tokens.len() >= 2 && tokens[1] == "mesh" {
                read_mesh_or_poly_payload(
                    "FILL",
                    "MESH",
                    9,
                    reader,
                    state.shm.as_ref(),
                    &mut state.pending_shm_in,
                    &mut state.header_buf,
                )?
            } else if tokens.len() >= 2 && tokens[1] == "poly" {
                read_mesh_or_poly_payload(
                    "FILL",
                    "POLY",
                    2,
                    reader,
                    state.shm.as_ref(),
                    &mut state.pending_shm_in,
                    &mut state.header_buf,
                )?
            } else {
                Vec::new()
            };
            match engine.as_mut() {
                None => write_err(writer, "FILL needs INIT first")?,
                Some(eng) => match eng.set_fill(tokens, geom) {
                    Ok(()) => writeln!(writer, "@@OMP END")?,
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        "SURFTENS" => match engine.as_mut() {
            None => write_err(writer, "SURFTENS needs INIT first")?,
            Some(eng) => match eng.set_surftens(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "CONTACT_ANGLE" => match engine.as_mut() {
            None => write_err(writer, "CONTACT_ANGLE needs INIT first")?,
            Some(eng) => match eng.set_contact_angle(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "WAVE" => match engine.as_mut() {
            None => write_err(writer, "WAVE needs INIT first")?,
            Some(eng) => match eng.set_wave(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "RHEOLOGY" => match engine.as_mut() {
            None => write_err(writer, "RHEOLOGY needs INIT first")?,
            Some(eng) => match eng.set_rheology(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "FROZEN_FLOW" => match engine.as_mut() {
            None => write_err(writer, "FROZEN_FLOW needs INIT first")?,
            Some(eng) => match eng.set_frozen_flow(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "POROUS" => match engine.as_mut() {
            None => write_err(writer, "POROUS needs INIT first")?,
            Some(eng) => match eng.set_porous(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "PSEED" => {
            if tokens.len() < 3 {
                return Err(FrameErr::Framing(
                    "PSEED: expected PSEED id n mode rho_p [options] and a payload".to_string(),
                ));
            }
            let Ok(n) = tokens[2].parse::<i64>() else {
                return Err(FrameErr::Framing(format!("PSEED: bad count {}", tokens[2])));
            };
            if !(0..=100_000_000).contains(&n) {
                return Err(FrameErr::Framing(format!("PSEED: bad count {}", tokens[2])));
            }
            let payload =
                read_f32_payload_or_shm(reader, (n as usize) * 3, state.shm.as_ref(), &mut state.pending_shm_in)?;
            match engine.as_mut() {
                None => write_err(writer, "PSEED needs INIT first")?,
                Some(eng) => match eng.set_pseed(tokens, payload) {
                    Ok(()) => writeln!(writer, "@@OMP END")?,
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        "PREMOVE" => match engine.as_mut() {
            None => write_err(writer, "PREMOVE needs INIT first")?,
            Some(eng) => match eng.premove(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "MHD" => match engine.as_mut() {
            None => write_err(writer, "MHD needs INIT first")?,
            Some(eng) => match eng.set_mhd(tokens) {
                Ok(()) => writeln!(writer, "@@OMP END")?,
                Err(err) => write_err(writer, &err)?,
            },
        },
        "DEP_FIELD" => {
            let payload = if tokens.len() >= 7 && tokens[3] == "grid" {
                let mut dims = [0_usize; 3];
                for (k, tok) in tokens[4..7].iter().enumerate() {
                    let Ok(d) = tok.parse::<i64>() else {
                        return Err(FrameErr::Framing(format!("DEP_FIELD: bad grid dim {tok}")));
                    };
                    if !(1..=4096).contains(&d) {
                        return Err(FrameErr::Framing(format!("DEP_FIELD: grid dim out of range: {d}")));
                    }
                    dims[k] = d as usize;
                }
                let n_cells = dims[0]
                    .checked_mul(dims[1])
                    .and_then(|v| v.checked_mul(dims[2]))
                    .filter(|&n| n <= 64_000_000)
                    .ok_or_else(|| FrameErr::Framing("DEP_FIELD: grid dimensions overflow".to_string()))?;
                Some(read_f32_payload_or_shm(reader, n_cells * 3, state.shm.as_ref(), &mut state.pending_shm_in)?)
            } else {
                None
            };
            match engine.as_mut() {
                None => write_err(writer, "DEP_FIELD needs INIT first")?,
                Some(eng) => match eng.set_dep_field(tokens, payload) {
                    Ok(()) => writeln!(writer, "@@OMP END")?,
                    Err(err) => write_err(writer, &err)?,
                },
            }
        }
        _ => {
            write_err(writer, &format!("unknown command {cmd}"))?;
        }
    }

    Ok(false)
}

fn read_mesh_or_poly_payload<R: BufRead>(
    cmd: &str,
    keyword: &str,
    stride: usize,
    reader: &mut R,
    shm: Option<&ShmChannel>,
    pending_shm_in: &mut Option<(usize, usize)>,
    header_buf: &mut Vec<u8>,
) -> Result<Vec<f32>, FrameErr> {
    loop {
        header_buf.clear();
        let n = reader.read_until(b'\n', header_buf)?;
        if n == 0 {
            return Err(FrameErr::Framing(format!("{cmd}: missing {keyword} line")));
        }
        let header = match std::str::from_utf8(header_buf) {
            Ok(s) => Cow::Borrowed(s),
            Err(_) => String::from_utf8_lossy(header_buf),
        };
        let h: Vec<&str> = header.trim_end_matches(['\r', '\n']).split_whitespace().collect();
        if h.first().copied() == Some("SHM") {
            let desc = parse_shm_descriptor(&h, shm).map_err(FrameErr::Framing)?;
            if pending_shm_in.is_some() {
                return Err(FrameErr::Framing(format!("{cmd}: duplicate SHM descriptor before {keyword}")));
            }
            *pending_shm_in = Some(desc);
            continue;
        }
        if h.len() != 2 || h[0] != keyword {
            return Err(FrameErr::Framing(format!("{cmd}: expected \"{keyword} <count>\", got \"{}\"", header.trim())));
        }
        let Ok(count) = h[1].parse::<i64>() else {
            return Err(FrameErr::Framing(format!("{cmd}: bad {keyword} count {}", h[1])));
        };
        if !(0..=50_000_000).contains(&count) {
            return Err(FrameErr::Framing(format!("{cmd}: bad {keyword} count {}", h[1])));
        }
        return read_f32_payload_or_shm(reader, (count as usize) * stride, shm, pending_shm_in);
    }
}

fn read_f32_payload_or_shm<R: BufRead>(
    reader: &mut R,
    count: usize,
    shm: Option<&ShmChannel>,
    pending_shm_in: &mut Option<(usize, usize)>,
) -> Result<Vec<f32>, FrameErr> {
    if let Some((offset, bytes)) = pending_shm_in.take() {
        let ch = shm.ok_or_else(|| FrameErr::Framing("SHM: shared-memory channel is not attached".to_string()))?;
        return ch.read_rx_f32(offset, bytes, count).map_err(FrameErr::Framing);
    }
    read_f32_payload(reader, count)
}

fn write_step_f32_payload<W: Write>(
    writer: &mut W,
    shm: Option<&mut ShmChannel>,
    header_line: &str,
    data: &[f32],
) -> io::Result<()> {
    if let Some(ch) = shm
        && let Some((offset, bytes)) = ch.write_tx_f32(data)
    {
        writeln!(writer, "@@OMP SHM {offset} {bytes}")?;
        writeln!(writer, "{header_line}")?;
        return Ok(());
    }
    writeln!(writer, "{header_line}")?;
    if !data.is_empty() {
        write_f32_le(writer, data)?;
    }
    Ok(())
}

fn read_f32_payload<R: BufRead>(reader: &mut R, count: usize) -> Result<Vec<f32>, FrameErr> {
    if count == 0 {
        return Ok(Vec::new());
    }
    #[cfg(target_endian = "little")]
    {
        let mut floats = vec![0.0_f32; count];
        let byte_buf: &mut [u8] = bytemuck::cast_slice_mut(&mut floats);
        match reader.read_exact(byte_buf) {
            Ok(()) => Ok(floats),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                Err(FrameErr::Framing(format!("payload ended early (expected {count} float32)")))
            }
            Err(e) => Err(FrameErr::Io(e)),
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut bytes = vec![0_u8; count * 4];
        match reader.read_exact(&mut bytes) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                return Err(FrameErr::Framing(format!("payload ended early (expected {count} float32)")));
            }
            Err(e) => return Err(FrameErr::Io(e)),
        }
        let floats = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(floats)
    }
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

struct FmtF32(f32);

impl fmt::Display for FmtF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_nan() {
            f.write_str("nan")
        } else if self.0 == 0.0 {
            f.write_str("0")
        } else {
            write!(f, "{}", self.0)
        }
    }
}

struct FmtF64(f64);

impl fmt::Display for FmtF64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_nan() {
            f.write_str("nan")
        } else if self.0 == 0.0 {
            f.write_str("0")
        } else {
            write!(f, "{}", self.0)
        }
    }
}

#[inline]
fn fmt_f32(v: f32) -> FmtF32 {
    FmtF32(v)
}

#[inline]
fn fmt_f64(v: f64) -> FmtF64 {
    FmtF64(v)
}

pub fn format_hello(version: &str, runtimes: &str) -> String {
    format!(
        "@@OMP HELLO proto=3 engine=omp-lbm/{version} runtimes={runtimes} \
         lattices=D2Q9,D3Q19,D3Q27 fp=FP32,FP16S fs=1 part=1 mgpu=1 \
         volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1 \
         frozen=1 porous=1 rheo=1 contact=1 wave=1 wdecomp=1 startup=1 mhd=1 dep=1 shm=1 pstats=1 comp=1 bulk=1 \
         ibb=2 ibbmass=1 probe=2 level=4 slip=1 sct=1 abl=1 twall_field=1"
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
    fn protocol_hello_phase7_commands_and_unknown_errors() {
        let mut input = Vec::new();
        input.extend_from_slice(b"HELLO\nTWALL 0 1.5\nFILL box 0 0 0 1 1 1\nSURFTENS 0.01\nPSEED 0 1 passive 1.0\n");
        for v in [1.0_f32, 2.0, 0.5] {
            input.extend_from_slice(&v.to_le_bytes());
        }
        input.extend_from_slice(
            b"PREMOVE 0\nOBJECT 0 mesh 0\nMESH 0\n\
              FROZEN_FLOW 1\nPOROUS 0 0 0 0 1 1 1 0.1 0 0 0 0 0\n\
              RHEOLOGY 0.1 0.01 1.0 0.5 2.0\nCONTACT_ANGLE 60\nWAVE x0 0.5 20 8 0 1\n\
              STARTUP ramp=100 hydro=1\nBOGUS 1 2\nQUIT\n",
        );

        let mut out = Vec::new();
        run_loop(Cursor::new(&input[..]), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();

        assert!(lines[0].starts_with("@@OMP HELLO proto=3 engine=omp-lbm/"));
        assert!(lines[0].contains("runtimes=wgpu"));
        assert!(lines[0].contains(
            "lattices=D2Q9,D3Q19,D3Q27 fp=FP32,FP16S fs=1 part=1 mgpu=1 \
             volume=1 ibm=2 gforce=1 species=1 react=1 heat=2 ibmp=1 save=1 \
             frozen=1 porous=1 rheo=1 contact=1 wave=1 wdecomp=1 startup=1"
        ));
        assert!(lines[0].contains("mhd=1 dep=1"));
        assert_eq!(lines[1], "@@OMP END");
        assert_eq!(lines[2], "@@OMP ERR TWALL needs INIT first");
        assert_eq!(lines[3], "@@OMP ERR FILL needs INIT first");
        assert_eq!(lines[4], "@@OMP ERR SURFTENS needs INIT first");
        assert_eq!(lines[5], "@@OMP ERR PSEED needs INIT first");
        assert_eq!(lines[6], "@@OMP ERR PREMOVE needs INIT first");
        assert_eq!(lines[7], "@@OMP ERR OBJECT needs INIT first");
        assert_eq!(lines[8], "@@OMP ERR FROZEN_FLOW needs INIT first");
        assert_eq!(lines[9], "@@OMP ERR POROUS needs INIT first");
        assert_eq!(lines[10], "@@OMP ERR RHEOLOGY needs INIT first");
        assert_eq!(lines[11], "@@OMP ERR CONTACT_ANGLE needs INIT first");
        assert_eq!(lines[12], "@@OMP ERR WAVE needs INIT first");
        assert_eq!(lines[13], "@@OMP ERR STARTUP needs INIT first");
        assert_eq!(lines[14], "@@OMP ERR unknown command BOGUS");
        assert_eq!(lines.len(), 15);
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
    fn protocol_abl_wall_vel_sct_scalar_source_and_twall_field_framing() {
        let mut input = Vec::new();
        input.extend_from_slice(b"SCALAR_SOURCE 0 0.01\n");
        input.extend_from_slice(b"SC_T 0.7\n");
        input.extend_from_slice(b"ABL_INLET 1 0.08 20.0 0.05 2\n");
        input.extend_from_slice(b"WALL_VEL z0 0.08 0 0\n");
        input.extend_from_slice(b"TWALL_FIELD 0 2 1 1 0 0 0 1.0\n");
        write_f32_le(&mut input, &[1.2, 1.5]).unwrap();
        input.extend_from_slice(b"TWALL_FIELD 0 2 1 1 0 0 0 1.0 1.2 1.5\n");
        input.extend_from_slice(b"TWALL_FIELD 0 off\n");
        input.extend_from_slice(b"BOGUS\nQUIT\n");

        let mut out = Vec::new();
        run_loop(Cursor::new(&input), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "@@OMP ERR SCALAR_SOURCE needs INIT first");
        assert_eq!(lines[1], "@@OMP ERR SC_T needs INIT first");
        assert_eq!(lines[2], "@@OMP ERR ABL_INLET needs INIT first");
        assert_eq!(lines[3], "@@OMP ERR WALL_VEL needs INIT first");
        assert_eq!(lines[4], "@@OMP ERR TWALL_FIELD needs INIT first");
        assert_eq!(lines[5], "@@OMP ERR TWALL_FIELD needs INIT first");
        assert_eq!(lines[6], "@@OMP ERR TWALL_FIELD needs INIT first");
        assert_eq!(lines[7], "@@OMP ERR unknown command BOGUS");
        assert_eq!(lines.len(), 8);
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
    fn protocol_mhd_and_dep_grid_consume_payload_before_state_error() {
        let mut input = Vec::new();
        input.extend_from_slice(b"MHD 0.0 1.0 0.0 0.5\n");
        input.extend_from_slice(b"DEP_FIELD 0 1e-24 uniform 1e15 0 0\n");
        input.extend_from_slice(b"DEP_FIELD 0 1e-24 grid 2 1 1\n");
        for v in [1.0_f32, 2.0, 0.5, -0.5, 0.0, 0.0] {
            input.extend_from_slice(&v.to_le_bytes());
        }
        input.extend_from_slice(b"BOGUS\nQUIT\n");

        let mut out = Vec::new();
        run_loop(Cursor::new(&input[..]), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "@@OMP ERR MHD needs INIT first");
        assert_eq!(lines[1], "@@OMP ERR DEP_FIELD needs INIT first");
        assert_eq!(lines[2], "@@OMP ERR DEP_FIELD needs INIT first");
        assert_eq!(lines[3], "@@OMP ERR unknown command BOGUS");
        assert_eq!(lines.len(), 4);
    }

    #[test]
    fn protocol_eof_exits_cleanly() {
        let mut out = Vec::new();
        run_loop(Cursor::new(&b""[..]), &mut out).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn protocol_f32_le_roundtrip_and_pipelined_batch_ordering() {
        let sample: Vec<f32> = vec![0.0, -0.0, 1.0, -42.5, 3.1415927, f32::MIN_POSITIVE, 1.0e20, -1.0e-20];
        let mut wire = Vec::new();
        write_f32_le(&mut wire, &sample).unwrap();
        assert_eq!(wire.len(), sample.len() * 4);
        let mut cur = Cursor::new(&wire);
        let decoded = read_f32_payload(&mut cur, sample.len()).unwrap();
        for (a, b) in sample.iter().zip(decoded.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Verify empty payload reads cleanly without consuming subsequent bytes
        let mut cur0 = Cursor::new(&b"HELLO\n"[..]);
        assert!(read_f32_payload(&mut cur0, 0).unwrap().is_empty());

        // Pipelined batch of multiple commands (including binary payload) emits strictly ordered
        // one-reply-per-command responses in a single stream pass.
        let mut batch = Vec::new();
        batch.extend_from_slice(b"HELLO\n");
        batch.extend_from_slice(b"PROBES 2\n");
        write_f32_le(&mut batch, &[1.0, 2.0, 0.5, 3.0, 4.0, 0.5]).unwrap();
        batch.extend_from_slice(b"FARFIELD 0.05 0 0\n");
        batch.extend_from_slice(b"GFORCE 0 -1e-4 0\n");
        batch.extend_from_slice(b"HELLO\nQUIT\n");

        let mut out = Vec::new();
        run_loop(Cursor::new(&batch), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("@@OMP HELLO "));
        assert_eq!(lines[1], "@@OMP END");
        assert_eq!(lines[2], "@@OMP ERR PROBES needs INIT first");
        assert_eq!(lines[3], "@@OMP ERR FARFIELD needs INIT first");
        assert_eq!(lines[4], "@@OMP ERR GFORCE needs INIT first");
        assert!(lines[5].starts_with("@@OMP HELLO "));
        assert_eq!(lines[6], "@@OMP END");
        assert_eq!(lines.len(), 7);
    }

    #[test]
    fn protocol_shm_attach_bulk_input_and_step_output_roundtrip() {
        use crate::shm::{MIN_SHM_TOTAL_BYTES, ShmChannel};

        let (mut host_shm, path) = ShmChannel::create(MIN_SHM_TOTAL_BYTES).expect("create shm");
        let total = host_shm.total_bytes();
        let half = host_shm.half_bytes();

        // Populate Region A with 500 probe coordinates (1500 f32 = 6000 B >= 4 KB)
        // and 200 triangles (1800 f32 = 7200 B) after it.
        let probes: Vec<f32> = (0..1500).map(|i| i as f32 * 0.5).collect();
        let bytes_probes = host_shm.write_rx_f32_for_test(0, &probes);
        let mesh: Vec<f32> = (0..1800).map(|i| i as f32 * -0.25).collect();
        let mesh_off = 6016usize; // 16-byte aligned past 6000
        let bytes_mesh = host_shm.write_rx_f32_for_test(mesh_off, &mesh);

        let script = format!(
            "HELLO\n\
             SHM_ATTACH {total} {}\n\
             SHM 0 {bytes_probes}\n\
             PROBES 500\n\
             OBJECT 1 mesh 0\n\
             SHM {mesh_off} {bytes_mesh}\n\
             MESH 200\n\
             QUIT\n",
            path.display()
        );
        let mut out = Vec::new();
        run_loop(Cursor::new(script.as_bytes()), &mut out).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].contains("shm=1"));
        assert_eq!(lines[1], "@@OMP END");
        assert_eq!(lines[2], format!("@@OMP SHM OK {half}"));
        assert_eq!(lines[3], "@@OMP END");
        // Both PROBES and OBJECT consumed their SHM payloads cleanly before reporting needs INIT
        assert_eq!(lines[4], "@@OMP ERR PROBES needs INIT first");
        assert_eq!(lines[5], "@@OMP ERR OBJECT needs INIT first");
        assert_eq!(lines.len(), 6);

        // Verify Helper -> Host Region B emission via write_step_f32_payload:
        // small payload stays inline on pipe, large payload emits @@OMP SHM <off> <len> header.
        let mut helper_shm = ShmChannel::open(&path, total).expect("open shm");
        let small = vec![1.25_f32; 8];
        let mut wire_small = Vec::new();
        write_step_f32_payload(&mut wire_small, Some(&mut helper_shm), "@@OMP FIELD 2 2 32", &small).unwrap();
        assert!(wire_small.starts_with(b"@@OMP FIELD 2 2 32\n"));
        assert_eq!(wire_small.len(), "@@OMP FIELD 2 2 32\n".len() + 32);

        let big: Vec<f32> = (0..2048).map(|i| i as f32 * 0.125).collect();
        let mut wire_big = Vec::new();
        write_step_f32_payload(&mut wire_big, Some(&mut helper_shm), "@@OMP FIELD 32 16 8192", &big).unwrap();
        let big_text = String::from_utf8(wire_big).unwrap();
        let big_lines: Vec<&str> = big_text.lines().collect();
        assert_eq!(big_lines, vec!["@@OMP SHM 0 8192", "@@OMP FIELD 32 16 8192"]);
        assert_eq!(host_shm.read_tx_f32_for_test(0, 8192), big);
    }

    #[test]
    fn protocol_shm_without_attach_returns_framing_error() {
        let input = b"SHM 0 4096\nPROBES 341\n";
        let mut out = Vec::new();
        let err = run_loop(Cursor::new(&input[..]), &mut out).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("shared-memory channel is not attached"));
    }
}
