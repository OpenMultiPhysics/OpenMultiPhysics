//! Protocol v3 line parser and `@@OMP` reply emitter (`lbm/PROTOCOL.md`).

use std::io::{self, BufRead, Write};

use crate::gpu::devices::{DeviceInfo, enumerate_devices};
use crate::gpu::runtime::available_runtimes;

/// Known v2/v3 protocol commands implemented in Phase 2+.
const PHASE2_PLUS_COMMANDS: &[&str] = &[
    "INIT", "BOUNDARY", "INITFLOW", "FARFIELD", "GFORCE", "BUDGET", "OBJECT", "POSE", "TWALL",
    "SCALARS", "SPINIT", "SPFACE", "SOURCE", "QWALL", "REACT", "PROBES", "VFORCE", "IBM",
    "IBMCFG", "SLICE", "VOLUME", "START", "SAVE", "RESTORE", "STEP", "FILL", "SURFTENS", "PSEED",
    "PREMOVE",
];

/// Runs the blocking Protocol v3 stdin/stdout command loop until `QUIT`, EOF, or broken pipe.
///
/// Protocol and GPU errors emit `@@OMP ERR <message>` without exiting the process.
pub fn run_stdio_loop() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_loop(stdin.lock(), io::BufWriter::new(stdout.lock()))
}

/// Generic `BufRead` / `Write` command loop (testable without spawning a subprocess).
pub fn run_loop<R: BufRead, W: Write>(mut reader: R, mut writer: W) -> io::Result<()> {
    let mut raw = Vec::new();
    loop {
        raw.clear();
        let n = reader.read_until(b'\n', &mut raw)?;
        if n == 0 {
            // EOF on stdin exits cleanly without a reply.
            return Ok(());
        }

        let line = String::from_utf8_lossy(&raw);
        let trimmed = line.trim_end_matches(['\r', '\n']).trim();
        if trimmed.is_empty() {
            continue;
        }

        let cmd = trimmed.split_whitespace().next().unwrap_or("");
        match cmd {
            "QUIT" => return Ok(()),
            "HELLO" => {
                let runtimes = available_runtimes().join(",");
                write_hello(&mut writer, &runtimes)?;
            }
            "DEVICES" => match enumerate_devices() {
                Ok(devices) => write_devices(&mut writer, &devices)?,
                Err(err) => write_err(&mut writer, &format!("DEVICES: {err}"))?,
            },
            _ if PHASE2_PLUS_COMMANDS.contains(&cmd) => {
                write_err(&mut writer, &format!("{cmd}: not implemented yet (Phase 2+)"))?;
            }
            _ => {
                write_err(&mut writer, &format!("unknown command {cmd}"))?;
            }
        }
        writer.flush()?;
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
    fn protocol_hello_quit_and_errors() {
        let input = b"HELLO\nINIT 16 16 16 0.02 0 0 0 0 0 0\nBOGUS 1 2\nQUIT\n";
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
        assert_eq!(lines[2], "@@OMP ERR INIT: not implemented yet (Phase 2+)");
        assert_eq!(lines[3], "@@OMP ERR unknown command BOGUS");
        assert_eq!(lines.len(), 4);
    }

    #[test]
    fn protocol_eof_exits_cleanly() {
        let mut out = Vec::new();
        run_loop(Cursor::new(&b""[..]), &mut out).unwrap();
        assert!(out.is_empty());
    }
}
