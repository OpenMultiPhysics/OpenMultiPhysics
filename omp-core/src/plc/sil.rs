//! Software-in-the-Loop (SIL) PLC I/O bus abstraction ([`PlcIoBus`]), in-process execution bus,
//! and pure-Rust **loopback-only** Modbus-TCP (`127.0.0.1` / `::1` / `localhost`) client and server
//! for local virtual commissioning against OpenPLC or local SoftPLCs.
//!
//! # Open-Core Boundary
//! - Public OpenMultiPhysics provides [`PlcIoBus`], [`InProcessPlcBus`], and
//!   [`LoopbackModbusTcpBus`] restricted strictly to local loopback addresses (`127.0.0.1`, `::1`,
//!   `localhost`) for desktop SIL virtual commissioning.
//! - Plant-floor industrial fieldbus and enterprise SCADA/MES connectors (remote OPC-UA, PROFINET,
//!   EtherCAT, remote Modbus gateways) implement the public [`PlcIoBus`] trait outside the public
//!   repository.
//!
//! # Modbus-TCP Wire Protocol (Modbus Application Protocol V1.1b3)
//! Every frame carries a 7-byte MBAP header followed by the Protocol Data Unit (PDU):
//! - Bytes `0..2`: Transaction ID (`u16` big-endian)
//! - Bytes `2..4`: Protocol ID (`0x0000` = Modbus)
//! - Bytes `4..6`: Length (`u16` big-endian, byte count of Unit ID + PDU)
//! - Byte `6`: Unit Identifier (`u8`)
//! - Byte `7`: Function Code (`1, 2, 3, 4, 5, 6, 15, 16`)
//! - Bytes `8..`: Function-specific payload

use crate::plc::ir::{FaultMode, FaultSpec, IoBinding, IoDir, PlcRuntime, PlcValue, ScanTrace};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

/// Public I/O bus trait enabling both built-in local PLC / loopback SIL execution and external
/// fieldbus or enterprise SCADA/OPC-UA adapters without modifying the simulation core.
pub trait PlcIoBus: Send {
    /// Human-readable bus identifier for logs and diagnostics.
    fn name(&self) -> &str;

    /// Latch/write plant sensor inputs (`DI`/`AI`) into the PLC input image for scan time `t_s`.
    fn write_inputs(
        &mut self,
        t_s: f64,
        dt_s: f64,
        inputs: &BTreeMap<String, f64>,
    ) -> Result<(), String>;

    /// Read committed actuator outputs (`DO`/`AO`) from the PLC output image.
    fn read_outputs(&mut self, t_s: f64) -> Result<BTreeMap<String, f64>, String>;

    /// Execute one atomic PLC scan exchange (`inputs -> scan -> outputs`).
    fn step_scan(
        &mut self,
        t_s: f64,
        dt_s: f64,
        inputs: &BTreeMap<String, f64>,
    ) -> Result<BTreeMap<String, f64>, String> {
        self.write_inputs(t_s, dt_s, inputs)?;
        self.read_outputs(t_s)
    }

    /// Optional latest diagnostic scan trace (populated by in-process PLCs).
    fn last_trace(&self) -> Option<&ScanTrace> {
        None
    }

    /// Reset bus / PLC state back to `t = 0`.
    fn reset(&mut self) {}
}

/// Pure-Rust in-process [`PlcIoBus`] executing a compiled [`PlcRuntime`].
pub struct InProcessPlcBus {
    label: String,
    pub runtime: PlcRuntime,
}

impl InProcessPlcBus {
    pub fn new(label: impl Into<String>, runtime: PlcRuntime) -> Self {
        Self { label: label.into(), runtime }
    }
}

impl PlcIoBus for InProcessPlcBus {
    fn name(&self) -> &str {
        &self.label
    }

    fn write_inputs(
        &mut self,
        t_s: f64,
        dt_s: f64,
        inputs: &BTreeMap<String, f64>,
    ) -> Result<(), String> {
        let _ = self.runtime.scan(t_s, dt_s, inputs);
        Ok(())
    }

    fn read_outputs(&mut self, _t_s: f64) -> Result<BTreeMap<String, f64>, String> {
        Ok(self.runtime.committed_outputs_f64())
    }

    fn step_scan(
        &mut self,
        t_s: f64,
        dt_s: f64,
        inputs: &BTreeMap<String, f64>,
    ) -> Result<BTreeMap<String, f64>, String> {
        let _ = self.runtime.scan(t_s, dt_s, inputs);
        Ok(self.runtime.committed_outputs_f64())
    }

    fn last_trace(&self) -> Option<&ScanTrace> {
        Some(&self.runtime.last_trace)
    }

    fn reset(&mut self) {
        self.runtime.reset();
    }
}

/// Validates that a host string resolves strictly to local loopback (`127.0.0.1`, `::1`, or `localhost`).
///
/// Rejects all remote IPs and hostnames to uphold the local-SIL open-core boundary.
pub fn validate_loopback_host(host: &str) -> Result<IpAddr, String> {
    let trimmed = host.trim();
    if trimmed.eq_ignore_ascii_case("localhost") || trimmed == "127.0.0.1" {
        return Ok(IpAddr::V4(Ipv4Addr::LOCALHOST));
    }
    if trimmed == "::1" || trimmed == "[::1]" {
        return Ok(IpAddr::V6(Ipv6Addr::LOCALHOST));
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        if ip.is_loopback() {
            return Ok(ip);
        }
    }
    Err(format!(
        "Modbus-TCP SIL host '{host}' rejected: public OMP restricts Modbus-TCP SIL strictly to loopback (127.0.0.1 / ::1 / localhost); implement the PlcIoBus trait externally for plant-network connectors"
    ))
}

/// Supported Modbus-TCP function codes (FC 1, 2, 3, 4, 5, 6, 15, 16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ModbusFunction {
    ReadCoils = 1,
    ReadDiscreteInputs = 2,
    ReadHoldingRegisters = 3,
    ReadInputRegisters = 4,
    WriteSingleCoil = 5,
    WriteSingleRegister = 6,
    WriteMultipleCoils = 15,
    WriteMultipleRegisters = 16,
}

impl ModbusFunction {
    pub fn from_u8(code: u8) -> Result<Self, String> {
        match code {
            1 => Ok(Self::ReadCoils),
            2 => Ok(Self::ReadDiscreteInputs),
            3 => Ok(Self::ReadHoldingRegisters),
            4 => Ok(Self::ReadInputRegisters),
            5 => Ok(Self::WriteSingleCoil),
            6 => Ok(Self::WriteSingleRegister),
            15 => Ok(Self::WriteMultipleCoils),
            16 => Ok(Self::WriteMultipleRegisters),
            other => Err(format!("unsupported Modbus function code {other}")),
        }
    }
}

/// Decoded Modbus-TCP MBAP frame (header + PDU).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModbusFrame {
    pub transaction_id: u16,
    pub unit_id: u8,
    pub function_code: u8,
    pub payload: Vec<u8>,
}

impl ModbusFrame {
    /// Encode this frame into big-endian Modbus-TCP wire bytes (7-byte MBAP + function code + payload).
    pub fn encode(&self) -> Vec<u8> {
        let len = (2 + self.payload.len()) as u16; // unit_id (1) + fc (1) + payload
        let mut buf = Vec::with_capacity(8 + self.payload.len());
        buf.extend_from_slice(&self.transaction_id.to_be_bytes());
        buf.extend_from_slice(&0u16.to_be_bytes()); // Protocol ID = 0
        buf.extend_from_slice(&len.to_be_bytes());
        buf.push(self.unit_id);
        buf.push(self.function_code);
        buf.extend_from_slice(&self.payload);
        buf
    }

    /// Decode a complete Modbus-TCP wire frame from a byte slice.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err(format!("Modbus-TCP frame too short ({} bytes < 8)", bytes.len()));
        }
        let transaction_id = u16::from_be_bytes([bytes[0], bytes[1]]);
        let proto = u16::from_be_bytes([bytes[2], bytes[3]]);
        if proto != 0 {
            return Err(format!("invalid Modbus-TCP protocol id 0x{proto:04X} (expected 0)"));
        }
        let len = u16::from_be_bytes([bytes[4], bytes[5]]) as usize;
        if len < 2 || bytes.len() < 6 + len {
            return Err(format!(
                "truncated Modbus-TCP frame: header declares {len} bytes, buffer has {}",
                bytes.len().saturating_sub(6)
            ));
        }
        let unit_id = bytes[6];
        let function_code = bytes[7];
        let payload = bytes[8..6 + len].to_vec();
        Ok(Self { transaction_id, unit_id, function_code, payload })
    }

    /// Read one complete Modbus-TCP frame from a blocking stream.
    pub fn read_from(stream: &mut impl Read) -> Result<Self, String> {
        let mut hdr = [0u8; 6];
        stream.read_exact(&mut hdr).map_err(|e| format!("Modbus-TCP read header failed: {e}"))?;
        let proto = u16::from_be_bytes([hdr[2], hdr[3]]);
        if proto != 0 {
            return Err(format!("invalid Modbus-TCP protocol id 0x{proto:04X}"));
        }
        let len = u16::from_be_bytes([hdr[4], hdr[5]]) as usize;
        if !(2..=260).contains(&len) {
            return Err(format!("invalid Modbus-TCP PDU length {len}"));
        }
        let mut body = vec![0u8; len];
        stream.read_exact(&mut body).map_err(|e| format!("Modbus-TCP read body failed: {e}"))?;
        Ok(Self {
            transaction_id: u16::from_be_bytes([hdr[0], hdr[1]]),
            unit_id: body[0],
            function_code: body[1],
            payload: body[2..].to_vec(),
        })
    }

    /// Build a FC 1/2/3/4 read request payload (`start_addr: u16`, `quantity: u16`).
    pub fn read_req(tx_id: u16, unit_id: u8, fc: ModbusFunction, start: u16, qty: u16) -> Self {
        let mut payload = Vec::with_capacity(4);
        payload.extend_from_slice(&start.to_be_bytes());
        payload.extend_from_slice(&qty.to_be_bytes());
        Self { transaction_id: tx_id, unit_id, function_code: fc as u8, payload }
    }

    /// Build a FC 5 Write Single Coil request.
    pub fn write_single_coil(tx_id: u16, unit_id: u8, addr: u16, on: bool) -> Self {
        let mut payload = Vec::with_capacity(4);
        payload.extend_from_slice(&addr.to_be_bytes());
        payload.extend_from_slice(&(if on { 0xFF00u16 } else { 0x0000u16 }).to_be_bytes());
        Self {
            transaction_id: tx_id,
            unit_id,
            function_code: ModbusFunction::WriteSingleCoil as u8,
            payload,
        }
    }

    /// Build a FC 6 Write Single Register request.
    pub fn write_single_register(tx_id: u16, unit_id: u8, addr: u16, value: u16) -> Self {
        let mut payload = Vec::with_capacity(4);
        payload.extend_from_slice(&addr.to_be_bytes());
        payload.extend_from_slice(&value.to_be_bytes());
        Self {
            transaction_id: tx_id,
            unit_id,
            function_code: ModbusFunction::WriteSingleRegister as u8,
            payload,
        }
    }

    /// Build a FC 15 Write Multiple Coils request.
    pub fn write_multiple_coils(tx_id: u16, unit_id: u8, start: u16, coils: &[bool]) -> Self {
        let byte_count = coils.len().div_ceil(8);
        let mut packed = vec![0u8; byte_count];
        for (i, &bit) in coils.iter().enumerate() {
            if bit {
                packed[i / 8] |= 1u8 << (i % 8);
            }
        }
        let mut payload = Vec::with_capacity(5 + byte_count);
        payload.extend_from_slice(&start.to_be_bytes());
        payload.extend_from_slice(&(coils.len() as u16).to_be_bytes());
        payload.push(byte_count as u8);
        payload.extend_from_slice(&packed);
        Self {
            transaction_id: tx_id,
            unit_id,
            function_code: ModbusFunction::WriteMultipleCoils as u8,
            payload,
        }
    }

    /// Build a FC 16 Write Multiple Registers request.
    pub fn write_multiple_registers(tx_id: u16, unit_id: u8, start: u16, regs: &[u16]) -> Self {
        let byte_count = (regs.len() * 2) as u8;
        let mut payload = Vec::with_capacity(5 + regs.len() * 2);
        payload.extend_from_slice(&start.to_be_bytes());
        payload.extend_from_slice(&(regs.len() as u16).to_be_bytes());
        payload.push(byte_count);
        for &r in regs {
            payload.extend_from_slice(&r.to_be_bytes());
        }
        Self {
            transaction_id: tx_id,
            unit_id,
            function_code: ModbusFunction::WriteMultipleRegisters as u8,
            payload,
        }
    }

    /// Parse coil/discrete-input bits from a FC 1 / FC 2 response payload.
    pub fn parse_bit_response(&self, qty: usize) -> Result<Vec<bool>, String> {
        if self.function_code & 0x80 != 0 {
            let code = self.payload.first().copied().unwrap_or(0);
            return Err(format!("Modbus exception 0x{code:02X} on FC {}", self.function_code & 0x7F));
        }
        let byte_count = *self.payload.first().ok_or("empty Modbus bit response")? as usize;
        if self.payload.len() < 1 + byte_count {
            return Err("truncated Modbus bit response".into());
        }
        let data = &self.payload[1..1 + byte_count];
        let mut out = Vec::with_capacity(qty);
        for i in 0..qty {
            let b = data.get(i / 8).copied().unwrap_or(0);
            out.push((b & (1u8 << (i % 8))) != 0);
        }
        Ok(out)
    }

    /// Parse `u16` registers from a FC 3 / FC 4 response payload.
    pub fn parse_register_response(&self) -> Result<Vec<u16>, String> {
        if self.function_code & 0x80 != 0 {
            let code = self.payload.first().copied().unwrap_or(0);
            return Err(format!("Modbus exception 0x{code:02X} on FC {}", self.function_code & 0x7F));
        }
        let byte_count = *self.payload.first().ok_or("empty Modbus register response")? as usize;
        if byte_count % 2 != 0 || self.payload.len() < 1 + byte_count {
            return Err("truncated or odd-length Modbus register response".into());
        }
        let mut regs = Vec::with_capacity(byte_count / 2);
        for chunk in self.payload[1..1 + byte_count].chunks_exact(2) {
            regs.push(u16::from_be_bytes([chunk[0], chunk[1]]));
        }
        Ok(regs)
    }
}

/// Tag-to-Modbus address table built deterministically from [`IoBinding`]s (OpenPLC-compatible layout).
///
/// Default addressing convention:
/// - `DO` tags -> Coils `0..` (read via FC 1)
/// - `DI` tags -> Coils `1000..` (written by simulator via FC 5/15; OpenPLC `%IX` / coil mirror)
/// - `AO` tags -> Holding Registers `0..` (IEEE-754 `f32` big-endian pair = 2 regs per tag, read via FC 3)
/// - `AI` tags -> Holding Registers `1000..` (`f32` pair = 2 regs per tag, written via FC 16)
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModbusRegisterMap {
    pub di_coils: BTreeMap<String, u16>,
    pub do_coils: BTreeMap<String, u16>,
    pub ai_regs: BTreeMap<String, u16>,
    pub ao_regs: BTreeMap<String, u16>,
}

impl ModbusRegisterMap {
    pub fn from_bindings(bindings: &[IoBinding]) -> Self {
        let mut map = Self::default();
        let mut next_do = 0u16;
        let mut next_di = 1000u16;
        let mut next_ao = 0u16;
        let mut next_ai = 1000u16;
        for b in bindings {
            match b.dir {
                IoDir::Do => {
                    map.do_coils.insert(b.tag.clone(), next_do);
                    next_do = next_do.saturating_add(1);
                }
                IoDir::Di => {
                    map.di_coils.insert(b.tag.clone(), next_di);
                    next_di = next_di.saturating_add(1);
                }
                IoDir::Ao => {
                    map.ao_regs.insert(b.tag.clone(), next_ao);
                    next_ao = next_ao.saturating_add(2);
                }
                IoDir::Ai => {
                    map.ai_regs.insert(b.tag.clone(), next_ai);
                    next_ai = next_ai.saturating_add(2);
                }
            }
        }
        map
    }
}

fn f64_to_f32_regs(v: f64) -> [u16; 2] {
    let bits = (v as f32).to_bits();
    [(bits >> 16) as u16, (bits & 0xFFFF) as u16]
}

fn f32_regs_to_f64(hi: u16, lo: u16) -> f64 {
    let bits = ((hi as u32) << 16) | (lo as u32);
    f32::from_bits(bits) as f64
}

/// Local loopback Modbus-TCP SIL client implementing [`PlcIoBus`] for OpenPLC / SoftPLC co-simulation.
///
/// Strictly enforces loopback addresses (`127.0.0.1` / `::1` / `localhost`).
pub struct LoopbackModbusTcpBus {
    label: String,
    addr: SocketAddr,
    unit_id: u8,
    timeout: Duration,
    stream: Option<TcpStream>,
    tx_id: u16,
    bindings: Vec<IoBinding>,
    reg_map: ModbusRegisterMap,
    faults: Vec<FaultSpec>,
    delay_queues: BTreeMap<String, VecDeque<f64>>,
    last_outputs: BTreeMap<String, f64>,
}

impl LoopbackModbusTcpBus {
    /// Construct a loopback Modbus-TCP SIL bus client (connects lazily or immediately via [`Self::connect`]).
    pub fn new(
        label: impl Into<String>,
        host: &str,
        port: u16,
        unit_id: u8,
        bindings: Vec<IoBinding>,
        faults: Vec<FaultSpec>,
        timeout: Duration,
    ) -> Result<Self, String> {
        let ip = validate_loopback_host(host)?;
        let reg_map = ModbusRegisterMap::from_bindings(&bindings);
        Ok(Self {
            label: label.into(),
            addr: SocketAddr::new(ip, port),
            unit_id,
            timeout,
            stream: None,
            tx_id: 1,
            bindings,
            reg_map,
            faults,
            delay_queues: BTreeMap::new(),
            last_outputs: BTreeMap::new(),
        })
    }

    /// Open the loopback TCP connection.
    pub fn connect(&mut self) -> Result<(), String> {
        let stream = TcpStream::connect_timeout(&self.addr, self.timeout)
            .map_err(|e| format!("Modbus-TCP SIL connect to {} failed: {e}", self.addr))?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));
        let _ = stream.set_nodelay(true);
        self.stream = Some(stream);
        Ok(())
    }

    fn exchange(&mut self, req: &ModbusFrame) -> Result<ModbusFrame, String> {
        if self.stream.is_none() {
            self.connect()?;
        }
        let stream = self.stream.as_mut().ok_or("Modbus-TCP stream unavailable")?;
        let wire = req.encode();
        stream.write_all(&wire).map_err(|e| format!("Modbus-TCP write failed: {e}"))?;
        let resp = ModbusFrame::read_from(stream)?;
        if resp.transaction_id != req.transaction_id {
            return Err(format!(
                "Modbus-TCP transaction mismatch: expected {}, got {}",
                req.transaction_id, resp.transaction_id
            ));
        }
        Ok(resp)
    }

    fn next_tx(&mut self) -> u16 {
        let id = self.tx_id;
        self.tx_id = self.tx_id.wrapping_add(1).max(1);
        id
    }

    fn apply_fault_f64(&mut self, tag: &str, mut val: f64, t_s: f64) -> f64 {
        for fault in &self.faults {
            if fault.tag != tag || !fault.is_active(t_s) {
                continue;
            }
            val = match fault.mode {
                FaultMode::StuckHigh => fault.value.unwrap_or(1.0),
                FaultMode::StuckLow | FaultMode::OpenCircuit => 0.0,
                FaultMode::ForceValue => fault.value.unwrap_or(0.0),
                FaultMode::Invert => if (val - 0.0).abs() <= 1e-12 { 1.0 } else { 0.0 },
                FaultMode::DelayScans => {
                    let n = fault.delay_scans;
                    if n == 0 {
                        val
                    } else {
                        let q = self.delay_queues.entry(tag.to_string()).or_default();
                        q.push_back(val);
                        if q.len() > n { q.pop_front().unwrap_or(val) } else { 0.0 }
                    }
                }
            };
        }
        val
    }
}

impl PlcIoBus for LoopbackModbusTcpBus {
    fn name(&self) -> &str {
        &self.label
    }

    fn write_inputs(
        &mut self,
        t_s: f64,
        _dt_s: f64,
        inputs: &BTreeMap<String, f64>,
    ) -> Result<(), String> {
        let di_list: Vec<(String, u16, f64, f64, f64, f64)> = self
            .bindings
            .iter()
            .filter(|b| b.dir == IoDir::Di)
            .filter_map(|b| {
                self.reg_map
                    .di_coils
                    .get(&b.tag)
                    .map(|&addr| (b.tag.clone(), addr, b.scale, b.offset, b.threshold, b.default_val))
            })
            .collect();

        for (tag, addr, scale, offset, threshold, default_val) in di_list {
            let raw = inputs.get(&tag).copied().unwrap_or(default_val);
            let eng = self.apply_fault_f64(&tag, scale * raw + offset, t_s);
            let tx = self.next_tx();
            let req = ModbusFrame::write_single_coil(tx, self.unit_id, addr, eng >= threshold);
            let _ = self.exchange(&req)?;
        }

        let ai_list: Vec<(String, u16, f64, f64, f64)> = self
            .bindings
            .iter()
            .filter(|b| b.dir == IoDir::Ai)
            .filter_map(|b| {
                self.reg_map
                    .ai_regs
                    .get(&b.tag)
                    .map(|&addr| (b.tag.clone(), addr, b.scale, b.offset, b.default_val))
            })
            .collect();

        for (tag, addr, scale, offset, default_val) in ai_list {
            let raw = inputs.get(&tag).copied().unwrap_or(default_val);
            let eng = self.apply_fault_f64(&tag, scale * raw + offset, t_s);
            let regs = f64_to_f32_regs(eng);
            let tx = self.next_tx();
            let req = ModbusFrame::write_multiple_registers(tx, self.unit_id, addr, &regs);
            let _ = self.exchange(&req)?;
        }
        Ok(())
    }

    fn read_outputs(&mut self, t_s: f64) -> Result<BTreeMap<String, f64>, String> {
        let mut out = BTreeMap::new();

        let do_list: Vec<(String, u16, f64, f64)> = self
            .bindings
            .iter()
            .filter(|b| b.dir == IoDir::Do)
            .filter_map(|b| {
                self.reg_map
                    .do_coils
                    .get(&b.tag)
                    .map(|&addr| (b.tag.clone(), addr, b.scale, b.offset))
            })
            .collect();
        for (tag, addr, scale, offset) in do_list {
            let tx = self.next_tx();
            let req = ModbusFrame::read_req(tx, self.unit_id, ModbusFunction::ReadCoils, addr, 1);
            let resp = self.exchange(&req)?;
            let bits = resp.parse_bit_response(1)?;
            let bit_f = if bits.first().copied().unwrap_or(false) { 1.0 } else { 0.0 };
            let v = self.apply_fault_f64(&tag, bit_f, t_s);
            out.insert(tag, scale * v + offset);
        }

        let ao_list: Vec<(String, u16, f64, f64)> = self
            .bindings
            .iter()
            .filter(|b| b.dir == IoDir::Ao)
            .filter_map(|b| {
                self.reg_map
                    .ao_regs
                    .get(&b.tag)
                    .map(|&addr| (b.tag.clone(), addr, b.scale, b.offset))
            })
            .collect();
        for (tag, addr, scale, offset) in ao_list {
            let tx = self.next_tx();
            let req = ModbusFrame::read_req(
                tx,
                self.unit_id,
                ModbusFunction::ReadHoldingRegisters,
                addr,
                2,
            );
            let resp = self.exchange(&req)?;
            let regs = resp.parse_register_response()?;
            if regs.len() < 2 {
                return Err(format!("Modbus-TCP AO '{tag}' returned {} regs (< 2)", regs.len()));
            }
            let plc_v = f32_regs_to_f64(regs[0], regs[1]);
            let v = self.apply_fault_f64(&tag, plc_v, t_s);
            out.insert(tag, scale * v + offset);
        }

        self.last_outputs = out.clone();
        Ok(out)
    }

    fn reset(&mut self) {
        self.delay_queues.clear();
        self.last_outputs.clear();
    }
}

/// Backing Modbus memory bank (coils, discrete inputs, holding registers, input registers)
/// used by [`LoopbackModbusTcpServer`].
#[derive(Clone, Debug, Default)]
pub struct ModbusMemoryBank {
    pub coils: BTreeMap<u16, bool>,
    pub discrete_inputs: BTreeMap<u16, bool>,
    pub holding_regs: BTreeMap<u16, u16>,
    pub input_regs: BTreeMap<u16, u16>,
}

impl ModbusMemoryBank {
    /// Process a single Modbus-TCP request frame (FC 1, 2, 3, 4, 5, 6, 15, 16) and produce the reply.
    pub fn handle_frame(&mut self, req: &ModbusFrame) -> ModbusFrame {
        let mk_err = |exc: u8| ModbusFrame {
            transaction_id: req.transaction_id,
            unit_id: req.unit_id,
            function_code: req.function_code | 0x80,
            payload: vec![exc],
        };
        let Ok(fc) = ModbusFunction::from_u8(req.function_code) else {
            return mk_err(0x01); // Illegal function
        };
        match fc {
            ModbusFunction::ReadCoils | ModbusFunction::ReadDiscreteInputs => {
                if req.payload.len() < 4 {
                    return mk_err(0x03);
                }
                let start = u16::from_be_bytes([req.payload[0], req.payload[1]]);
                let qty = u16::from_be_bytes([req.payload[2], req.payload[3]]) as usize;
                let bank = if fc == ModbusFunction::ReadCoils {
                    &self.coils
                } else {
                    &self.discrete_inputs
                };
                let nbytes = qty.div_ceil(8);
                let mut payload = vec![0u8; 1 + nbytes];
                payload[0] = nbytes as u8;
                for i in 0..qty {
                    if bank.get(&start.wrapping_add(i as u16)).copied().unwrap_or(false) {
                        payload[1 + i / 8] |= 1u8 << (i % 8);
                    }
                }
                ModbusFrame {
                    transaction_id: req.transaction_id,
                    unit_id: req.unit_id,
                    function_code: req.function_code,
                    payload,
                }
            }
            ModbusFunction::ReadHoldingRegisters | ModbusFunction::ReadInputRegisters => {
                if req.payload.len() < 4 {
                    return mk_err(0x03);
                }
                let start = u16::from_be_bytes([req.payload[0], req.payload[1]]);
                let qty = u16::from_be_bytes([req.payload[2], req.payload[3]]) as usize;
                let bank = if fc == ModbusFunction::ReadHoldingRegisters {
                    &self.holding_regs
                } else {
                    &self.input_regs
                };
                let mut payload = Vec::with_capacity(1 + qty * 2);
                payload.push((qty * 2) as u8);
                for i in 0..qty {
                    let v = bank.get(&start.wrapping_add(i as u16)).copied().unwrap_or(0);
                    payload.extend_from_slice(&v.to_be_bytes());
                }
                ModbusFrame {
                    transaction_id: req.transaction_id,
                    unit_id: req.unit_id,
                    function_code: req.function_code,
                    payload,
                }
            }
            ModbusFunction::WriteSingleCoil => {
                if req.payload.len() < 4 {
                    return mk_err(0x03);
                }
                let addr = u16::from_be_bytes([req.payload[0], req.payload[1]]);
                let raw = u16::from_be_bytes([req.payload[2], req.payload[3]]);
                let val = match raw {
                    0xFF00 => true,
                    0x0000 => false,
                    _ => return mk_err(0x03),
                };
                self.coils.insert(addr, val);
                ModbusFrame {
                    transaction_id: req.transaction_id,
                    unit_id: req.unit_id,
                    function_code: req.function_code,
                    payload: req.payload[..4].to_vec(),
                }
            }
            ModbusFunction::WriteSingleRegister => {
                if req.payload.len() < 4 {
                    return mk_err(0x03);
                }
                let addr = u16::from_be_bytes([req.payload[0], req.payload[1]]);
                let val = u16::from_be_bytes([req.payload[2], req.payload[3]]);
                self.holding_regs.insert(addr, val);
                ModbusFrame {
                    transaction_id: req.transaction_id,
                    unit_id: req.unit_id,
                    function_code: req.function_code,
                    payload: req.payload[..4].to_vec(),
                }
            }
            ModbusFunction::WriteMultipleCoils => {
                if req.payload.len() < 5 {
                    return mk_err(0x03);
                }
                let start = u16::from_be_bytes([req.payload[0], req.payload[1]]);
                let qty = u16::from_be_bytes([req.payload[2], req.payload[3]]) as usize;
                let nbytes = req.payload[4] as usize;
                if req.payload.len() < 5 + nbytes {
                    return mk_err(0x03);
                }
                let data = &req.payload[5..5 + nbytes];
                for i in 0..qty {
                    let bit = (data.get(i / 8).copied().unwrap_or(0) & (1u8 << (i % 8))) != 0;
                    self.coils.insert(start.wrapping_add(i as u16), bit);
                }
                ModbusFrame {
                    transaction_id: req.transaction_id,
                    unit_id: req.unit_id,
                    function_code: req.function_code,
                    payload: req.payload[..4].to_vec(),
                }
            }
            ModbusFunction::WriteMultipleRegisters => {
                if req.payload.len() < 5 {
                    return mk_err(0x03);
                }
                let start = u16::from_be_bytes([req.payload[0], req.payload[1]]);
                let qty = u16::from_be_bytes([req.payload[2], req.payload[3]]) as usize;
                let nbytes = req.payload[4] as usize;
                if nbytes != qty * 2 || req.payload.len() < 5 + nbytes {
                    return mk_err(0x03);
                }
                for (i, chunk) in req.payload[5..5 + nbytes].chunks_exact(2).enumerate() {
                    let v = u16::from_be_bytes([chunk[0], chunk[1]]);
                    self.holding_regs.insert(start.wrapping_add(i as u16), v);
                }
                ModbusFrame {
                    transaction_id: req.transaction_id,
                    unit_id: req.unit_id,
                    function_code: req.function_code,
                    payload: req.payload[..4].to_vec(),
                }
            }
        }
    }
}

/// Loopback-only (`127.0.0.1`) Modbus-TCP server exposing a [`PlcRuntime`] (or memory bank)
/// for local SoftPLC virtual commissioning and automated SIL verification.
pub struct LoopbackModbusTcpServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    pub memory: Arc<Mutex<ModbusMemoryBank>>,
}

impl LoopbackModbusTcpServer {
    /// Bind strictly to `127.0.0.1:<port>` (pass `port = 0` for an ephemeral OS port) and serve
    /// an optional [`PlcRuntime`] that executes a scan whenever inputs are written.
    pub fn start_loopback(
        port: u16,
        runtime: Option<PlcRuntime>,
        reg_map: ModbusRegisterMap,
    ) -> Result<Self, String> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
            .map_err(|e| format!("failed to bind loopback Modbus-TCP server on 127.0.0.1:{port}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query loopback server address: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to set nonblocking listener: {e}"))?;

        let memory = Arc::new(Mutex::new(ModbusMemoryBank::default()));
        let mem_bg = Arc::clone(&memory);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let handle = std::thread::spawn(move || {
            let mut rt = runtime;
            let mut sim_t = 0.0f64;
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _peer)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                        while !stop_bg.load(Ordering::Relaxed) {
                            let req = match ModbusFrame::read_from(&mut stream) {
                                Ok(f) => f,
                                Err(_) => break,
                            };
                            let is_write = matches!(req.function_code, 5 | 6 | 15 | 16);
                            let resp = {
                                let mut bank = mem_bg.lock().unwrap_or_else(|e| e.into_inner());
                                let r = bank.handle_frame(&req);
                                if is_write {
                                    if let Some(plc) = rt.as_mut() {
                                        let mut ext = BTreeMap::new();
                                        for (tag, &a) in &reg_map.di_coils {
                                            let bit = bank.coils.get(&a).copied().unwrap_or(false);
                                            ext.insert(tag.clone(), if bit { 1.0 } else { 0.0 });
                                        }
                                        for (tag, &a) in &reg_map.ai_regs {
                                            let hi = bank.holding_regs.get(&a).copied().unwrap_or(0);
                                            let lo = bank.holding_regs.get(&(a + 1)).copied().unwrap_or(0);
                                            ext.insert(tag.clone(), f32_regs_to_f64(hi, lo));
                                        }
                                        let dt = plc.scan_period_s;
                                        sim_t += dt;
                                        let tr = plc.scan(sim_t, dt, &ext);
                                        for (tag, &a) in &reg_map.do_coils {
                                            let b = tr
                                                .io_snapshot
                                                .get(tag)
                                                .copied()
                                                .is_some_and(PlcValue::as_bool);
                                            bank.coils.insert(a, b);
                                        }
                                        for (tag, &a) in &reg_map.ao_regs {
                                            let v = tr
                                                .io_snapshot
                                                .get(tag)
                                                .copied()
                                                .map_or(0.0, PlcValue::as_real);
                                            let [hi, lo] = f64_to_f32_regs(v);
                                            bank.holding_regs.insert(a, hi);
                                            bank.holding_regs.insert(a + 1, lo);
                                        }
                                    }
                                }
                                r
                            };
                            if stream.write_all(&resp.encode()).is_err() {
                                break;
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self { addr, stop, handle: Some(handle), memory })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LoopbackModbusTcpServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plc::ir::PlcType;
    use crate::plc::st::compile_st;

    #[test]
    fn rejects_non_loopback_hosts() {
        assert!(validate_loopback_host("127.0.0.1").is_ok());
        assert!(validate_loopback_host("localhost").is_ok());
        assert!(validate_loopback_host("::1").is_ok());
        assert!(validate_loopback_host("192.168.1.50").is_err());
        assert!(validate_loopback_host("10.0.0.5").is_err());
        assert!(validate_loopback_host("plc.factory.local").is_err());
    }

    #[test]
    fn modbus_frame_roundtrip_all_fc_1_2_3_4_5_6_15_16() {
        let mut bank = ModbusMemoryBank::default();
        bank.discrete_inputs.insert(5, true);
        bank.input_regs.insert(10, 0x1234);

        // FC 5 Write Single Coil + FC 1 Read Coils
        let f5 = ModbusFrame::write_single_coil(1, 1, 3, true);
        let f5_dec = ModbusFrame::decode(&f5.encode()).unwrap();
        assert_eq!(f5, f5_dec);
        let r5 = bank.handle_frame(&f5_dec);
        assert_eq!(r5.function_code, 5);
        let f1 = ModbusFrame::read_req(2, 1, ModbusFunction::ReadCoils, 0, 8);
        let r1 = bank.handle_frame(&ModbusFrame::decode(&f1.encode()).unwrap());
        let bits = r1.parse_bit_response(8).unwrap();
        assert!(bits[3] && !bits[0]);

        // FC 2 Read Discrete Inputs
        let f2 = ModbusFrame::read_req(3, 1, ModbusFunction::ReadDiscreteInputs, 5, 1);
        let r2 = bank.handle_frame(&f2);
        assert_eq!(r2.parse_bit_response(1).unwrap(), vec![true]);

        // FC 6 Write Single Register + FC 3 Read Holding Registers
        let f6 = ModbusFrame::write_single_register(4, 1, 20, 4242);
        let _ = bank.handle_frame(&ModbusFrame::decode(&f6.encode()).unwrap());
        let f3 = ModbusFrame::read_req(5, 1, ModbusFunction::ReadHoldingRegisters, 20, 1);
        assert_eq!(bank.handle_frame(&f3).parse_register_response().unwrap(), vec![4242]);

        // FC 4 Read Input Registers
        let f4 = ModbusFrame::read_req(6, 1, ModbusFunction::ReadInputRegisters, 10, 1);
        assert_eq!(bank.handle_frame(&f4).parse_register_response().unwrap(), vec![0x1234]);

        // FC 15 Write Multiple Coils
        let f15 = ModbusFrame::write_multiple_coils(7, 1, 10, &[true, false, true, true]);
        let _ = bank.handle_frame(&ModbusFrame::decode(&f15.encode()).unwrap());
        let f1b = ModbusFrame::read_req(8, 1, ModbusFunction::ReadCoils, 10, 4);
        assert_eq!(
            bank.handle_frame(&f1b).parse_bit_response(4).unwrap(),
            vec![true, false, true, true]
        );

        // FC 16 Write Multiple Registers
        let f16 = ModbusFrame::write_multiple_registers(9, 1, 30, &[0xABCD, 0x0102]);
        let _ = bank.handle_frame(&ModbusFrame::decode(&f16.encode()).unwrap());
        let f3b = ModbusFrame::read_req(10, 1, ModbusFunction::ReadHoldingRegisters, 30, 2);
        assert_eq!(
            bank.handle_frame(&f3b).parse_register_response().unwrap(),
            vec![0xABCD, 0x0102]
        );
    }

    #[test]
    fn loopback_modbus_tcp_sil_roundtrip_with_plc_runtime() {
        let ir = compile_st(
            "motor_on := start_btn AND NOT estop; speed_out := SEL(motor_on, 0.0, sp_in * 2.0);",
        )
        .unwrap();
        let bindings = vec![
            IoBinding {
                tag: "start_btn".into(),
                dir: IoDir::Di,
                data_type: PlcType::Bool,
                unit: "-".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
            IoBinding {
                tag: "estop".into(),
                dir: IoDir::Di,
                data_type: PlcType::Bool,
                unit: "-".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
            IoBinding {
                tag: "sp_in".into(),
                dir: IoDir::Ai,
                data_type: PlcType::Real,
                unit: "m/s".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
            IoBinding {
                tag: "motor_on".into(),
                dir: IoDir::Do,
                data_type: PlcType::Bool,
                unit: "-".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
            IoBinding {
                tag: "speed_out".into(),
                dir: IoDir::Ao,
                data_type: PlcType::Real,
                unit: "m/s".into(),
                default_val: 0.0,
                description: String::new(),
                target_component: String::new(),
                target_channel: String::new(),
                scale: 1.0,
                offset: 0.0,
                threshold: 0.5,
            },
        ];
        let reg_map = ModbusRegisterMap::from_bindings(&bindings);
        let rt = PlcRuntime::new(ir, bindings.clone(), vec![], 0.01, 0.05, false).unwrap();
        let mut srv = LoopbackModbusTcpServer::start_loopback(0, Some(rt), reg_map).unwrap();
        let port = srv.local_addr().port();

        let mut client = LoopbackModbusTcpBus::new(
            "test_sil",
            "127.0.0.1",
            port,
            1,
            bindings,
            vec![],
            Duration::from_secs(2),
        )
        .unwrap();

        let mut inputs = BTreeMap::new();
        inputs.insert("start_btn".into(), 1.0);
        inputs.insert("estop".into(), 0.0);
        inputs.insert("sp_in".into(), 1.25);

        let out = client.step_scan(0.01, 0.01, &inputs).unwrap();
        assert_eq!(out["motor_on"], 1.0);
        assert!((out["speed_out"] - 2.5).abs() < 1e-4);

        srv.stop();
    }
}
