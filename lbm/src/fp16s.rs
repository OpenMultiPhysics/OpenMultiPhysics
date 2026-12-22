//! Shifted 16-bit floating-point storage (`FP16S`) constants and host helpers
//! (Lehmann et al., Phys. Rev. E 106, 015308, 2022).
//!
//! Reference:
//! - M. Lehmann, M. J. Krause, G. Amati, M. Sega, J. Harting, S. Gekle,
//!   "Accuracy and performance of the lattice Boltzmann method with 64-bit,
//!   32-bit, and customized 16-bit number formats," Phys. Rev. E 106, 015308, 2022.

pub use half::f16;

/// Exact power-of-two FP16S exponent scale factor: `2^15 = 32768.0`.
pub const FP16S_SCALE: f32 = 32768.0;

/// Exact power-of-two FP16S inverse scale factor: `2^-15 = 3.0517578125e-5`.
pub const FP16S_INV_SCALE: f32 = 3.0517578125e-5;

/// Maximum magnitude representable in FP16S: `65504.0 / 2^15 = 1.9990234375`.
pub const FP16S_MAX_VAL: f32 = 1.9990234375;

/// Maximum finite IEEE-754 `binary16` magnitude.
pub const FP16_RAW_MAX: f32 = 65504.0;

/// Encodes a shifted distribution function value (`f_i - w_i`) into `FP16S` (`f16`).
#[inline]
pub fn encode_fp16s(val: f32) -> f16 {
    let scaled = (val * FP16S_SCALE).clamp(-FP16_RAW_MAX, FP16_RAW_MAX);
    f16::from_f32(scaled)
}

/// Decodes an `FP16S` (`f16`) storage value back into a shifted `f32` population.
#[inline]
pub fn decode_fp16s(h: f16) -> f32 {
    h.to_f32() * FP16S_INV_SCALE
}

/// Encodes a shifted `f32` population into raw `u16` IEEE-754 `binary16` bits.
#[inline]
pub fn encode_fp16s_bits(val: f32) -> u16 {
    encode_fp16s(val).to_bits()
}

/// Decodes raw `u16` IEEE-754 `binary16` bits from `FP16S` storage back into `f32`.
#[inline]
pub fn decode_fp16s_bits(bits: u16) -> f32 {
    decode_fp16s(f16::from_bits(bits))
}

/// Dispatches `$body` over the DDF storage precision (`half::f16` when `$fp16s` is true,
/// `f32` otherwise) with zero runtime overhead and identical compiled GPU kernels.
///
/// Forms:
/// - `dispatch_fp!(cfg.fp16s, |F, fp| { ... })` binds both the element type alias `$F` and the
///   corresponding `bool` specialization flag `$fp` (`true` for `f16`, `false` for `f32`).
/// - `dispatch_fp!(cfg.fp16s, |F| { ... })` binds only the element type alias `$F`.
#[macro_export]
macro_rules! dispatch_fp {
    ($fp16s:expr, |$F:ident, $fp:ident| $body:block) => {
        if $fp16s {
            type $F = $crate::fp16s::f16;
            let $fp: bool = true;
            $body
        } else {
            type $F = f32;
            let $fp: bool = false;
            $body
        }
    };
    ($fp16s:expr, |$F:ident| $body:block) => {
        if $fp16s {
            type $F = $crate::fp16s::f16;
            $body
        } else {
            type $F = f32;
            $body
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16s_constants_and_round_trip() {
        assert_eq!(FP16S_SCALE * FP16S_INV_SCALE, 1.0);
        assert_eq!(FP16_RAW_MAX * FP16S_INV_SCALE, FP16S_MAX_VAL);

        let zero = encode_fp16s(0.0);
        assert_eq!(decode_fp16s(zero), 0.0);

        for &v in &[-0.15_f32, -1e-4, 1e-6, 0.025, 0.5, 1.5] {
            let decoded = decode_fp16s(encode_fp16s(v));
            assert!((decoded - v).abs() <= v.abs() * 1e-3 + 1e-8);
        }

        assert_eq!(decode_fp16s(encode_fp16s(10.0)), FP16S_MAX_VAL);
        assert_eq!(decode_fp16s(encode_fp16s(-10.0)), -FP16S_MAX_VAL);
    }
}
