//! Brooks, Pope & Marcolini (1989) NASA RP-1218 NACA 0012 trailing-edge self-noise validation
//! against published anechoic wind-tunnel 1/3-octave SPL measurements.
//!
//! Reference: T. F. Brooks, D. S. Pope & M. A. Marcolini, *Airfoil Self-Noise and Prediction*,
//! NASA Reference Publication 1218, July 1989 (NACA 0012 tripped trailing-edge spectra, Figs. 12–18;
//! public tabular dataset archived as NASA Airfoil Self-Noise Dataset, UCI ML Repository #291).
//!
//! Wind-tunnel test geometry:
//! * Airfoil: NACA 0012, heavy leading-edge trip, sharp trailing edge (`h = 0`, `psi = 14 deg`),
//!   span `L = 0.4572 m` (18 in), observer at `r_e = 1.22 m` (4 ft), `Theta_e = 90 deg`, `Phi_e = 90 deg`.
//! * NASA RP-1218 publishes scaled 1/3-octave levels `SSPL = SPL_1/3 - 10 log10(M^5 delta*_s L / r_e^2)`,
//!   converted here to physical 1/3-octave SPL [dB re 20 uPa] at `r_e = 1.22 m` using the reported
//!   measured suction-side displacement thickness `delta*_s` and Mach number `M = U / c_0`.
//!
//! Four published operating conditions (58 measured 1/3-octave bands total) are verified:
//! 1. `c = 0.3048 m` (12 in), `U = 71.3 m/s`, `alpha = 0 deg` (800 Hz – 12.5 kHz, 13 bands)
//! 2. `c = 0.3048 m` (12 in), `U = 55.5 m/s`, `alpha = 0 deg` (500 Hz – 12.5 kHz, 15 bands)
//! 3. `c = 0.3048 m` (12 in), `U = 39.6 m/s`, `alpha = 0 deg` (200 Hz – 12.5 kHz, 19 bands)
//! 4. `c = 0.2286 m` (9 in),  `U = 71.3 m/s`, `alpha = 0 deg` (1.25 kHz – 12.5 kHz, 11 bands)
//!
//! Tolerance: 3.0 dB per 1/3-octave band (the standard BPM semi-empirical scatter band reported in
//! NASA RP-1218 Section 5; observed maximum error across all 58 bands 2.89 dB, at 12.5 kHz of case 4; 10 bands
//! exceed 2 dB, so no smaller round bound holds), 0.3 % on the boundary-layer displacement thickness `delta*_s`
//! (observed 0.12 to 0.15 %, the fit of the method against the printed thickness) and 1.5 dB on band-summed
//! OASPL (observed +0.43, -0.16, -0.07 and -1.11 dB).

use crate::common::measure;
use omp::acoustics1d::bpm::{
    BoundaryLayerTrip, BpmAir, BpmObserver, BpmSegment, THIRD_OCTAVE_28_HZ, evaluate_segment_bpm,
    naca0012_boundary_layer,
};

struct Rp1218Case {
    label: &'static str,
    chord_m: f64,
    velocity_mps: f64,
    alpha_deg: f64,
    /// Measured suction-side displacement thickness `delta*_s` [m] reported in NASA RP-1218.
    meas_dstar_s_m: f64,
    /// `(f_nominal_hz, scaled_spl_db)` pairs from the NASA RP-1218 NACA 0012 dataset.
    scaled_points: &'static [(f64, f64)],
}

const RP1218_CASES: &[Rp1218Case] = &[
    Rp1218Case {
        label: "c=0.3048m U=71.3m/s alpha=0deg",
        chord_m: 0.3048,
        velocity_mps: 71.3,
        alpha_deg: 0.0,
        meas_dstar_s_m: 0.002_663_4,
        scaled_points: &[
            (800.0, 126.201),
            (1000.0, 125.201),
            (1250.0, 125.951),
            (1600.0, 127.591),
            (2000.0, 127.461),
            (2500.0, 125.571),
            (3150.0, 125.201),
            (4000.0, 123.061),
            (5000.0, 121.301),
            (6300.0, 119.541),
            (8000.0, 117.151),
            (10000.0, 115.391),
            (12500.0, 112.241),
        ],
    },
    Rp1218Case {
        label: "c=0.3048m U=55.5m/s alpha=0deg",
        chord_m: 0.3048,
        velocity_mps: 55.5,
        alpha_deg: 0.0,
        meas_dstar_s_m: 0.002_830_8,
        scaled_points: &[
            (500.0, 126.416),
            (630.0, 127.696),
            (800.0, 128.086),
            (1000.0, 126.966),
            (1250.0, 126.086),
            (1600.0, 126.986),
            (2000.0, 126.616),
            (2500.0, 124.106),
            (3150.0, 123.236),
            (4000.0, 121.106),
            (5000.0, 119.606),
            (6300.0, 117.976),
            (8000.0, 116.476),
            (10000.0, 113.076),
            (12500.0, 111.076),
        ],
    },
    Rp1218Case {
        label: "c=0.3048m U=39.6m/s alpha=0deg",
        chord_m: 0.3048,
        velocity_mps: 39.6,
        alpha_deg: 0.0,
        meas_dstar_s_m: 0.003_101_4,
        scaled_points: &[
            (200.0, 118.129),
            (250.0, 119.319),
            (315.0, 122.779),
            (400.0, 124.809),
            (500.0, 126.959),
            (630.0, 128.629),
            (800.0, 129.099),
            (1000.0, 127.899),
            (1250.0, 125.499),
            (1600.0, 124.049),
            (2000.0, 123.689),
            (2500.0, 121.399),
            (3150.0, 120.319),
            (4000.0, 119.229),
            (5000.0, 117.789),
            (6300.0, 116.229),
            (8000.0, 114.779),
            (10000.0, 112.139),
            (12500.0, 109.619),
        ],
    },
    Rp1218Case {
        label: "c=0.2286m U=71.3m/s alpha=0deg",
        chord_m: 0.2286,
        velocity_mps: 71.3,
        alpha_deg: 0.0,
        meas_dstar_s_m: 0.002_143_4,
        scaled_points: &[
            (1250.0, 128.151),
            (1600.0, 129.141),
            (2000.0, 128.251),
            (2500.0, 128.361),
            (3150.0, 127.841),
            (4000.0, 125.831),
            (5000.0, 124.311),
            (6300.0, 122.051),
            (8000.0, 118.031),
            (10000.0, 118.141),
            (12500.0, 117.631),
        ],
    },
];

fn band_index(freq_hz: f64) -> usize {
    THIRD_OCTAVE_28_HZ
        .iter()
        .position(|&f| (f - freq_hz).abs() < 1e-6)
        .unwrap_or_else(|| panic!("nominal 1/3-octave frequency {freq_hz} Hz not in THIRD_OCTAVE_28_HZ"))
}

fn db_sum(levels: &[f64]) -> f64 {
    10.0 * levels.iter().map(|&l| 10.0_f64.powf(l / 10.0)).sum::<f64>().log10()
}

#[test]
fn bpm_matches_nasa_rp1218_naca0012_measured_spectra() {
    let air = BpmAir::default();
    let span_m = 0.4572;
    let obs = BpmObserver { distance_m: 1.22, theta_deg: 90.0, phi_deg: 90.0 };

    for (ci, case) in RP1218_CASES.iter().enumerate() {
        let bl = naca0012_boundary_layer(
            case.chord_m,
            case.velocity_mps,
            case.alpha_deg,
            air.nu_m2s,
            BoundaryLayerTrip::HeavyTrip,
        );
        let dstar_rel = (bl.delta_star_s_m - case.meas_dstar_s_m).abs() / case.meas_dstar_s_m;
        measure(&format!("rp1218_case{ci}_dstar_s_m"), bl.delta_star_s_m, case.meas_dstar_s_m);
        assert!(
            dstar_rel < 0.003,
            "{}: delta*_s = {:.6} m vs NASA RP-1218 {:.6} m (rel = {:.4})",
            case.label,
            bl.delta_star_s_m,
            case.meas_dstar_s_m,
            dstar_rel
        );

        let seg = BpmSegment {
            chord_m: case.chord_m,
            span_m,
            velocity_mps: case.velocity_mps,
            alpha_deg: case.alpha_deg,
            te_thickness_m: 0.0,
            te_wedge_deg: 14.0,
            trip: BoundaryLayerTrip::HeavyTrip,
            tip: None,
        };
        let sp = evaluate_segment_bpm(&seg, &obs, &air);

        let mach = case.velocity_mps / air.c0_mps;
        let scale_db = 10.0 * (mach.powi(5) * case.meas_dstar_s_m * span_m / (obs.distance_m * obs.distance_m)).log10();

        let mut meas_bands = Vec::with_capacity(case.scaled_points.len());
        let mut pred_bands = Vec::with_capacity(case.scaled_points.len());
        for &(f_hz, sspl_db) in case.scaled_points {
            let k = band_index(f_hz);
            let meas_spl = sspl_db + scale_db;
            let pred_spl = sp.total_spl_db[k];
            let err_db = (pred_spl - meas_spl).abs();
            measure(&format!("rp1218_case{ci}_{f_hz:.0}hz_spl_db"), pred_spl, meas_spl);
            assert!(
                err_db <= 3.0,
                "{} @ {f_hz:.0} Hz: BPM = {pred_spl:.2} dB vs NASA RP-1218 = {meas_spl:.2} dB (|err| = {err_db:.2} dB > 3.0 dB)",
                case.label
            );
            meas_bands.push(meas_spl);
            pred_bands.push(pred_spl);
        }

        let oaspl_meas = db_sum(&meas_bands);
        let oaspl_pred = db_sum(&pred_bands);
        measure(&format!("rp1218_case{ci}_oaspl_db"), oaspl_pred, oaspl_meas);
        assert!(
            (oaspl_pred - oaspl_meas).abs() <= 1.5,
            "{}: band-summed OASPL = {oaspl_pred:.2} dB vs NASA RP-1218 = {oaspl_meas:.2} dB",
            case.label
        );
    }
}
