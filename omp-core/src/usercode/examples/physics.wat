;; Example OMP user-code module (ABI 1): custom physics hooks written without any toolchain.
;;
;; WebAssembly has no exp / ln / pow, so the module carries its own (range reduction + series, about 1e-15 relative).
;;
;;   omp_init      params [pre, ea_over_r, n_heat, q0, sigma]   (all optional, in this order)
;;   omp_property  in [T, freq, H, strain, strain_rate, wavelength_nm]   out [A * exp(-Ea/R / T)]    (Arrhenius law)
;;   omp_htc       in [Re, Pr, k, D, L/D, mu_ratio]   out [h]   Dittus-Boelter h = 0.023 Re^0.8 Pr^n k / D, n = n_heat (0.4)
;;   omp_friction  in [Re, rel_roughness]             out [f]   Darcy: 64/Re (Re <= 2300), Blasius 0.3164 Re^-0.25 above
;;   omp_source    in [t, x, y, z, T]                 out [S]   Gaussian source q0 * exp(-r^2 / (2 sigma^2))
;;   omp_kpi       in [n, t_0 .. t_n-1, y_0 .. y_n-1] out [RMS]  time-weighted RMS of a result channel (trapezoid rule)
(module
  (memory (export "memory") 16)

  (global $pre (mut f64) (f64.const 1))
  (global $ear (mut f64) (f64.const 0))
  (global $nh (mut f64) (f64.const 0.4))
  (global $q0 (mut f64) (f64.const 1))
  (global $sigma (mut f64) (f64.const 1))

  ;; ------------------------------------------------------------------------------------------------------ math
  ;; Natural logarithm of a positive normal number: x = m 2^e, m in [sqrt(1/2), sqrt(2)], ln m = 2 atanh((m-1)/(m+1)).
  (func $ln (param $x f64) (result f64)
    (local $bits i64) (local $e f64) (local $m f64) (local $s f64) (local $z f64) (local $p f64) (local $d f64)
    (if (f64.le (local.get $x) (f64.const 0)) (then (return (f64.const nan))))
    (local.set $bits (i64.reinterpret_f64 (local.get $x)))
    (local.set $e
      (f64.convert_i32_s
        (i32.sub
          (i32.wrap_i64 (i64.and (i64.shr_u (local.get $bits) (i64.const 52)) (i64.const 2047)))
          (i32.const 1023))))
    (local.set $m
      (f64.reinterpret_i64
        (i64.or (i64.and (local.get $bits) (i64.const 0x000fffffffffffff)) (i64.const 0x3ff0000000000000))))
    (if (f64.gt (local.get $m) (f64.const 1.4142135623730951))
      (then
        (local.set $m (f64.mul (local.get $m) (f64.const 0.5)))
        (local.set $e (f64.add (local.get $e) (f64.const 1)))))
    (local.set $s (f64.div (f64.sub (local.get $m) (f64.const 1)) (f64.add (local.get $m) (f64.const 1))))
    (local.set $z (f64.mul (local.get $s) (local.get $s)))
    ;; p = sum_{k=0}^{10} z^k / (2k + 1) by Horner's rule, divisors 21, 19, ..., 1
    (local.set $d (f64.const 21))
    (loop $h
      (local.set $p (f64.add (f64.mul (local.get $p) (local.get $z)) (f64.div (f64.const 1) (local.get $d))))
      (local.set $d (f64.sub (local.get $d) (f64.const 2)))
      (br_if $h (f64.ge (local.get $d) (f64.const 1))))
    (f64.add
      (f64.mul (local.get $e) (f64.const 0.6931471805599453))
      (f64.mul (f64.mul (f64.const 2) (local.get $s)) (local.get $p))))

  ;; exp(x) = 2^k exp(r), r = x - k ln 2, |r| <= ln2 / 2, Taylor series of degree 13 for exp(r).
  (func $exp (param $x f64) (result f64)
    (local $k f64) (local $r f64) (local $p f64) (local $n f64)
    (if (f64.gt (local.get $x) (f64.const 700)) (then (return (f64.const inf))))
    (if (f64.lt (local.get $x) (f64.const -700)) (then (return (f64.const 0))))
    (local.set $k (f64.nearest (f64.mul (local.get $x) (f64.const 1.4426950408889634))))
    (local.set $r
      (f64.sub
        (f64.sub (local.get $x) (f64.mul (local.get $k) (f64.const 6.93147180369123816490e-01)))
        (f64.mul (local.get $k) (f64.const 1.90821492927058770002e-10))))
    (local.set $p (f64.const 1))
    (local.set $n (f64.const 13))
    (loop $t
      (local.set $p
        (f64.add (f64.const 1) (f64.mul (local.get $p) (f64.div (local.get $r) (local.get $n)))))
      (local.set $n (f64.sub (local.get $n) (f64.const 1)))
      (br_if $t (f64.ge (local.get $n) (f64.const 1))))
    (f64.mul
      (local.get $p)
      (f64.reinterpret_i64
        (i64.shl
          (i64.extend_i32_s (i32.add (i32.trunc_f64_s (local.get $k)) (i32.const 1023)))
          (i64.const 52)))))

  ;; x^y for x >= 0
  (func $pow (param $x f64) (param $y f64) (result f64)
    (if (f64.lt (local.get $x) (f64.const 0)) (then (return (f64.const nan))))
    (if (f64.eq (local.get $x) (f64.const 0)) (then (return (f64.const 0))))
    (call $exp (f64.mul (local.get $y) (call $ln (local.get $x)))))

  ;; ------------------------------------------------------------------------------------------------------ ABI
  (func (export "omp_abi_version") (result i32) (i32.const 1))

  ;; Scratch area for the host: up to 65536 doubles at byte 1024 (the memory is 16 pages = 1 MiB).
  (func (export "omp_alloc") (param $n i32) (result i32)
    (if (result i32)
      (i32.or (i32.lt_s (local.get $n) (i32.const 0)) (i32.gt_s (local.get $n) (i32.const 65536)))
      (then (i32.const 0))
      (else (i32.const 1024))))

  (func (export "omp_init") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (if (i32.ge_s (local.get $nin) (i32.const 1)) (then (global.set $pre (f64.load (local.get $in)))))
    (if (i32.ge_s (local.get $nin) (i32.const 2)) (then (global.set $ear (f64.load offset=8 (local.get $in)))))
    (if (i32.ge_s (local.get $nin) (i32.const 3)) (then (global.set $nh (f64.load offset=16 (local.get $in)))))
    (if (i32.ge_s (local.get $nin) (i32.const 4)) (then (global.set $q0 (f64.load offset=24 (local.get $in)))))
    (if (i32.ge_s (local.get $nin) (i32.const 5)) (then (global.set $sigma (f64.load offset=32 (local.get $in)))))
    (i32.const 0))

  (func (export "omp_property") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (if (i32.or (i32.lt_s (local.get $nin) (i32.const 1)) (i32.lt_s (local.get $nout) (i32.const 1)))
      (then (return (i32.const 2))))
    (f64.store (local.get $out)
      (f64.mul
        (global.get $pre)
        (call $exp
          (f64.div
            (f64.neg (global.get $ear))
            (f64.max (f64.load (local.get $in)) (f64.const 1e-6))))))
    (i32.const 0))

  (func (export "omp_htc") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (if (i32.or (i32.lt_s (local.get $nin) (i32.const 4)) (i32.lt_s (local.get $nout) (i32.const 1)))
      (then (return (i32.const 2))))
    (f64.store (local.get $out)
      (f64.div
        (f64.mul
          (f64.mul
            (f64.mul (f64.const 0.023) (call $pow (f64.load (local.get $in)) (f64.const 0.8)))
            (call $pow (f64.load offset=8 (local.get $in)) (global.get $nh)))
          (f64.load offset=16 (local.get $in)))
        (f64.load offset=24 (local.get $in))))
    (i32.const 0))

  (func (export "omp_friction") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (local $re f64)
    (if (i32.or (i32.lt_s (local.get $nin) (i32.const 1)) (i32.lt_s (local.get $nout) (i32.const 1)))
      (then (return (i32.const 2))))
    (local.set $re (f64.load (local.get $in)))
    (if (f64.le (local.get $re) (f64.const 0)) (then (return (i32.const 3))))
    (if (f64.le (local.get $re) (f64.const 2300))
      (then (f64.store (local.get $out) (f64.div (f64.const 64) (local.get $re))))
      (else
        (f64.store (local.get $out)
          (f64.mul (f64.const 0.3164) (call $pow (local.get $re) (f64.const -0.25))))))
    (i32.const 0))

  (func (export "omp_source") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (local $x f64) (local $y f64) (local $z f64)
    (if (i32.or (i32.lt_s (local.get $nin) (i32.const 4)) (i32.lt_s (local.get $nout) (i32.const 1)))
      (then (return (i32.const 2))))
    (local.set $x (f64.load offset=8 (local.get $in)))
    (local.set $y (f64.load offset=16 (local.get $in)))
    (local.set $z (f64.load offset=24 (local.get $in)))
    (f64.store (local.get $out)
      (f64.mul
        (global.get $q0)
        (call $exp
          (f64.neg
            (f64.div
              (f64.add
                (f64.add (f64.mul (local.get $x) (local.get $x)) (f64.mul (local.get $y) (local.get $y)))
                (f64.mul (local.get $z) (local.get $z)))
              (f64.mul (f64.const 2) (f64.mul (global.get $sigma) (global.get $sigma))))))))
    (i32.const 0))

  (func (export "omp_kpi") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (local $n i32) (local $i i32) (local $tp i32) (local $yp i32) (local $acc f64) (local $y0 f64) (local $y1 f64)
    (local $dt f64) (local $t0 f64)
    (if (i32.or (i32.lt_s (local.get $nin) (i32.const 5)) (i32.lt_s (local.get $nout) (i32.const 1)))
      (then (return (i32.const 2))))
    (local.set $n (i32.trunc_f64_s (f64.load (local.get $in))))
    (if (i32.or (i32.lt_s (local.get $n) (i32.const 2))
                (i32.ne (local.get $nin) (i32.add (i32.const 1) (i32.mul (i32.const 2) (local.get $n)))))
      (then (return (i32.const 3))))
    (local.set $tp (i32.add (local.get $in) (i32.const 8)))
    (local.set $yp (i32.add (local.get $tp) (i32.mul (local.get $n) (i32.const 8))))
    (local.set $t0 (f64.load (local.get $tp)))
    (local.set $i (i32.const 0))
    (loop $l
      (local.set $y0 (f64.load (i32.add (local.get $yp) (i32.mul (local.get $i) (i32.const 8)))))
      (local.set $y1 (f64.load (i32.add (local.get $yp) (i32.mul (i32.add (local.get $i) (i32.const 1)) (i32.const 8)))))
      (local.set $dt
        (f64.sub
          (f64.load (i32.add (local.get $tp) (i32.mul (i32.add (local.get $i) (i32.const 1)) (i32.const 8))))
          (f64.load (i32.add (local.get $tp) (i32.mul (local.get $i) (i32.const 8))))))
      ;; trapezoid of y^2: dt (y0^2 + y1^2) / 2
      (local.set $acc
        (f64.add (local.get $acc)
          (f64.mul (f64.mul (f64.const 0.5) (local.get $dt))
            (f64.add (f64.mul (local.get $y0) (local.get $y0)) (f64.mul (local.get $y1) (local.get $y1))))))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (br_if $l (i32.lt_s (local.get $i) (i32.sub (local.get $n) (i32.const 1)))))
    (local.set $dt (f64.sub (f64.load (i32.add (local.get $tp) (i32.mul (i32.sub (local.get $n) (i32.const 1)) (i32.const 8)))) (local.get $t0)))
    (if (f64.le (local.get $dt) (f64.const 0)) (then (return (i32.const 3))))
    (f64.store (local.get $out) (f64.sqrt (f64.div (local.get $acc) (local.get $dt))))
    (i32.const 0))
)
