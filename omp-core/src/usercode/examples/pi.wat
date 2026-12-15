;; Example OMP user-code module (ABI 1): discrete PI controller with clamping and anti-windup, for a `ctl_wasm` block.
;;
;; It implements the same algorithm as the native gain-scheduled PID of the control palette with constant gains, no
;; derivative term and no bias (GainScheduledPid::step), so a closed loop with this module reproduces the native
;; controller.
;;
;;   omp_init  params [kp, ki, u_min, u_max]
;;   omp_step  in  [t, dt, sp, meas]   out [u]
;;
;;   e = sp - meas
;;   integ += ki * e_prev * dt        (skipped while the output sits on a limit and the update pushes further out)
;;   u = clamp(kp * e + integ, u_min, u_max)
(module
  (memory (export "memory") 1)

  (global $kp (mut f64) (f64.const 1))
  (global $ki (mut f64) (f64.const 0))
  (global $umin (mut f64) (f64.const -1e300))
  (global $umax (mut f64) (f64.const 1e300))
  (global $integ (mut f64) (f64.const 0))
  (global $eprev (mut f64) (f64.const 0))
  (global $lastu (mut f64) (f64.const 0))
  (global $first (mut i32) (i32.const 1))

  (func (export "omp_abi_version") (result i32) (i32.const 1))

  ;; Scratch area for the host: 4096 doubles at byte 1024.
  (func (export "omp_alloc") (param $n i32) (result i32)
    (if (result i32)
      (i32.or (i32.lt_s (local.get $n) (i32.const 0)) (i32.gt_s (local.get $n) (i32.const 4096)))
      (then (i32.const 0))
      (else (i32.const 1024))))

  (func (export "omp_init") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (if (i32.lt_s (local.get $nin) (i32.const 4)) (then (return (i32.const 2))))
    (global.set $kp (f64.load (local.get $in)))
    (global.set $ki (f64.load offset=8 (local.get $in)))
    (global.set $umin (f64.load offset=16 (local.get $in)))
    (global.set $umax (f64.load offset=24 (local.get $in)))
    (global.set $integ (f64.const 0))
    (global.set $eprev (f64.const 0))
    (global.set $lastu (f64.max (global.get $umin) (f64.min (f64.const 0) (global.get $umax))))
    (global.set $first (i32.const 1))
    (i32.const 0))

  (func (export "omp_step") (param $in i32) (param $nin i32) (param $out i32) (param $nout i32) (result i32)
    (local $dt f64) (local $e f64) (local $di f64) (local $u f64) (local $hold i32)
    (if (i32.or (i32.lt_s (local.get $nin) (i32.const 4)) (i32.lt_s (local.get $nout) (i32.const 1)))
      (then (return (i32.const 2))))
    (local.set $dt (f64.load offset=8 (local.get $in)))
    (local.set $e (f64.sub (f64.load offset=16 (local.get $in)) (f64.load offset=24 (local.get $in))))
    (if (i32.and (i32.eqz (global.get $first)) (f64.gt (local.get $dt) (f64.const 0)))
      (then
        (local.set $di (f64.mul (f64.mul (global.get $ki) (global.get $eprev)) (local.get $dt)))
        (local.set $hold
          (i32.or
            (i32.and (f64.ge (global.get $lastu) (global.get $umax)) (f64.gt (local.get $di) (f64.const 0)))
            (i32.and (f64.le (global.get $lastu) (global.get $umin)) (f64.lt (local.get $di) (f64.const 0)))))
        (if (i32.eqz (local.get $hold))
          (then (global.set $integ (f64.add (global.get $integ) (local.get $di)))))))
    (local.set $u (f64.add (f64.mul (global.get $kp) (local.get $e)) (global.get $integ)))
    (local.set $u (f64.max (global.get $umin) (f64.min (local.get $u) (global.get $umax))))
    (global.set $lastu (local.get $u))
    (global.set $eprev (local.get $e))
    (global.set $first (i32.const 0))
    (f64.store (local.get $out) (local.get $u))
    (i32.const 0))
)
