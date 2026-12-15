/* Discrete PI controller with clamping and anti-windup for a ctl_wasm block, as a C plugin (same algorithm as
 * examples/pi.wat and the native gain-scheduled PID with constant gains and no derivative term).
 *
 *   omp_init  params [kp, ki, u_min, u_max]
 *   omp_step  in [t, dt, sp, meas]  out [u]
 */
#include "omp_usercode.h"

static double kp = 1.0, ki = 0.0, umin = -1e300, umax = 1e300;
static double integ = 0.0, eprev = 0.0, lastu = 0.0;
static int first = 1;

OMP_DECLARE_ABI()

OMP_ENTRY(omp_init) {
    (void)out;
    (void)out_len;
    if (in_len < 4) return 2;
    kp = in[0];
    ki = in[1];
    umin = in[2];
    umax = in[3];
    integ = 0.0;
    eprev = 0.0;
    lastu = 0.0 < umin ? umin : (0.0 > umax ? umax : 0.0);
    first = 1;
    return 0;
}

OMP_ENTRY(omp_step) {
    if (in_len < 4 || out_len < 1) return 2;
    double dt = in[1];
    double e = in[2] - in[3];
    if (!first && dt > 0.0) {
        double di = ki * eprev * dt;
        int hold = (lastu >= umax && di > 0.0) || (lastu <= umin && di < 0.0);
        if (!hold) integ += di;
    }
    double u = kp * e + integ;
    if (u < umin) u = umin;
    if (u > umax) u = umax;
    lastu = u;
    eprev = e;
    first = 0;
    out[0] = u;
    return 0;
}
