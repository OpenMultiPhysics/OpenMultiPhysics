// C ABI over the Cantera C++ API (chemical kinetics, thermodynamics, transport, equilibrium, 0D reactors, 1D
// flames), built as its own shared library libomp_cantera (see CMakeLists.txt); without OMP_HAVE_CANTERA every function is a stub that fails.
//
// Handles index a table of gas objects. Each handle is used by one thread at a time (cases run on separate
// threads with their own handles); the table and object creation / destruction are serialized by a mutex.
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include <memory>
#include <cmath>

#ifdef OMP_HAVE_CANTERA
#include "cantera/base/Solution.h"
#include "cantera/base/global.h"
#include "cantera/thermo/ThermoPhase.h"
#include "cantera/transport/Transport.h"
#include "cantera/zerodim.h"
#include "cantera/onedim.h"
#include "cantera/oneD/DomainFactory.h"
#endif

namespace {
void put(char* buf, int len, const std::string& s) {
  if (!buf || len <= 0) return;
  std::snprintf(buf, (size_t)len, "%s", s.c_str());
}
}  // namespace

#ifdef OMP_HAVE_CANTERA

namespace {
using namespace Cantera;

struct CtGas {
  shared_ptr<Solution> sol;
  std::string file, phase;
  size_t n = 0;
  shared_ptr<Reactor> reactor;   // persistent constant-volume reactor (own cloned Solution)
  shared_ptr<ReactorNet> net;
  shared_ptr<Reactor> reactor_p;  // persistent constant-pressure reactor (own cloned Solution)
  shared_ptr<ReactorNet> net_p;
};

std::mutex g_mu;
std::vector<std::unique_ptr<CtGas>> g_gases;

CtGas* get(int h) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (h < 0 || (size_t)h >= g_gases.size()) return nullptr;
  return g_gases[(size_t)h].get();
}

void ensure_reactor(CtGas& g) {
  if (g.reactor) return;
  g.reactor = newReactor4("IdealGasReactor", g.sol, true);
  g.reactor->setInitialVolume(1.0);
  g.net = std::make_shared<ReactorNet>(g.reactor);
}

void ensure_reactor_p(CtGas& g) {
  if (g.reactor_p) return;
  g.reactor_p = newReactor4("IdealGasConstPressureReactor", g.sol, true);
  g.reactor_p->setInitialVolume(1.0);
  g.net_p = std::make_shared<ReactorNet>(g.reactor_p);
}

std::string map_mode(const char* mode) {
  std::string m = mode ? mode : "";
  for (auto& c : m) c = (char)std::toupper((unsigned char)c);
  if (m == "TP" || m == "HP" || m == "SP" || m == "UV" || m == "TV") return m;
  throw CanteraError("omp_ct_equilibrate", "unknown equilibrium mode '{}'", m);
}

template <class F>
int guarded(char* err, int errlen, F&& f) {
  if (err && errlen > 0) err[0] = 0;
  try {
    return f();
  } catch (std::exception& e) {
    put(err, errlen, e.what());
  } catch (...) {
    put(err, errlen, "unknown Cantera error");
  }
  return -1;
}

int bad_handle(char* err, int errlen) {
  put(err, errlen, "invalid Cantera handle");
  return -1;
}
}  // namespace

extern "C" {

int omp_ct_available() { return 1; }

void omp_ct_version(char* buf, int len) {
  try {
    put(buf, len, Cantera::version());
  } catch (...) {
    put(buf, len, "");
  }
}

void omp_ct_add_data_dir(const char* dir) {
  try {
    if (dir && *dir) Cantera::addDataDirectory(dir);
  } catch (...) {
  }
}

int omp_ct_gas_new(const char* file, const char* phase, char* err, int errlen) {
  return guarded(err, errlen, [&]() -> int {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string f = file ? file : "", p = phase ? phase : "";
    auto g = std::make_unique<CtGas>();
    try {
      g->sol = newSolution(f, p, "mixture-averaged");
    } catch (std::exception&) {
      g->sol = newSolution(f, p, "none");  // mechanism without transport data: thermo + kinetics only
    }
    g->file = f;
    g->phase = p;
    g->n = g->sol->thermo()->nSpecies();
    for (size_t i = 0; i < g_gases.size(); ++i) {
      if (!g_gases[i]) {
        g_gases[i] = std::move(g);
        return (int)i;
      }
    }
    g_gases.push_back(std::move(g));
    return (int)g_gases.size() - 1;
  });
}

void omp_ct_gas_free(int h) {
  std::unique_ptr<CtGas> dead;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (h < 0 || (size_t)h >= g_gases.size()) return;
    dead = std::move(g_gases[(size_t)h]);
  }
  try {
    dead.reset();
  } catch (...) {
  }
}

int omp_ct_nsp(int h) {
  CtGas* g = get(h);
  return g ? (int)g->n : 0;
}

int omp_ct_species_name(int h, int k, char* buf, int len) {
  CtGas* g = get(h);
  if (!g || k < 0 || (size_t)k >= g->n) return -1;
  try {
    put(buf, len, g->sol->thermo()->speciesName((size_t)k));
    return 0;
  } catch (...) {
    return -1;
  }
}

int omp_ct_equilibrate(int h, const char* mode, double T, double p_or_rho, double* Y, double* T_out, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    std::string m = map_mode(mode);
    auto th = g->sol->thermo();
    if (m == "UV" || m == "TV") {
      th->setMassFractions(Y);
      th->setTemperature(T);
      th->setDensity(p_or_rho);
    } else {
      th->setState_TPY(T, p_or_rho, Y);
    }
    th->equilibrate(m);
    th->getMassFractions(Y);
    if (T_out) *T_out = th->temperature();
    return 0;
  });
}

int omp_ct_react_uv(int h, double* T, double rho, double* Y, double dt, double rtol, double atol, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    ensure_reactor(*g);
    auto th = g->reactor->phase()->thermo();
    th->setMassFractions(Y);
    th->setTemperature(*T);
    th->setDensity(rho);
    g->reactor->syncState();
    g->net->setTolerances(rtol > 0 ? rtol : 1e-8, atol > 0 ? atol : 1e-15);
    g->net->setInitialTime(0.0);
    g->net->advance(dt);
    *T = g->reactor->temperature();
    th->getMassFractions(Y);
    return 0;
  });
}

int omp_ct_transport(int h, double T, double p, const double* Y, double* mu, double* lambda, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    auto th = g->sol->thermo();
    th->setState_TPY(T, p, Y);
    auto tr = g->sol->transport();
    if (!tr || tr->transportModel() == "none") throw CanteraError("omp_ct_transport", "mechanism has no transport data");
    if (mu) *mu = tr->viscosity();
    if (lambda) *lambda = tr->thermalConductivity();
    return 0;
  });
}

int omp_ct_ignition_delay_mode(int h, int mode, double T, double p, const double* Y, double t_max, double rtol, double atol, double rise, double* tau, char* err, int errlen);

int omp_ct_ignition_delay(int h, double T, double p, const double* Y, double t_max, double* tau, char* err, int errlen) {
  return omp_ct_ignition_delay_mode(h, 0, T, p, Y, t_max, 0.0, 0.0, 0.0, tau, err, errlen);
}

// mode 0: adiabatic constant volume, 1: adiabatic constant pressure
// rtol / atol <= 0: 1e-9 / 1e-15; rise <= 0: 400 K (temperature rise that marks the ignition)
int omp_ct_ignition_delay_mode(int h, int mode, double T, double p, const double* Y, double t_max, double rtol, double atol, double rise, double* tau, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    shared_ptr<Reactor> reactor;
    shared_ptr<ReactorNet> net;
    if (mode == 1) {
      ensure_reactor_p(*g);
      reactor = g->reactor_p;
      net = g->net_p;
    } else {
      ensure_reactor(*g);
      reactor = g->reactor;
      net = g->net;
    }
    auto th = reactor->phase()->thermo();
    th->setState_TPY(T, p, Y);
    reactor->syncState();
    net->setTolerances(rtol > 0 ? rtol : 1e-9, atol > 0 ? atol : 1e-15);
    net->setInitialTime(0.0);
    const double dT_ign = rise > 0 ? rise : 400.0;
    double t_prev = 0.0, T_prev = T, best = 0.0, t_best = -1.0;
    bool ignited = false;
    double t_ign_seen = 0.0;
    for (long it = 0; it < 400000; ++it) {
      double t = net->step();
      double Tn = reactor->temperature();
      if (t > t_prev) {
        double r = (Tn - T_prev) / (t - t_prev);
        if (r > best) {
          best = r;
          t_best = 0.5 * (t + t_prev);
        }
      }
      t_prev = t;
      T_prev = Tn;
      if (!ignited && Tn - T > dT_ign) {
        ignited = true;
        t_ign_seen = t;
      }
      if (t >= t_max) break;
      // past the temperature rise: the steepest point is behind us once the time doubled
      if (ignited && t > 2.0 * t_ign_seen) break;
    }
    *tau = (ignited && t_best >= 0.0) ? t_best : -1.0;
    return 0;
  });
}

// Thermodynamic state functions per unit mass: out = rho, cp, cv, h, s, W, gamma, sound speed.
int omp_ct_props(int h, double T, double p, const double* Y, double* out, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    auto th = g->sol->thermo();
    th->setState_TPY(T, p, Y);
    double cp = th->cp_mass(), cv = th->cv_mass(), rho = th->density();
    out[0] = rho;
    out[1] = cp;
    out[2] = cv;
    out[3] = th->enthalpy_mass();
    out[4] = th->entropy_mass();
    out[5] = th->meanMolecularWeight();
    out[6] = cp / cv;
    // speed of sound a² = γ·(∂p/∂ρ)_T = γ/(ρ·κ_T): real fluids (PureFluidPhase) too; ideal gases give γ·p/ρ
    double a2 = cp / cv * th->pressure() / rho;
    try {
      double kt = th->isothermalCompressibility();
      if (kt > 0.0 && std::isfinite(kt)) a2 = cp / cv / (rho * kt);
    } catch (...) {
    }
    out[7] = std::sqrt(a2);
    return 0;
  });
}

// Mixture-averaged diffusion coefficients [m^2/s] of all species.
int omp_ct_mix_diff(int h, double T, double p, const double* Y, double* D, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    auto th = g->sol->thermo();
    th->setState_TPY(T, p, Y);
    auto tr = g->sol->transport();
    if (!tr || tr->transportModel() == "none") throw CanteraError("omp_ct_mix_diff", "mechanism has no transport data");
    tr->getMixDiffCoeffs(D);
    return 0;
  });
}

// Time history of an adiabatic reactor (mode 0: constant volume, 1: constant pressure) at the n output times
// t_out (increasing, from 0): temperature, pressure, density and the mass fractions at each (y_out[i * nsp + k]).
// The initial state is (T, p_or_rho [pressure for mode 1, density for mode 0], Y); Y is the initial composition.
int omp_ct_reactor_run(int h, int mode, double T, double p_or_rho, const double* Y, int n, const double* t_out, double rtol, double atol,
                       double* T_res, double* p_res, double* rho_res, double* y_out, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    shared_ptr<Reactor> reactor;
    shared_ptr<ReactorNet> net;
    if (mode == 1) {
      ensure_reactor_p(*g);
      reactor = g->reactor_p;
      net = g->net_p;
    } else {
      ensure_reactor(*g);
      reactor = g->reactor;
      net = g->net;
    }
    auto th = reactor->phase()->thermo();
    if (mode == 1) {
      th->setState_TPY(T, p_or_rho, Y);
    } else {
      th->setMassFractions(Y);
      th->setTemperature(T);
      th->setDensity(p_or_rho);
    }
    reactor->syncState();
    net->setTolerances(rtol > 0 ? rtol : 1e-9, atol > 0 ? atol : 1e-15);
    net->setInitialTime(0.0);
    size_t nsp = g->n;
    for (int i = 0; i < n; ++i) {
      if (t_out[i] > 0.0) net->advance(t_out[i]);
      T_res[i] = reactor->temperature();
      p_res[i] = th->pressure();
      rho_res[i] = th->density();
      th->getMassFractions(y_out + (size_t)i * nsp);
    }
    return 0;
  });
}

// transport: 0 mixture-averaged, 1 multicomponent, 2 unity Lewis number; refinement criteria <= 0: 10 / 0.08 / 0.1
int omp_ct_flame_speed(int h, double T, double p, const double* Y, int transport, double ratio, double slope, double curve, double* sl, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    // private Solution so the shared one keeps its state
    shared_ptr<Solution> sol;
    {
      std::lock_guard<std::mutex> lk(g_mu);
      sol = newSolution(g->file, g->phase, transport == 1 ? "multicomponent" : transport == 2 ? "unity-Lewis-number" : "mixture-averaged");
    }
    auto gas = sol->thermo();
    size_t nsp = gas->nSpecies();
    vector<double> x(nsp), yin(nsp), yout(nsp);
    gas->setState_TPY(T, p, Y);
    gas->getMoleFractions(x.data());
    gas->getMassFractions(yin.data());
    double rho_in = gas->density();
    gas->equilibrate("HP");
    gas->getMassFractions(yout.data());
    double rho_out = gas->density();
    double Tad = gas->temperature();

    auto flow = newDomain<Flow1D>("gas-flow", sol, "flow");
    flow->setFreeFlow();
    const int nz = 6;
    const double lz = 0.03, uin = 0.3;
    vector<double> z(nz);
    for (int i = 0; i < nz; ++i) z[i] = lz * i / (nz - 1);
    flow->setupGrid(nz, z.data());
    flow->setSteadyTolerances(1e-5, 1e-11);

    auto inlet = newDomain<Inlet1D>("inlet", sol);
    inlet->setMoleFractions(x.data());
    double mdot = uin * rho_in;
    inlet->setMdot(mdot);
    inlet->setTemperature(T);
    auto outlet = newDomain<Outlet1D>("outlet", sol);

    vector<shared_ptr<Domain1D>> domains{inlet, flow, outlet};
    Sim1D flame(domains);

    vector<double> locs{0.0, 0.3, 0.7, 1.0};
    double uout = mdot / rho_out;
    flow->setProfile("velocity", locs, vector<double>{uin, uin, uout, uout});
    flow->setProfile("T", locs, vector<double>{T, T, Tad, Tad});
    for (size_t i = 0; i < nsp; ++i)
      flow->setProfile(gas->speciesName(i), locs, vector<double>{yin[i], yin[i], yout[i], yout[i]});

    flow->setRefineCriteria(ratio > 0 ? ratio : 10.0, slope > 0 ? slope : 0.08, curve > 0 ? curve : 0.1);
    flame.setFixedTemperature(0.5 * (T + Tad));
    flow->setEnergyEnabled(true);
    flame.solve(0, true);
    if (sl) *sl = flow->values("velocity")[0];
    return 0;
  });
}

// Pure fluid (Cantera PureFluidPhase, e.g. liquidvapor.yaml HFC-134a / carbon-dioxide / water / methane): sets the
// state from a property pair and returns T, p, rho, h, s (per unit mass) and the vapor fraction in out[0..6].
// mode: "TP", "HP", "SP" (a = T / h / s, b = p), "PX" (saturated at p = a with vapor fraction x = b),
// "TX" (saturated at T = a, x = b), "TD" (T = a, density b).
int omp_ct_pure_state(int h, const char* mode, double a, double b, double* out, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    auto th = g->sol->thermo();
    std::string m = mode ? mode : "";
    if (m == "TP") th->setState_TP(a, b);
    else if (m == "HP") th->setState_HP(a, b);
    else if (m == "SP") th->setState_SP(a, b);
    else if (m == "PX") th->setState_Psat(a, b);
    else if (m == "TX") th->setState_Tsat(a, b);
    else if (m == "TD") th->setState_TD(a, b);
    else throw CanteraError("omp_ct_pure_state", "unknown property pair '{}'", m);
    out[0] = th->temperature();
    out[1] = th->pressure();
    out[2] = th->density();
    out[3] = th->enthalpy_mass();
    out[4] = th->entropy_mass();
    double x = 0.0;
    try {
      x = th->vaporFraction();
    } catch (...) {
      x = -1.0;
    }
    out[5] = x;
    return 0;
  });
}

// Critical point of a pure fluid: out = Tc, pc, rho_c.
int omp_ct_pure_crit(int h, double* out, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    auto th = g->sol->thermo();
    out[0] = th->critTemperature();
    out[1] = th->critPressure();
    out[2] = th->critDensity();
    return 0;
  });
}

}  // extern "C"

#else  // !OMP_HAVE_CANTERA

namespace {
int nope(char* err, int errlen) {
  put(err, errlen, "OpenMultiPhysics was built without Cantera (run scripts/build_cantera.sh and rebuild)");
  return -1;
}
}  // namespace

extern "C" {
int omp_ct_available() { return 0; }
void omp_ct_version(char* buf, int len) { put(buf, len, ""); }
void omp_ct_add_data_dir(const char*) {}
int omp_ct_gas_new(const char*, const char*, char* err, int errlen) { return nope(err, errlen); }
void omp_ct_gas_free(int) {}
int omp_ct_nsp(int) { return 0; }
int omp_ct_species_name(int, int, char*, int) { return -1; }
int omp_ct_equilibrate(int, const char*, double, double, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_react_uv(int, double*, double, double*, double, double, double, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_transport(int, double, double, const double*, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_ignition_delay(int, double, double, const double*, double, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_flame_speed(int, double, double, const double*, int, double, double, double, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_ignition_delay_mode(int, int, double, double, const double*, double, double, double, double, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_props(int, double, double, const double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_mix_diff(int, double, double, const double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_reactor_run(int, int, double, double, const double*, int, const double*, double, double, double*, double*, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_pure_state(int, const char*, double, double, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_pure_crit(int, double*, char* err, int errlen) { return nope(err, errlen); }
}

#endif
