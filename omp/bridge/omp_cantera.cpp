// C ABI over the Cantera C++ API (chemical kinetics, thermodynamics, transport, equilibrium, 0D reactors, 1D
// flames), built as its own shared library libomp_cantera (see CMakeLists.txt); without OMP_HAVE_CANTERA every function is a stub that fails.
//
// Handles index a table of gas objects. Each handle is used by one thread at a time (cases run on separate
// threads with their own handles); the table and object creation / destruction are serialized by a mutex.
//
// Cantera's factories register themselves in an unprotected static list on first use and the deprecation warning
// bookkeeping is an unprotected shared set. Therefore every factory is created once (ensure_cantera_init, before the
// first object exists), deprecation warnings are switched off (no shared bookkeeping is touched afterwards) and every
// creation of Cantera objects (solutions, reactors, reservoirs, walls, flame domains) holds g_mu.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>
#include <memory>
#include <cmath>
#include <algorithm>
#include <map>
#include <utility>

#ifdef OMP_HAVE_CANTERA
#include "cantera/base/Solution.h"
#include "cantera/base/global.h"
#include "cantera/thermo/ThermoPhase.h"
#include "cantera/transport/Transport.h"
#include "cantera/zerodim.h"
#include "cantera/onedim.h"
#include "cantera/oneD/DomainFactory.h"
#include "cantera/kinetics/ReactionPath.h"
#include "cantera/kinetics/Reaction.h"
#include "cantera/base/ExtensionManagerFactory.h"
#include "cantera/kinetics/KineticsFactory.h"
#include "cantera/kinetics/ReactionRateFactory.h"
#include "cantera/numerics/Func1Factory.h"
#include "cantera/numerics/SystemJacobianFactory.h"
#include "cantera/thermo/PDSSFactory.h"
#include "cantera/thermo/ThermoFactory.h"
#include "cantera/transport/TransportFactory.h"
#include "cantera/zeroD/ConnectorFactory.h"
#include "cantera/zeroD/ReactorFactory.h"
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

// Closed reactor of 1 m^3 with a wall (heat transfer coefficient U on 1 m^2) to a reservoir whose temperature is
// set at every step: a reactor in a heat network. Members are listed so that they are destroyed in the order net,
// wall, reservoir, reactor (the reactor keeps a plain pointer to its wall).
struct CtWall {
  shared_ptr<Reactor> reactor;
  shared_ptr<Reservoir> reservoir;
  shared_ptr<Wall> wall;
  shared_ptr<ReactorNet> net;
  int mode = -1;
  bool valid = false;
  double time = 0.0;
  double T = 0.0;
  double rho = 0.0;
  double ua = 0.0;
  double T_wall = 0.0;
  double rtol = -1.0;
  double atol = -1.0;
  std::vector<double> Y;
};

struct CtGas {
  shared_ptr<Solution> sol;
  std::string file, phase;
  size_t n = 0;
  shared_ptr<Reactor> reactor;   // persistent constant-volume reactor (own cloned Solution)
  shared_ptr<ReactorNet> net;
  shared_ptr<Reactor> reactor_p;  // persistent constant-pressure reactor (own cloned Solution)
  shared_ptr<ReactorNet> net_p;
  CtWall rw;                      // reactor with a wall (omp_ct_reactor_step)
  // Post-step CVODE continuation state for omp_ct_react_uv (avoids BDF order/Jacobian reset)
  bool uv_valid = false;
  double uv_time = 0.0;
  double uv_T = 0.0;
  double uv_rho = 0.0;
  double uv_rtol = -1.0;
  double uv_atol = -1.0;
  std::vector<double> uv_Y;
};

std::mutex g_mu;
std::vector<std::unique_ptr<CtGas>> g_gases;

struct SolCacheKey {
  std::string file;
  std::string phase;
  std::string transport;
  bool operator<(const SolCacheKey& o) const {
    return std::tie(file, phase, transport) < std::tie(o.file, o.phase, o.transport);
  }
};

struct CachedSol {
  shared_ptr<Solution> tmpl;
  int64_t mtime = 0;
  uint64_t fsize = 0;
};

std::pair<int64_t, uint64_t> file_stamp(const std::string& path) {
  std::error_code ec;
  auto st = std::filesystem::status(path, ec);
  if (ec || !std::filesystem::is_regular_file(st)) return {0, 0};
  auto wt = std::filesystem::last_write_time(path, ec);
  int64_t mt = ec ? 0 : (int64_t)wt.time_since_epoch().count();
  auto sz = std::filesystem::file_size(path, ec);
  uint64_t fs = ec ? 0 : (uint64_t)sz;
  return {mt, fs};
}

// Immortal heap-allocated cache avoids static destruction order issues against Cantera singletons.
std::map<SolCacheKey, CachedSol>& sol_cache() {
  static auto* cache = new std::map<SolCacheKey, CachedSol>();
  return *cache;
}

// Clones a cached parsed Cantera Solution template (or parses & caches it on first use).
// Caller must hold g_mu.
shared_ptr<Solution> create_solution(const std::string& f, const std::string& p, const std::string& transport) {
  const SolCacheKey key{f, p, transport};
  const auto stamp = file_stamp(f);
  auto& cache = sol_cache();
  auto it = cache.find(key);
  if (it != cache.end() && it->second.mtime == stamp.first && it->second.fsize == stamp.second) {
    try {
      const auto& tmpl = it->second.tmpl;
      return tmpl->clone({}, tmpl->kinetics() != nullptr, tmpl->transport() != nullptr);
    } catch (...) {
      // Phase type does not support clone(): fall through to newSolution.
    }
  }
  shared_ptr<Solution> s;
  if (transport == "auto") {
    try {
      s = newSolution(f, p, "mixture-averaged");
    } catch (std::exception&) {
      s = newSolution(f, p, "none");  // mechanism without transport data: thermo + kinetics only
    }
  } else {
    s = newSolution(f, p, transport);
  }
  try {
    auto cloned = s->clone({}, s->kinetics() != nullptr, s->transport() != nullptr);
    if (cache.size() >= 64) cache.clear();
    cache[key] = CachedSol{s, stamp.first, stamp.second};
    return cloned;
  } catch (...) {
    return s;
  }
}

// Creates every Cantera factory singleton once, in one thread, before any parallel use, and silences the deprecation
// warnings (Application::warn_deprecated inserts into a shared std::set without a lock; with the flag set it returns
// before touching it). Called at the start of every entry point that can create Cantera objects.
void ensure_cantera_init() {
  static std::once_flag once;
  std::call_once(once, [] {
    try {
      suppress_deprecation_warnings();
      ThermoFactory::factory();
      KineticsFactory::factory();
      TransportFactory::factory();
      ReactionRateFactory::factory();
      PDSSFactory::factory();
      ReactorFactory::factory();
      ConnectorFactory::factory();
      DomainFactory::factory();
      SystemJacobianFactory::factory();
      Func1Factory::factory();
      Math1FactoryA::factory();
      Math1FactoryB::factory();
      ExtensionManagerFactory::factory();
    } catch (...) {
    }
  });
}

CtGas* get(int h) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (h < 0 || (size_t)h >= g_gases.size()) return nullptr;
  return g_gases[(size_t)h].get();
}

void ensure_reactor(CtGas& g) {
  ensure_cantera_init();
  std::lock_guard<std::mutex> lk(g_mu);
  if (g.reactor) return;
  g.reactor = newReactor4("IdealGasReactor", g.sol, true);
  g.reactor->setInitialVolume(1.0);
  g.net = std::make_shared<ReactorNet>(g.reactor);
}

void ensure_reactor_p(CtGas& g) {
  ensure_cantera_init();
  std::lock_guard<std::mutex> lk(g_mu);
  if (g.reactor_p) return;
  g.reactor_p = newReactor4("IdealGasConstPressureReactor", g.sol, true);
  g.reactor_p->setInitialVolume(1.0);
  g.net_p = std::make_shared<ReactorNet>(g.reactor_p);
}

// Creates (or keeps, when the mode is the same) the wall reactor: mode 0 constant volume, 1 constant pressure.
void ensure_wall_reactor(CtGas& g, int mode) {
  ensure_cantera_init();
  std::lock_guard<std::mutex> lk(g_mu);
  if (g.rw.reactor && g.rw.mode == mode) return;
  g.rw = CtWall();
  auto reactor = newReactor4(mode == 1 ? "IdealGasConstPressureReactor" : "IdealGasReactor", g.sol, true);
  reactor->setInitialVolume(1.0);
  auto reservoir = newReservoir(g.sol, true);
  shared_ptr<ReactorBase> left = reactor;
  shared_ptr<ReactorBase> right = reservoir;
  auto wall = std::make_shared<Wall>(left, right);
  wall->setArea(1.0);
  wall->setHeatTransferCoeff(0.0);
  g.rw.reactor = reactor;
  g.rw.reservoir = reservoir;
  g.rw.wall = wall;
  g.rw.net = std::make_shared<ReactorNet>(reactor);
  g.rw.mode = mode;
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
    ensure_cantera_init();
    std::lock_guard<std::mutex> lk(g_mu);
    std::string f = file ? file : "", p = phase ? phase : "";
    auto g = std::make_unique<CtGas>();
    g->sol = create_solution(f, p, "auto");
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
    const double rt = rtol > 0 ? rtol : 1e-8;
    const double at = atol > 0 ? atol : 1e-15;
    auto th = g->reactor->phase()->thermo();
    bool cont = g->uv_valid
                && rt == g->uv_rtol
                && at == g->uv_atol
                && g->uv_Y.size() == g->n
                && std::abs(*T - g->uv_T) <= 1e-13 * std::max(1.0, std::abs(g->uv_T))
                && std::abs(rho - g->uv_rho) <= 1e-13 * std::max(1.0, std::abs(g->uv_rho));
    if (cont) {
      for (size_t k = 0; k < g->n; ++k) {
        if (std::abs(Y[k] - g->uv_Y[k]) > 1e-13) {
          cont = false;
          break;
        }
      }
    }
    g->uv_valid = false;
    if (cont) {
      const double t_next = g->uv_time + dt;
      g->net->advance(t_next);
      g->uv_time = t_next;
    } else {
      th->setMassFractions(Y);
      th->setTemperature(*T);
      th->setDensity(rho);
      g->reactor->syncState();
      if (rt != g->uv_rtol || at != g->uv_atol) {
        g->net->setTolerances(rt, at);
        g->uv_rtol = rt;
        g->uv_atol = at;
      }
      g->net->setInitialTime(0.0);
      g->net->advance(dt);
      g->uv_time = dt;
    }
    *T = g->reactor->temperature();
    th->getMassFractions(Y);
    g->uv_T = *T;
    g->uv_rho = rho;
    g->uv_Y.assign(Y, Y + g->n);
    g->uv_valid = true;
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
      g->uv_valid = false;
      g->uv_rtol = -1.0;
      g->uv_atol = -1.0;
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
    double rate = 0.0;
    for (long it = 0; it < 400000; ++it) {
      double t = net->step();
      // the integrator step can end beyond t_max (and an ignition that happens only in that step must not be counted):
      // the first step past t_max is discarded
      if (t > t_max) break;
      double Tn = reactor->temperature();
      rate = 0.0;
      if (t > t_prev) {
        rate = (Tn - T_prev) / (t - t_prev);
        if (rate > best) {
          best = rate;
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
      // past the temperature rise and the time doubled: stop once the heat release has died down (rate below 0.1 %
      // of the steepest rise seen), so that a cool flame followed by the main ignition (two-stage ignition) is
      // followed to its steepest point instead of cut off at twice the time of the first rise
      if (ignited && t > 2.0 * t_ign_seen && rate < 1e-3 * best) break;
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
      g->uv_valid = false;
      g->uv_rtol = -1.0;
      g->uv_atol = -1.0;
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

// One step of dt seconds of a closed reactor (mode 0: constant volume, 1: constant pressure) whose wall exchanges heat
// with a reservoir at T_wall: the heat into the gas is U_a (T_wall - T), with U_a [W/K] per m^3 of gas at the state
// given (the reactor is 1 m^3 at the start of the step, so a real reactor of volume V has U_a = h*A / V).
// In: T, the state variable (pressure for mode 1, density for mode 0), the composition Y.
// Out: T, Y, the pressure and density at the end, and the change of the specific internal energy (mode 0) or enthalpy
// (mode 1) over the step, which a closed reactor gains only through the wall: m * de / dt is the mean wall heat flow.
int omp_ct_reactor_step(int h, int mode, double* T, double p_or_rho, double* Y, double dt, double ua, double T_wall, double rtol, double atol,
                        double* p_out, double* rho_out, double* de, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    ensure_wall_reactor(*g, mode);
    auto& rw = g->rw;
    auto th = rw.reactor->phase()->thermo();
    const double rt = rtol > 0 ? rtol : 1e-9;
    const double at = atol > 0 ? atol : 1e-15;
    const double ua_clamped = ua > 0.0 ? ua : 0.0;
    bool cont = (mode == 0)
                && rw.valid
                && rt == rw.rtol
                && at == rw.atol
                && rw.Y.size() == g->n
                && std::abs(*T - rw.T) <= 1e-13 * std::max(1.0, std::abs(rw.T))
                && std::abs(p_or_rho - rw.rho) <= 1e-13 * std::max(1.0, std::abs(rw.rho))
                && std::abs(ua_clamped - rw.ua) <= 1e-13 * std::max(1.0, std::abs(rw.ua))
                && std::abs(T_wall - rw.T_wall) <= 1e-13 * std::max(1.0, std::abs(rw.T_wall));
    if (cont) {
      for (size_t k = 0; k < g->n; ++k) {
        if (std::abs(Y[k] - rw.Y[k]) > 1e-13) {
          cont = false;
          break;
        }
      }
    }
    rw.valid = false;
    double e0 = 0.0;
    if (cont) {
      e0 = th->intEnergy_mass();
      const double t_next = rw.time + dt;
      rw.net->advance(t_next);
      rw.time = t_next;
    } else {
      rw.reactor->setInitialVolume(1.0);
      if (mode == 1) {
        th->setState_TPY(*T, p_or_rho, Y);
      } else {
        th->setMassFractions(Y);
        th->setTemperature(*T);
        th->setDensity(p_or_rho);
      }
      rw.reactor->syncState();
      e0 = mode == 1 ? th->enthalpy_mass() : th->intEnergy_mass();
      auto tr = rw.reservoir->phase()->thermo();
      tr->setTemperature(T_wall);
      rw.reservoir->syncState();
      rw.wall->setHeatTransferCoeff(ua_clamped);
      if (rt != rw.rtol || at != rw.atol) {
        rw.net->setTolerances(rt, at);
        rw.rtol = rt;
        rw.atol = at;
      }
      rw.net->setInitialTime(0.0);
      rw.net->advance(dt);
      rw.time = dt;
    }
    *T = rw.reactor->temperature();
    th->getMassFractions(Y);
    *p_out = th->pressure();
    *rho_out = th->density();
    *de = (mode == 1 ? th->enthalpy_mass() : th->intEnergy_mass()) - e0;
    if (mode == 0) {
      rw.T = *T;
      rw.rho = p_or_rho;
      rw.ua = ua_clamped;
      rw.T_wall = T_wall;
      rw.Y.assign(Y, Y + g->n);
      rw.valid = true;
    }
    return 0;
  });
}

// Reaction-path graph of an element at the state (T, p, Y): the net flux of the element between species pairs (the
// reaction rates times the atoms of the element that go from the reactant to the product, Cantera's
// ReactionPathDiagram), kmol of atoms / m^3 / s. Edges are directed from the donor to the receiver (positive net flux),
// sorted by decreasing flux; the largest `cap` are returned in from / to (species indices) and flux, the number of
// edges found in n_edges. An element that the mechanism does not have gives no edges.
int omp_ct_rxn_path(int h, double T, double p, const double* Y, const char* element, int cap, int* from, int* to, double* flux, int* n_edges,
                    char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    g->sol->thermo()->setState_TPY(T, p, Y);
    ReactionPathDiagram d(g->sol->kinetics(), element ? element : "");
    d.build();
    // net flux between the two species of a pair: positive from the lower to the higher index
    std::map<std::pair<size_t, size_t>, double> net;
    for (size_t i = 0; i < d.nPaths(); ++i) {
      Path* path = d.path(i);
      size_t a = path->begin()->number, b = path->end()->number;
      if (a == b) continue;
      net[{std::min(a, b), std::max(a, b)}] += (a < b ? 1.0 : -1.0) * path->flow();
    }
    struct Edge {
      int from, to;
      double flux;
    };
    std::vector<Edge> edges;
    for (const auto& kv : net) {
      double f = kv.second;
      if (f > 0.0) {
        edges.push_back({(int)kv.first.first, (int)kv.first.second, f});
      } else if (f < 0.0) {
        edges.push_back({(int)kv.first.second, (int)kv.first.first, -f});
      }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) { return x.flux > y.flux; });
    *n_edges = (int)edges.size();
    for (int i = 0; i < cap && i < (int)edges.size(); ++i) {
      from[i] = edges[(size_t)i].from;
      to[i] = edges[(size_t)i].to;
      flux[i] = edges[(size_t)i].flux;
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
    ensure_cantera_init();
    shared_ptr<Solution> sol;
    {
      std::lock_guard<std::mutex> lk(g_mu);
      sol = create_solution(g->file, g->phase, transport == 1 ? "multicomponent" : transport == 2 ? "unity-Lewis-number" : "mixture-averaged");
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

    // domain creation can create Cantera factories and registers in shared static state: serialized
    std::unique_lock<std::mutex> create_lock(g_mu);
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
    create_lock.unlock();

    vector<double> locs{0.0, 0.3, 0.7, 1.0};
    double uout = mdot / rho_out;
    auto reset_profiles = [&]() {
      flow->setProfile("velocity", locs, vector<double>{uin, uin, uout, uout});
      flow->setProfile("T", locs, vector<double>{T, T, Tad, Tad});
      for (size_t i = 0; i < nsp; ++i)
        flow->setProfile(gas->speciesName(i), locs, vector<double>{yin[i], yin[i], yout[i], yout[i]});
    };
    reset_profiles();

    flow->setRefineCriteria(ratio > 0 ? ratio : 10.0, slope > 0 ? slope : 0.08, curve > 0 ? curve : 0.1);
    flame.setFixedTemperature(0.5 * (T + Tad));
    flow->setEnergyEnabled(true);
    // The initial 3 cm domain can be narrower than the flame (slow lean / rich / high-pressure flames, or low
    // preheat): the temperature gradient at either end is then not small compared with the mean gradient and the
    // computed speed depends on the domain. As in Cantera's FreeFlame.solve(auto=True), the solution is accepted only
    // when both end gradients are below 2 % of the mean gradient; otherwise the domain width is doubled (the profiles
    // stretch with the grid points) and the flame solved again, up to 7 doublings (3 cm -> 3.84 m).
    // If an early solve throws on a too-narrow domain, reset onto a doubled domain and retry.
    for (int attempt = 0;; ++attempt) {
      try {
        flame.solve(0, true);
      } catch (const std::exception&) {
        if (attempt >= 7) throw;
        double width = lz * std::pow(2.0, attempt + 1);
        vector<double> wide(nz);
        for (int i = 0; i < nz; ++i) wide[i] = width * i / (nz - 1);
        flow->setupGrid(wide.size(), wide.data());
        reset_profiles();
        continue;
      }
      const auto& xg = flow->grid();
      auto Tg = flow->values("T");
      const size_t np = xg.size();
      bool narrow = false;
      if (np >= 4 && Tg.size() >= np) {
        double dx = xg[np - 1] - xg[0];
        double mRef = dx > 0.0 ? (Tg[np - 1] - Tg[0]) / dx : 0.0;
        if (std::abs(mRef) > 1e-12) {
          double dxl = xg[1] - xg[0];
          double dxr = xg[np - 3] - xg[np - 1];
          double mLeft = dxl != 0.0 ? (Tg[1] - Tg[0]) / dxl / mRef : 0.0;
          double mRight = dxr != 0.0 ? (Tg[np - 3] - Tg[np - 1]) / dxr / mRef : 0.0;
          narrow = mLeft > 0.02 || mRight > 0.02;
        }
      }
      if (!narrow || attempt >= 7) break;
      vector<double> wide(xg);
      for (auto& v : wide) v *= 2.0;
      flow->setupGrid(wide.size(), wide.data());
    }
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

// -----------------------------------------------------------------------------
// Kinetic sensitivity, rates of progress & extended 0D/1D reactors
// -----------------------------------------------------------------------------

// Volumetric chemical heat release rate: q_dot = -sum_k h_bar_k * wdot_k [W/m^3],
// where h_bar_k [J/kmol] are partial molar enthalpies and wdot_k [kmol/(m^3*s)] are net production rates.
static double compute_hrr(ThermoPhase& th, Kinetics& kin, size_t nsp) {
  std::vector<double> hk(nsp), wdot(nsp);
  th.getPartialMolarEnthalpies(hk.data());
  kin.getNetProductionRates(wdot.data());
  double q = 0.0;
  for (size_t k = 0; k < nsp; ++k) q -= hk[k] * wdot[k];
  return q;
}

int omp_ct_nrxn(int h) {
  CtGas* g = get(h);
  if (!g || !g->sol || !g->sol->kinetics()) return 0;
  return (int)g->sol->kinetics()->nReactions();
}

int omp_ct_rxn_equation(int h, int i, char* buf, int len) {
  CtGas* g = get(h);
  if (!g || !g->sol || !g->sol->kinetics()) return -1;
  auto kin = g->sol->kinetics();
  if (i < 0 || (size_t)i >= kin->nReactions()) return -1;
  try {
    put(buf, len, kin->reaction((size_t)i)->equation());
    return 0;
  } catch (...) {
    return -1;
  }
}

// Forward, reverse, and net reaction rates of progress [kmol/(m^3*s)] and species net production rates [kmol/(m^3*s)].
// Any output pointer may be null if not needed.
int omp_ct_rop(int h, double T, double p, const double* Y, double* fwd, double* rev, double* net, double* prod_sp,
               char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    auto th = g->sol->thermo();
    auto kin = g->sol->kinetics();
    if (!kin) throw CanteraError("omp_ct_rop", "mechanism has no kinetics");
    th->setState_TPY(T, p, Y);
    if (fwd) kin->getFwdRatesOfProgress(fwd);
    if (rev) kin->getRevRatesOfProgress(rev);
    if (net) kin->getNetRatesOfProgress(net);
    if (prod_sp) kin->getNetProductionRates(prod_sp);
    return 0;
  });
}

// Normalized reaction rate sensitivities S_{k,i} = (1 / y_k) * (dy_k / dp_i) (dimensionless) at t = t_end.
// mode 0: constant-volume IdealGasReactor (p_or_rho = density [kg/m^3]);
// mode 1: constant-pressure IdealGasConstPressureReactor (p_or_rho = pressure [Pa]).
// sens_T[0..nrxn-1]: sensitivity of temperature; sens_Y[0..nrxn-1]: sensitivity of species target_species (both optional).
int omp_ct_sensitivity(int h, int mode, double T, double p_or_rho, const double* Y, double t_end, int target_species,
                       double* sens_T, double* sens_Y, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    ensure_cantera_init();
    shared_ptr<Reactor> reactor;
    shared_ptr<ReactorNet> net;
    {
      std::lock_guard<std::mutex> lk(g_mu);
      reactor = newReactor4(mode == 1 ? "IdealGasConstPressureReactor" : "IdealGasReactor", g->sol, true);
      reactor->setInitialVolume(1.0);
      net = std::make_shared<ReactorNet>(reactor);
    }
    auto th = reactor->phase()->thermo();
    auto kin = reactor->phase()->kinetics();
    if (!kin) throw CanteraError("omp_ct_sensitivity", "mechanism has no kinetics");
    const size_t nrxn = kin->nReactions();
    if (mode == 1) {
      th->setState_TPY(T, p_or_rho, Y);
    } else {
      th->setMassFractions(Y);
      th->setTemperature(T);
      th->setDensity(p_or_rho);
    }
    reactor->syncState();
    for (size_t i = 0; i < nrxn; ++i) {
      reactor->addSensitivityReaction(i);
    }
    net->setTolerances(1e-8, 1e-15);
    net->setSensitivityTolerances(1e-4, 1e-6);
    net->setInitialTime(0.0);
    if (t_end > 0.0) net->advance(t_end);

    if (sens_T) {
      for (size_t i = 0; i < nrxn; ++i) {
        sens_T[i] = net->sensitivity("temperature", i);
      }
    }
    if (sens_Y && target_species >= 0 && (size_t)target_species < g->n) {
      const std::string sp_name = th->speciesName((size_t)target_species);
      for (size_t i = 0; i < nrxn; ++i) {
        sens_Y[i] = net->sensitivity(sp_name, i);
      }
    }
    return 0;
  });
}

// Steady-state Perfectly Stirred Reactor (PSR) at constant pressure p [Pa], residence time tau_res [s],
// reactor volume vol [m^3], and wall heat loss q_loss [W] (positive = heat leaving reactor).
// Governing steady balances:
//   m_dot = rho * V / tau_res  [kg/s]
//   m_dot * (Y_k - Y_{k,in}) = V * W_k * wdot_k
//   m_dot * (h - h_in) = -q_loss
// Initializes the reactor on the adiabatic equilibrium (burning) branch and iterates m_dot = rho*V/tau_res
// until steady-state convergence. Returns T_out [K], Y_out[0..nsp-1], and volumetric hrr_out [W/m^3].
int omp_ct_psr_steady(int h, double T_in, double p, const double* Y_in, double tau_res, double vol, double q_loss,
                      double* T_out, double* Y_out, double* hrr_out, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    if (tau_res <= 0.0) throw CanteraError("omp_ct_psr_steady", "residence time tau_res must be > 0");
    const double V = vol > 0.0 ? vol : 1.0;
    ensure_cantera_init();

    // Destruction order matters: net, wall, flow devices must be destroyed before reservoirs and reactor.
    shared_ptr<Reservoir> inlet, exhaust;
    shared_ptr<Reactor> reactor;
    shared_ptr<Func1> q_fn;
    shared_ptr<MassFlowController> mfc;
    shared_ptr<PressureController> pc;
    shared_ptr<Wall> wall;
    shared_ptr<ReactorNet> net;
    {
      std::lock_guard<std::mutex> lk(g_mu);
      inlet = newReservoir(g->sol, true);
      exhaust = newReservoir(g->sol, true);
      reactor = newReactor4("IdealGasConstPressureReactor", g->sol, true);
      reactor->setInitialVolume(V);

      auto th_in = inlet->phase()->thermo();
      th_in->setState_TPY(T_in, p, Y_in);
      inlet->syncState();

      auto th_ex = exhaust->phase()->thermo();
      th_ex->setState_TPY(T_in, p, Y_in);
      exhaust->syncState();

      // Start on the HP-equilibrium burning branch so reactive mixtures do not remain trivially extinguished.
      auto th_r = reactor->phase()->thermo();
      th_r->setState_TPY(T_in, p, Y_in);
      try {
        th_r->equilibrate("HP");
      } catch (...) {
        th_r->setState_TPY(T_in, p, Y_in);
      }
      reactor->syncState();

      mfc = std::make_shared<MassFlowController>(inlet, reactor);
      pc = std::make_shared<PressureController>(reactor, exhaust);
      pc->setPrimary(mfc);
      pc->setPressureCoeff(1e-5);

      if (std::abs(q_loss) > 0.0) {
        q_fn = std::make_shared<Const1>(q_loss);
        wall = std::make_shared<Wall>(reactor, exhaust);
        wall->setArea(1.0);
        wall->setHeatTransferCoeff(0.0);
        wall->setHeatFlux(q_fn);  // positive flux goes left (reactor) -> right (exhaust)
      }

      net = std::make_shared<ReactorNet>(reactor);
    }

    net->setTolerances(1e-9, 1e-15);
    auto th_r = reactor->phase()->thermo();
    const size_t nsp = g->n;
    std::vector<double> Y_prev(nsp), Y_cur(nsp);

    // Outer fixed-point loop keeps both reactor volume == V and m_dot = rho_reactor * V / tau_res consistent.
    double mdot_prev = -1.0;
    for (int outer = 0; outer < 12; ++outer) {
      reactor->setInitialVolume(V);
      reactor->syncState();
      net->reinitialize();
      double mdot = th_r->density() * V / tau_res;
      mfc->setMassFlowRate(mdot);

      bool solved = false;
      try {
        net->solveSteady(0);
        solved = true;
      } catch (...) {
        solved = false;
      }
      if (!solved) {
        net->setInitialTime(0.0);
        double t_cur = 0.0;
        const double dt_chunk = std::max(tau_res, 1e-6);
        const double t_limit = std::max(80.0 * tau_res, 1e-3);
        double T_prev = reactor->temperature();
        th_r->getMassFractions(Y_prev.data());
        for (int it = 0; it < 200 && t_cur < t_limit; ++it) {
          t_cur += dt_chunk;
          net->advance(t_cur);
          double T_now = reactor->temperature();
          th_r->getMassFractions(Y_cur.data());
          double max_dY = 0.0;
          for (size_t k = 0; k < nsp; ++k) max_dY = std::max(max_dY, std::abs(Y_cur[k] - Y_prev[k]));
          if (std::abs(T_now - T_prev) < 1e-4 && max_dY < 1e-7) break;
          T_prev = T_now;
          Y_prev.swap(Y_cur);
        }
      }

      double v_cur = reactor->volume();
      double mdot_new = th_r->density() * V / tau_res;
      if (mdot_prev > 0.0 && std::abs(mdot_new - mdot_prev) <= 1e-7 * mdot_new && std::abs(v_cur - V) <= 1e-7 * V) break;
      mdot_prev = mdot_new;
    }

    if (T_out) *T_out = reactor->temperature();
    if (Y_out) th_r->getMassFractions(Y_out);
    if (hrr_out) *hrr_out = compute_hrr(*th_r, *reactor->phase()->kinetics(), nsp);
    return 0;
  });
}

// 1D burner-stabilized premixed flame (Flow1D unstrained + Inlet1D + Outlet1D + Sim1D).
// Inputs: T_burner [K], p [Pa], Y_in[nsp], mdot_flux [kg/(m^2*s)], domain length [m].
// Outputs: *n_pts = total grid points solved; up to max_pts entries written into z_out [m],
// T_out [K], Y_out_flat [j*nsp + k], and volumetric hrr_out [W/m^3].
int omp_ct_burner_flame(int h, double T_burner, double p, const double* Y_in, double mdot_flux, double length,
                        int max_pts, int* n_pts, double* z_out, double* T_out, double* Y_out_flat, double* hrr_out,
                        char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    if (mdot_flux <= 0.0) throw CanteraError("omp_ct_burner_flame", "mdot_flux must be > 0");
    const double lz = length > 0.0 ? length : 0.05;
    ensure_cantera_init();

    shared_ptr<Solution> sol;
    {
      std::lock_guard<std::mutex> lk(g_mu);
      sol = create_solution(g->file, g->phase, "mixture-averaged");
    }
    auto gas = sol->thermo();
    const size_t nsp = gas->nSpecies();
    std::vector<double> x(nsp), yin(nsp), yout(nsp);
    gas->setState_TPY(T_burner, p, Y_in);
    gas->getMoleFractions(x.data());
    gas->getMassFractions(yin.data());
    const double rho_in = gas->density();

    gas->equilibrate("HP");
    gas->getMassFractions(yout.data());
    const double rho_out = gas->density();
    const double Tad = gas->temperature();
    gas->setState_TPY(T_burner, p, Y_in);

    std::unique_lock<std::mutex> create_lock(g_mu);
    auto flow = newDomain<Flow1D>("gas-flow", sol, "flow");
    flow->setUnstrainedFlow();
    flow->setPressure(p);
    const int nz = 6;
    std::vector<double> z0(nz);
    for (int i = 0; i < nz; ++i) z0[i] = lz * i / (nz - 1);
    flow->setupGrid(nz, z0.data());
    flow->setSteadyTolerances(1e-5, 1e-11);

    auto inlet = newDomain<Inlet1D>("inlet", sol, "burner");
    inlet->setMoleFractions(x.data());
    inlet->setMdot(mdot_flux);
    inlet->setTemperature(T_burner);
    auto outlet = newDomain<Outlet1D>("outlet", sol, "outlet");

    std::vector<shared_ptr<Domain1D>> domains{inlet, flow, outlet};
    Sim1D flame(domains);
    create_lock.unlock();

    const double u_in = mdot_flux / rho_in;
    const double u_out = mdot_flux / rho_out;
    std::vector<double> locs{0.0, 0.2, 0.4, 1.0};
    flow->setProfile("velocity", locs, std::vector<double>{u_in, u_in, u_out, u_out});
    flow->setProfile("T", locs, std::vector<double>{T_burner, 0.5 * (T_burner + Tad), Tad, Tad});
    for (size_t k = 0; k < nsp; ++k) {
      flow->setProfile(gas->speciesName(k), locs,
                       std::vector<double>{yin[k], 0.5 * (yin[k] + yout[k]), yout[k], yout[k]});
    }
    flow->setRefineCriteria(3.0, 0.1, 0.2, 0.05);

    // Solve without energy first to establish species/velocity profiles, then enable energy equation.
    flow->setEnergyEnabled(false);
    flame.solve(0, false);
    flow->setEnergyEnabled(true);
    flame.solve(0, true);

    const auto& xg = flow->grid();
    auto Tg = flow->values("T");
    const size_t np = xg.size();
    if (n_pts) *n_pts = (int)np;

    const size_t ncopy = (max_pts > 0) ? std::min(np, (size_t)max_pts) : 0;
    std::vector<std::vector<double>> Yg;
    if (Y_out_flat || hrr_out) {
      Yg.resize(nsp);
      for (size_t k = 0; k < nsp; ++k) Yg[k] = flow->values(gas->speciesName(k));
    }
    std::vector<double> ypt(nsp);
    auto kin = sol->kinetics();
    for (size_t j = 0; j < ncopy; ++j) {
      if (z_out) z_out[j] = xg[j];
      if (T_out) T_out[j] = Tg[j];
      if (Y_out_flat || hrr_out) {
        for (size_t k = 0; k < nsp; ++k) {
          ypt[k] = Yg[k][j];
          if (Y_out_flat) Y_out_flat[j * nsp + k] = ypt[k];
        }
        if (hrr_out) {
          gas->setState_TPY(Tg[j], p, ypt.data());
          hrr_out[j] = compute_hrr(*gas, *kin, nsp);
        }
      }
    }
    return 0;
  });
}

// 1D axisymmetric counterflow diffusion flame (fuel Inlet1D + axisymmetric Flow1D + oxidizer Inlet1D + Sim1D).
// Inputs: p [Pa], width [m], T_fuel [K], mdot_fuel [kg/(m^2*s)], Y_fuel[nsp], T_ox [K], mdot_ox [kg/(m^2*s)], Y_ox[nsp].
// Outputs: *n_pts, z_out [m], T_out [K], *strain_max_out = max_j |du/dz| [1/s], *T_max_out [K], Y_out_flat [j*nsp + k].
int omp_ct_counterflow_flame(int h, double p, double width, double T_fuel, double mdot_fuel, const double* Y_fuel,
                             double T_ox, double mdot_ox, const double* Y_ox, int max_pts, int* n_pts, double* z_out,
                             double* T_out, double* strain_max_out, double* T_max_out, double* Y_out_flat, char* err,
                             int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    if (width <= 0.0 || mdot_fuel <= 0.0 || mdot_ox <= 0.0) {
      throw CanteraError("omp_ct_counterflow_flame", "width, mdot_fuel, and mdot_ox must be > 0");
    }
    ensure_cantera_init();

    shared_ptr<Solution> sol;
    {
      std::lock_guard<std::mutex> lk(g_mu);
      sol = create_solution(g->file, g->phase, "mixture-averaged");
    }
    auto gas = sol->thermo();
    const size_t nsp = gas->nSpecies();
    std::vector<double> xf(nsp), xo(nsp), yf(nsp), yo(nsp), yeq(nsp);

    gas->setState_TPY(T_fuel, p, Y_fuel);
    gas->getMoleFractions(xf.data());
    gas->getMassFractions(yf.data());
    const double rho_f = gas->density();

    gas->setState_TPY(T_ox, p, Y_ox);
    gas->getMoleFractions(xo.data());
    gas->getMassFractions(yo.data());
    const double rho_o = gas->density();

    // Estimate flame-sheet composition and temperature from an equilibrated 50/50 mixture.
    for (size_t k = 0; k < nsp; ++k) yeq[k] = 0.5 * (yf[k] + yo[k]);
    gas->setState_TPY(0.5 * (T_fuel + T_ox), p, yeq.data());
    try {
      gas->equilibrate("HP");
    } catch (...) {
    }
    gas->getMassFractions(yeq.data());
    double T_sheet = gas->temperature();
    const double T_floor = std::max(T_fuel, T_ox) + 1000.0;
    if (T_sheet < T_floor) T_sheet = T_floor;

    gas->setState_TPY(T_fuel, p, Y_fuel);

    std::unique_lock<std::mutex> create_lock(g_mu);
    auto flow = newDomain<Flow1D>("gas-flow", sol, "flow");
    flow->setAxisymmetricFlow();
    flow->setPressure(p);
    const int nz = 6;
    std::vector<double> z0(nz);
    for (int i = 0; i < nz; ++i) z0[i] = width * i / (nz - 1);
    flow->setupGrid(nz, z0.data());
    flow->setSteadyTolerances(1e-5, 1e-11);

    auto fuel_in = newDomain<Inlet1D>("inlet", sol, "fuel_inlet");
    fuel_in->setMoleFractions(xf.data());
    fuel_in->setMdot(mdot_fuel);
    fuel_in->setTemperature(T_fuel);

    auto ox_in = newDomain<Inlet1D>("inlet", sol, "oxidizer_inlet");
    ox_in->setMoleFractions(xo.data());
    ox_in->setMdot(mdot_ox);
    ox_in->setTemperature(T_ox);

    std::vector<shared_ptr<Domain1D>> domains{fuel_in, flow, ox_in};
    Sim1D flame(domains);
    create_lock.unlock();

    // Momentum-flux balance estimates the stagnation plane position z_s in [0.2, 0.8].
    const double u_f = mdot_fuel / rho_f;
    const double u_o = mdot_ox / rho_o;
    const double mom_f = std::sqrt(mdot_fuel * u_f);
    const double mom_o = std::sqrt(mdot_ox * u_o);
    double z_s = (mom_f + mom_o > 0.0) ? (mom_f / (mom_f + mom_o)) : 0.5;
    z_s = std::max(0.2, std::min(0.8, z_s));
    const double z_l = std::max(0.05, z_s - 0.1);
    const double z_r = std::min(0.95, z_s + 0.1);

    std::vector<double> locs{0.0, z_l, z_r, 1.0};
    flow->setProfile("velocity", locs, std::vector<double>{u_f, 0.25 * u_f, -0.25 * u_o, -u_o});
    flow->setProfile("T", locs, std::vector<double>{T_fuel, T_sheet, T_sheet, T_ox});
    for (size_t k = 0; k < nsp; ++k) {
      flow->setProfile(gas->speciesName(k), locs, std::vector<double>{yf[k], yeq[k], yeq[k], yo[k]});
    }
    flow->setRefineCriteria(3.0, 0.1, 0.2, 0.05);

    flow->setEnergyEnabled(false);
    flame.solve(0, false);
    flow->setEnergyEnabled(true);
    flame.solve(0, true);

    const auto& xg = flow->grid();
    auto Tg = flow->values("T");
    auto ug = flow->values("velocity");
    const size_t np = xg.size();
    if (n_pts) *n_pts = (int)np;

    double T_max = 0.0;
    for (size_t j = 0; j < np; ++j) T_max = std::max(T_max, Tg[j]);
    if (T_max_out) *T_max_out = T_max;

    // Axial strain rate a(z) = |du/dz| [1/s] (matches Cantera CounterflowDiffusionFlame.strain_rate('max')).
    double a_max = 0.0;
    if (np >= 2) {
      for (size_t j = 0; j < np; ++j) {
        double dudz = 0.0;
        if (j == 0) {
          dudz = (ug[1] - ug[0]) / (xg[1] - xg[0]);
        } else if (j + 1 == np) {
          dudz = (ug[np - 1] - ug[np - 2]) / (xg[np - 1] - xg[np - 2]);
        } else {
          dudz = (ug[j + 1] - ug[j - 1]) / (xg[j + 1] - xg[j - 1]);
        }
        a_max = std::max(a_max, std::abs(dudz));
      }
    }
    if (strain_max_out) *strain_max_out = a_max;

    const size_t ncopy = (max_pts > 0) ? std::min(np, (size_t)max_pts) : 0;
    std::vector<std::vector<double>> Yg;
    if (Y_out_flat) {
      Yg.resize(nsp);
      for (size_t k = 0; k < nsp; ++k) Yg[k] = flow->values(gas->speciesName(k));
    }
    for (size_t j = 0; j < ncopy; ++j) {
      if (z_out) z_out[j] = xg[j];
      if (T_out) T_out[j] = Tg[j];
      if (Y_out_flat) {
        for (size_t k = 0; k < nsp; ++k) Y_out_flat[j * nsp + k] = Yg[k][j];
      }
    }
    return 0;
  });
}

// Constant-volume adiabatic shock-tube simulation behind reflected shock state (T5 [K], p5 [Pa], Y[nsp]).
// Integrates IdealGasReactor from 0 to t_end [s] using adaptive CVODES steps to capture peak dT/dt
// ignition delay (*tau_ign, or -1.0 if no ignition > 200 K occurs) while sampling T_out, p_out, and
// Y_out_flat at n_out points t_grid[0..n_out-1] (or uniform [0, t_end] if t_grid == nullptr).
int omp_ct_shock_tube(int h, double T5, double p5, const double* Y, double t_end, int n_out, const double* t_grid,
                      double* T_out, double* p_out, double* Y_out_flat, double* tau_ign, char* err, int errlen) {
  CtGas* g = get(h);
  if (!g) return bad_handle(err, errlen);
  return guarded(err, errlen, [&]() -> int {
    if (t_end <= 0.0) throw CanteraError("omp_ct_shock_tube", "t_end must be > 0");
    ensure_reactor(*g);
    g->uv_valid = false;
    g->uv_rtol = -1.0;
    g->uv_atol = -1.0;
    auto reactor = g->reactor;
    auto net = g->net;
    auto th = reactor->phase()->thermo();
    const size_t nsp = g->n;

    th->setState_TPY(T5, p5, Y);
    reactor->syncState();
    net->setTolerances(1e-9, 1e-15);
    net->setInitialTime(0.0);

    std::vector<double> times;
    if (n_out > 0) {
      times.resize((size_t)n_out);
      if (t_grid) {
        for (int i = 0; i < n_out; ++i) times[(size_t)i] = t_grid[i];
      } else {
        for (int i = 0; i < n_out; ++i) {
          times[(size_t)i] = (n_out == 1) ? t_end : (t_end * i / (n_out - 1));
        }
      }
    }

    double t_prev = 0.0;
    double T_prev = reactor->temperature();
    double p_prev = th->pressure();
    std::vector<double> Y_prev(nsp), Y_now(nsp);
    th->getMassFractions(Y_prev.data());

    double max_dTdt = 0.0;
    double t_peak = -1.0;
    double T_max_seen = T_prev;
    size_t next_out = 0;

    auto emit_sample = [&](size_t idx, double alpha, double T_now, double p_now) {
      if (T_out) T_out[idx] = T_prev + alpha * (T_now - T_prev);
      if (p_out) p_out[idx] = p_prev + alpha * (p_now - p_prev);
      if (Y_out_flat) {
        for (size_t k = 0; k < nsp; ++k) {
          Y_out_flat[idx * nsp + k] = Y_prev[k] + alpha * (Y_now[k] - Y_prev[k]);
        }
      }
    };

    // Emit any sample at t <= 0 immediately.
    while (next_out < times.size() && times[next_out] <= 0.0) {
      Y_now = Y_prev;
      emit_sample(next_out, 0.0, T_prev, p_prev);
      ++next_out;
    }

    for (long it = 0; it < 500000 && t_prev < t_end; ++it) {
      double t_now = net->step();
      double T_now = reactor->temperature();
      double p_now = th->pressure();
      th->getMassFractions(Y_now.data());

      if (t_now <= t_end && t_now > t_prev) {
        double rate = (T_now - T_prev) / (t_now - t_prev);
        if (rate > max_dTdt) {
          max_dTdt = rate;
          t_peak = 0.5 * (t_prev + t_now);
        }
        T_max_seen = std::max(T_max_seen, T_now);
      }

      while (next_out < times.size() && times[next_out] <= t_now) {
        double dt_step = t_now - t_prev;
        double alpha = dt_step > 0.0 ? std::max(0.0, std::min(1.0, (times[next_out] - t_prev) / dt_step)) : 1.0;
        emit_sample(next_out, alpha, T_now, p_now);
        ++next_out;
      }

      t_prev = t_now;
      T_prev = T_now;
      p_prev = p_now;
      Y_prev.swap(Y_now);
      if (t_now >= t_end) break;
    }

    // Fill any remaining samples beyond t_end with the final state.
    while (next_out < times.size()) {
      Y_now = Y_prev;
      emit_sample(next_out, 0.0, T_prev, p_prev);
      ++next_out;
    }

    if (tau_ign) *tau_ign = (T_max_seen - T5 > 200.0 && t_peak >= 0.0) ? t_peak : -1.0;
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
int omp_ct_reactor_step(int, int, double*, double, double*, double, double, double, double, double, double*, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_rxn_path(int, double, double, const double*, const char*, int, int*, int*, double*, int*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_pure_state(int, const char*, double, double, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_pure_crit(int, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_nrxn(int) { return 0; }
int omp_ct_rxn_equation(int, int, char*, int) { return -1; }
int omp_ct_rop(int, double, double, const double*, double*, double*, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_sensitivity(int, int, double, double, const double*, double, int, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_psr_steady(int, double, double, const double*, double, double, double, double*, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_burner_flame(int, double, double, const double*, double, double, int, int*, double*, double*, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_counterflow_flame(int, double, double, double, double, const double*, double, double, const double*, int, int*, double*, double*, double*, double*, double*, char* err, int errlen) { return nope(err, errlen); }
int omp_ct_shock_tube(int, double, double, const double*, double, int, const double*, double*, double*, double*, double*, char* err, int errlen) { return nope(err, errlen); }
}

#endif
