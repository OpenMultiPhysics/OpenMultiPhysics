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
#include <cstring>
#include <mutex>
#include <string>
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
};

std::mutex g_mu;
std::vector<std::unique_ptr<CtGas>> g_gases;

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
    rw.reactor->setInitialVolume(1.0);
    if (mode == 1) {
      th->setState_TPY(*T, p_or_rho, Y);
    } else {
      th->setMassFractions(Y);
      th->setTemperature(*T);
      th->setDensity(p_or_rho);
    }
    rw.reactor->syncState();
    const double e0 = mode == 1 ? th->enthalpy_mass() : th->intEnergy_mass();
    auto tr = rw.reservoir->phase()->thermo();
    tr->setTemperature(T_wall);
    rw.reservoir->syncState();
    rw.wall->setHeatTransferCoeff(ua > 0.0 ? ua : 0.0);
    rw.net->setTolerances(rtol > 0 ? rtol : 1e-9, atol > 0 ? atol : 1e-15);
    rw.net->setInitialTime(0.0);
    rw.net->advance(dt);
    *T = rw.reactor->temperature();
    th->getMassFractions(Y);
    *p_out = th->pressure();
    *rho_out = th->density();
    *de = (mode == 1 ? th->enthalpy_mass() : th->intEnergy_mass()) - e0;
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
}

#endif
