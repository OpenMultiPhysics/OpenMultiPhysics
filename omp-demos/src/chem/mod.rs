//! Chemical kinetics, reactors, flames, and thermodynamic/transport property example models.

crate::demo_group! {
    chem_flame_temperature: "0D", "Equilibrium", "Adiabatic flame temperature and equilibrium composition (CH4-air)", "", Simple;
    chem_air_dissociation: "0D", "Equilibrium", "Dissociation of air at high temperature", "", Simple;
    chem_composition_forms_methane_air_equilibrium: "0D", "Equilibrium", "Composition forms of methane-air equilibrium - fuel-air, mole and mass fractions, burned products and flame temperature", "";
    chem_thermo_properties: "0D", "Thermodynamic properties", "Thermodynamic properties of air - frozen and equilibrium", "", Simple;
    chem_air_mechanism_properties_equilibrium_transport: "0D", "Thermodynamic properties", "Air mechanism (air.yaml) - properties, equilibrium dissociation and transport against perfect-gas theory", "";
    chem_composition_forms_h2_air_properties_transport: "0D", "Thermodynamic properties", "Composition forms of a stoichiometric H2-air mixture - properties and transport (fuel-air, mole and mass fractions, burned)", "";
    chem_transport_air: "0D", "Transport properties", "Transport properties of air versus temperature", "", Simple;
    chem_ignition_arrhenius: "0D", "Ignition", "Ignition delay versus temperature (Arrhenius plot)", "", Simple;
    chem_ignition_cp_flame_speed_sweeps: "0D", "Ignition", "Ignition delay at constant pressure and volume, and methane flame speed versus temperature and pressure", "";
    chem_composition_forms_h2_ignition_flame: "0D", "Ignition", "Hydrogen-air ignition delay and flame speed from mole and mass fractions, and a counterflow flame (air oxidizer)", "";
    chem_diesel_surrogate_ignition_and_equilibrium: "0D", "Ignition", "Diesel surrogate n-dodecane - ignition delay with an NTC region and adiabatic flame temperature", "";
    chem_flame_speed: "0D", "Flames", "Laminar flame speed versus equivalence ratio", "", Simple;
    chem_reactor_h2: "0D", "Reactors", "Constant-pressure reactor - hydrogen-air auto-ignition", "", Simple;
    chem_reactor_equilibrium_uv_shock_tube: "0D", "Reactors", "Hydrogen explosion - constant-volume and shock-tube reactors against UV equilibrium over a pressure sweep", "";
    chem_reactor_cooled_shell: "0D", "Reactors", "Hydrogen-air reactor with a heat-sink shell - wall heat through the heat interface (Cantera)", "";
    chem_reactor_composition_forms_cases: "0D", "Reactors", "Hydrogen-air reactor initial composition - mole fractions, mass fractions, burned products and air (cases)", "";
    chem_g6_psr_and_flames: "0D", "Reactors", "Cantera steady PSR, kinetics diagnostics and 1D flames", "", Advanced;
    pharma_bioreactor_mixing_cht: "0D+3D", "Reactors", "3D baffled pharmaceutical bioreactor - Rushton CFD mixing, tracers and jacket CHT", "";
}
