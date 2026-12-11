"""First-principles model of the staged-separation membrane reactor (SSMR), its integrator,
and a generator of training and test trajectories.

Model
-----
Ethanol steam reforming in a two-stage membrane reactor, Section 3 of

    M. Arcila-Osorio, F. Destro, C. Ocampo-Martinez, J. Llorca, R. D. Braatz,
    "A benchmark simulator for advanced control of ethanol steam reforming",
    Renewable Energy 256 (2026) 124743.

The authors published the model with MATLAB code (github.com/arcmateo/SSMR_Benchmark, MIT
licence). This file is a port of the validated CasADi implementation of the repository
(ssmr/model.py); equations and state layout are unchanged.

Stage 1 (reforming, length L1) and stage 2 (membrane separation, length L2) are plug-flow
reactors. Their PDEs, Eqs. (2a), (6a), (8) and (10a) of the paper, are discretised in space
with the first-order upwind scheme of Eq. (11) on `n` nodes per stage (method of lines):

    dC_j/dt = sum_i nu_ji r_i - ( v C_j - v_up C_j,up ) / dz                       stage 1
    dT/dt   = ( U a (T_a - T) - sum_i dH_i r_i - rho_cp v (T - T_up) / dz ) / rho_cv
    dC_j/dt = - ( v C_j - v_up C_j,up ) / dz  - [j = H2] F_perm / (A dz)            stage 2
    dT/dt   = ( U a (T_a - T) - rho_cp v (T - T_up) / dz - F_perm / (A dz) u_H2 ) / rho_cv

with the gas velocity v = R T F_total / (P A) (Eq. 3). The total molar flow F_total changes
along stage 1 with the moles produced by the reactions and along stage 2 with the permeated
hydrogen. rho_cp = sum_j Cp_j C_j and rho_cv = sum_j (Cp_j - R) C_j; u_H2 = (Cp_H2 - R) T is
the molar internal energy of hydrogen. The furnace temperature equals the inlet temperature,
T_a = T_in.

State (2 * 8 * n values), the layout of the authors' MATLAB simulator:

    x = [ C_1 .. C_7, T  of stage 1 ,  C_1 .. C_7, T  of stage 2 ]

each entry a block of n node values along the axis (node k at z = k dz, k = 1 .. n). Units:
concentrations in mol/m3, temperature in K, time in min.

    inputs      u = [F_EtOH, F_H2O]                   mol/min   (manipulated feed flows)
    parameters  d = [T_in, P_in, k_scale, Pe_scale]   K, bar, -, -

k_scale multiplies all kinetic constants (catalyst activity) and Pe_scale the membrane
permeability (membrane fouling factor, "Pe" in the study); both are 1 for the nominal reactor.

Paper or MATLAB conventions
---------------------------
The paper (Table A.1) and the authors' MATLAB code differ in three details:

    quantity                                    paper (default)   MATLAB code
    gas constant R / J/(mol K)                  8.314             8.31432
    reference temperature T_ref / K             773.0             773.15
    spacing in the stage-2 temperature gradient dz2               dz1

The default follows the paper; the existing training data were generated with it.
`matlab_reference_parameters()` reproduces the MATLAB code; the tests use it to compare with
the authors' steady-state profiles (reference_data/). The difference between the two versions
is below 0.1 % in the permeate hydrogen flow.

Classes
-------
    ReactorParameters        constants of Table A.1 (frozen dataclass)
    PhysicalModel            CasADi right-hand side, outputs, steady state
    PlantIntegrator          CVODES integrator over one sampling interval
    GeneratorSettings        settings of the data generator
    TrainingDataGenerator    random excitation signals and simulated trajectories
"""

import json
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import casadi as ca
import numpy as np


# =========================================================================== constants

SPECIES = ("C2H5OH", "H2O", "CH4", "H2", "CO", "CO2", "CH3CHO")
FIELD_NAMES = SPECIES + ("T",)                  # the 8 profiles of each stage
N_SPECIES = len(SPECIES)
N_FIELDS = len(FIELD_NAMES)
INDEX_H2O, INDEX_H2 = 1, 3
INDEX_TEMPERATURE = 7                           # position of T among the 8 fields

# Signals of a trajectory, one value per sampling interval:
# the two manipulated inputs, the two operating conditions, the two degradation factors.
SIGNAL_NAMES = ("F_EtOH", "F_H2O", "T_in", "P_in", "k_scale", "Pe_scale")
SIGNAL_UNITS = ("mol/min", "mol/min", "K", "bar", "-", "-")

# Stoichiometric matrix nu[j, i] of species j in reaction i, Eqs. (1a)-(1d):
#   a: C2H5OH -> CH3CHO + H2              (dehydrogenation)
#   b: C2H5OH -> CH4 + CO + H2            (decomposition)
#   c: CO + H2O <-> CO2 + H2              (water-gas shift)
#   d: CH3CHO + 3 H2O -> 2 CO2 + 5 H2     (acetaldehyde steam reforming)
STOICHIOMETRY = np.array([
    [-1, -1, 0, 0],     # C2H5OH
    [0, 0, -1, -3],     # H2O
    [0, 1, 0, 0],       # CH4
    [1, 1, 1, 5],       # H2
    [0, 1, -1, 0],      # CO
    [0, 0, 1, 2],       # CO2
    [1, 0, 0, -1],      # CH3CHO
], dtype=float)

# Change of the total number of moles per reaction (column sums): reactions a, b and d
# produce moles, so the gas expands and accelerates along stage 1.
MOLES_CHANGE_PER_REACTION = STOICHIOMETRY.sum(axis=0)

# Molar heat capacities Cp_j(T) = sum_m c[j, m] T^m in J/(mol K), from the authors' code
HEAT_CAPACITY_COEFFICIENTS = np.array([
    [1.7690e1, 1.4953e-1, 8.9481e-5, -1.9738e-7, 8.3175e-11],    # C2H5OH
    [3.4047e1, -9.6506e-3, 3.2998e-5, -2.0447e-8, 4.3023e-12],   # H2O
    [3.8387e1, -7.3663e-2, 2.9098e-4, -2.6384e-7, 8.0067e-11],   # CH4
    [1.7639e1, 6.7005e-2, -1.3148e-4, 1.0588e-7, -2.9180e-11],   # H2
    [2.9006e1, 2.4923e-3, -1.8644e-5, 4.7989e-8, -2.8726e-11],   # CO
    [1.9022e1, 7.9629e-2, -7.3706e-5, 3.7457e-8, -8.1330e-12],   # CO2
    [2.4528e1, 7.6013e-2, 1.3625e-4, -1.9994e-7, 7.5955e-11],    # CH3CHO
])


@dataclass(frozen=True)
class ReactorParameters:
    """Constants of the reactor, Table A.1 and Section 2 of the paper (units: mol, m, min, K, J, Pa)."""

    gas_constant: float = 8.314                                # R, J/(mol K)
    reference_temperature: float = 773.0                       # T_ref of the Arrhenius terms, K
    activation_energies: tuple = (7.0e4, 1.3e5, 7.0e4, 9.8e4)  # Ea of reactions a-d, J/mol
    adsorption_alpha: float = 7.96                             # alpha_a of rate r_a, -
    adsorption_beta: float = 5.82                              # beta_a of rate r_a, 1/bar
    rate_constants: tuple = (2.1e4, 2.0e3, 1.9e4, 2.0e5)       # k_inf of reactions a-d, mol/(m3 min bar^n)
    reaction_enthalpies: tuple = (64600.0, 49875.0, -41166.0, 109136.0)   # standard dH0, J/mol
    heat_transfer_coefficient: float = 1500.0                  # U, J/(m2 min K)
    cross_section: float = 3.8013e-4                           # A, m2
    heat_transfer_area_per_volume: float = 181.82              # a, m2/m3
    permeability_prefactor: float = 4.32e-7                    # Pe0, mol/(min m Pa^0.5)
    permeation_activation_energy: float = 8.8e3                # Eam, J/mol
    membrane_thickness: float = 3.0e-5                         # delta, m
    membrane_area: float = 7.581e-4                            # alpha_m, m2
    length_stage_1: float = 0.154                              # L1, m (reforming)
    length_stage_2: float = 0.076                              # L2, m (separation)
    permeate_pressure: float = 101325.0                        # Pa, permeate side open to the atmosphere
    water_gas_shift_constants: tuple = (4577.8, 4.33)          # k_WGS = exp(c0 / T - c1), Eq. (5e)

    # Eq. (7): False uses the standard enthalpies dH0 (as the authors' code), True adds the
    # heat-capacity correction sum_j nu_ji Cp_j (T - 298 K).
    temperature_dependent_enthalpies: bool = False

    # MATLAB code: the stage-2 temperature gradient is divided by dz1 instead of dz2
    stage_2_gradient_uses_stage_1_spacing: bool = False


@dataclass(frozen=True)
class OperatingMode:
    """Normal operating conditions of Table 2 and the steady-state permeate flow of the MATLAB simulator."""

    F_EtOH: float                      # mol/min
    F_H2O: float                       # mol/min
    T_in: float                        # K
    P_in: float                        # bar
    reference_permeate_H2: float       # mol/min


OPERATING_MODES = {
    1: OperatingMode(0.0021, 0.0099, 773.15, 4.0, 2.27354e-4),
    2: OperatingMode(0.0018, 0.0108, 823.15, 6.0, 2.76379e-4),
    3: OperatingMode(0.0024, 0.0088, 873.15, 8.0, 5.81357e-4),
}


# =========================================================================== model

class PhysicalModel:
    """Method-of-lines model of the SSMR on `n_nodes_per_stage` nodes per stage.

    Attributes
        rhs              CasADi Function (x, u, d) -> dx/dt, units per min
        outputs          CasADi Function (x, u, d) -> F_H2_permeate, F_retentate, Q_waste, Q_H2, T_out
        total_flows      CasADi Function (x, u, d) -> total molar flow at the 2 n nodes, mol/min
                         (the algebraic variables of the DAE formulation, see dae())
        n_states         2 * 8 * n_nodes_per_stage
        axial_position   position of the 2 n nodes along the reactor, m
    """

    def __init__(self, n_nodes_per_stage=50, parameters=ReactorParameters()):
        self.n_nodes_per_stage = n = n_nodes_per_stage
        self.parameters = parameters
        self.n_states = 2 * N_FIELDS * n

        # node k (k = 1 .. n) of a stage sits at the downstream end of its cell, z = k dz
        self.node_spacing_stage_1 = parameters.length_stage_1 / n
        self.node_spacing_stage_2 = parameters.length_stage_2 / n
        self.axial_position = np.concatenate([
            np.arange(1, n + 1) * self.node_spacing_stage_1,
            parameters.length_stage_1 + np.arange(1, n + 1) * self.node_spacing_stage_2,
        ])

        # The equations are built once as symbolic CasADi expressions; rhs and outputs are then
        # fast compiled functions, and the integrator and later MHE / MPC differentiate them.
        state = ca.SX.sym("x", self.n_states)
        inputs = ca.SX.sym("u", 2)
        model_parameters = ca.SX.sym("d", 4)
        state_derivative, outputs, total_flows, _ = self._equations(state, inputs, model_parameters)

        self.rhs = ca.Function("rhs", [state, inputs, model_parameters], [state_derivative],
                               ["x", "u", "d"], ["xdot"])
        self.outputs = ca.Function("outputs", [state, inputs, model_parameters], list(outputs.values()),
                                   ["x", "u", "d"], list(outputs))

        self.total_flows = ca.Function("total_flows", [state, inputs, model_parameters], [ca.vertcat(*total_flows)],
                                       ["x", "u", "d"], ["F"])

        # the symbols are kept for the integrator, which needs the ODE as an expression
        self.symbols = {"x": state, "u": inputs, "d": model_parameters, "xdot": state_derivative}

    def dae(self):
        """The model as a semi-explicit DAE with the total molar flows as algebraic variables.

        The ODE form computes the total molar flow at node k as a running sum over all cells
        upstream (Eq. 3), so every node depends on all nodes upstream and the Jacobian is half
        full (~ n^2 nonzeros). Here the flow at every node is an algebraic variable F_k with

            0 = F_k - ( F_(k-1) + A dz sum_i dnu_i r_i(node k) )      stage 1, F_0 = F_EtOH + F_H2O
            0 = F_k - ( F_(k-1) - F_perm(node k) )                     stage 2, F_0 = stage-1 outlet flow

        and the balances of node k use F_k: every node couples only to its upstream neighbour, the
        Jacobian is banded (~ n nonzeros). The equations are those of the ODE form (the same code,
        _equations); its solution is identical up to the integrator tolerances.

        Returns a dict for casadi.integrator("...", "idas", dae):
            x (16 n), z (2 n) [F of stage 1, F of stage 2], p (6) = [u, d], ode, alg
        Consistent algebraic values for a state: total_flows(x, u, d)."""
        state, inputs, model_parameters = ca.SX.sym("x", self.n_states), ca.SX.sym("u", 2), ca.SX.sym("d", 4)
        flows = ca.SX.sym("F", 2 * self.n_nodes_per_stage)
        state_derivative, _, _, residuals = self._equations(state, inputs, model_parameters, flows)
        return {"x": state, "z": flows, "p": ca.vertcat(inputs, model_parameters),
                "ode": state_derivative, "alg": ca.vertcat(*residuals)}

    # ----------------------------------------------------------------- state layout

    def state_slice(self, stage, field_index):
        """Entries of field `field_index` (0..6 species, 7 temperature) of stage 1 or 2 in the state."""
        start = ((stage - 1) * N_FIELDS + field_index) * self.n_nodes_per_stage
        return slice(start, start + self.n_nodes_per_stage)

    def to_fields(self, state):
        """State(s) (..., n_states) -> profiles (..., 8, 2 n) along the whole reactor.

        The state is ordered (stage, field, node); the profiles are ordered (field, stage and
        node), i.e. stage 2 continues stage 1 along the axis."""
        state = np.asarray(state)
        n, lead = self.n_nodes_per_stage, state.shape[:-1]
        by_stage = state.reshape(*lead, 2, N_FIELDS, n)             # (..., stage, field, node)
        return by_stage.swapaxes(-3, -2).reshape(*lead, N_FIELDS, 2 * n)


    @staticmethod
    def parameter_vector(T_in, P_in, k_scale=1.0, Pe_scale=1.0):
        """d = [T_in (K), P_in (bar), k_scale, Pe_scale]."""
        return np.array([T_in, P_in, k_scale, Pe_scale], dtype=float)

    # ----------------------------------------------------------------- equations

    def _heat_capacities(self, temperature):
        """Cp_j(T) of the 7 species, J/(mol K)."""
        return [sum(HEAT_CAPACITY_COEFFICIENTS[j, m] * temperature ** m for m in range(5))
                for j in range(N_SPECIES)]

    def _permeate_flow(self, hydrogen_concentration, temperature, Pe_scale):
        """Hydrogen flow through the membrane of one stage-2 cell, mol/min, Sieverts' law, Eq. (9):

            F_perm = Pe / delta * area * ( sqrt(p_H2) - sqrt(p_permeate) ),   Pe = Pe_scale Pe0 exp(-Eam / (R T))

        The fouling factor Pe_scale multiplies the permeability. The hydrogen pressure has a small
        floor so that d sqrt(p)/dp stays finite at p = 0; there is no back-permeation from the
        permeate side (the flow is clipped at zero, as in the authors' code). Used by the
        equations and by the sensors, so both use exactly the same expression.
        """
        p = self.parameters
        R = p.gas_constant
        permeability = Pe_scale * p.permeability_prefactor * ca.exp(-p.permeation_activation_energy / (R * temperature))
        hydrogen_pressure = ca.fmax(hydrogen_concentration * R * temperature, 1e-6)          # Pa
        membrane_area_per_node = p.membrane_area / self.n_nodes_per_stage
        return ca.fmax(permeability / p.membrane_thickness * membrane_area_per_node
                       * (ca.sqrt(hydrogen_pressure) - np.sqrt(p.permeate_pressure)), 0.0)

    def outlet_sensors(self, symbol_type="SX"):
        """CasADi Function h(x, Pe_scale) of the 9 outlet sensors of the study:

            [ T_out, F_H2_permeate, C_C2H5OH,out .. C_CH3CHO,out ]       K, mol/min, mol/m3

        T_out and the concentrations at the last node of stage 2; F_H2_permeate is the total
        hydrogen flow through the membrane (sum over the stage-2 cells, `_permeate_flow`), so the
        fouling factor enters the measurement directly. Depends only on the state and Pe_scale.
        """
        symbol = getattr(ca, symbol_type)
        state, Pe_scale = symbol.sym("x", self.n_states), symbol.sym("Pe_scale")
        last = self.n_nodes_per_stage - 1
        hydrogen = state[self.state_slice(2, INDEX_H2)]
        temperature = state[self.state_slice(2, INDEX_TEMPERATURE)]

        permeate = 0
        for k in range(self.n_nodes_per_stage):
            permeate = permeate + self._permeate_flow(hydrogen[k], temperature[k], Pe_scale)

        outlet_concentrations = [state[self.state_slice(2, j)][last] for j in range(N_SPECIES)]
        measurements = ca.vertcat(temperature[last], permeate, *outlet_concentrations)
        return ca.Function("outlet_sensors", [state, Pe_scale], [measurements], ["x", "Pe_scale"], ["y"])

    def _equations(self, state, inputs, model_parameters, flows=None):
        """Right-hand side dx/dt, the outputs, the total molar flows at the nodes and the
        algebraic residuals, as CasADi expressions.

        Both stages are swept node by node in flow direction. The upwind scheme needs, at
        every node, the values of the node just upstream ("upstream_*"); for the first node
        of stage 1 these are the feed, for the first node of stage 2 the outlet of stage 1.

        flows None: the total molar flow is the running sum along the axis (ODE form, no
        residuals). flows (2 n symbols): node k uses flows[k] as its total molar flow, and the
        residuals flows[k] - (running sum from flows[k - 1]) are returned (DAE form, see dae()).
        """
        p, n = self.parameters, self.n_nodes_per_stage
        R, A = p.gas_constant, p.cross_section
        T_in, P_bar, k_scale, Pe_scale = (model_parameters[i] for i in range(4))
        P = P_bar * 1e5                                  # Pa
        furnace_temperature = T_in                       # T_a = T_in (authors' code)
        state_derivative = [None] * self.n_states
        node_flows, residuals = [], []

        # ------------------------------------------------------------- inlet, Eq. (4)
        # ethanol and steam enter as an ideal gas at T_in and P; all other species are absent
        feed_flows = [inputs[0], inputs[1]] + [0.0] * (N_SPECIES - 2)
        total_feed_flow = inputs[0] + inputs[1]
        upstream_concentrations = [feed_flows[j] / total_feed_flow * P / (R * T_in) for j in range(N_SPECIES)]
        upstream_velocity = R * T_in / (P * A) * total_feed_flow
        upstream_temperature = T_in

        # ------------------------------------------------------------- stage 1: reforming
        # Eqs. (2a), (3), (5), (6a), (7)
        dz = self.node_spacing_stage_1
        total_flow = total_feed_flow

        for k in range(n):
            C = [state[self.state_slice(1, j)][k] for j in range(N_SPECIES)]
            T = state[self.state_slice(1, INDEX_TEMPERATURE)][k]

            # reaction rates, Eqs. (5a)-(5e); the kinetics use partial pressures in bar
            pp = [C[j] * R * T / 1e5 for j in range(N_SPECIES)]
            rate_constants = [k_scale * p.rate_constants[i]
                              * ca.exp(-p.activation_energies[i] / R * (1 / T - 1 / p.reference_temperature))
                              for i in range(4)]
            k_wgs = ca.exp(p.water_gas_shift_constants[0] / T - p.water_gas_shift_constants[1])
            rates = [
                rate_constants[0] * pp[0] / (p.adsorption_alpha + p.adsorption_beta * (P_bar - 1)),  # a
                rate_constants[1] * pp[0],                                                           # b
                rate_constants[2] * (pp[4] * pp[1] - pp[5] * pp[3] / k_wgs),                         # c (reversible)
                rate_constants[3] * pp[6] * pp[1] ** 3,                                              # d
            ]

            # Eq. (3): the total molar flow at node k is the feed plus all moles produced in the
            # cells up to and including node k (a running sum along the axis). From it and the
            # local temperature follows the gas velocity of the ideal gas.
            total_flow = total_flow + A * dz * sum(MOLES_CHANGE_PER_REACTION[i] * rates[i] for i in range(4))
            node_flows.append(total_flow)
            if flows is not None:                        # DAE form: the node's own flow variable
                residuals.append(flows[k] - total_flow)
                total_flow = flows[k]
            velocity = R * T / (P * A) * total_flow

            # species balances: production by the reactions minus the upwind difference of the
            # convective flux v C between this node and the one upstream
            for j in range(N_SPECIES):
                production = sum(STOICHIOMETRY[j, i] * rates[i] for i in range(4) if STOICHIOMETRY[j, i] != 0)
                convection = (velocity * C[j] - upstream_velocity * upstream_concentrations[j]) / dz
                state_derivative[self.state_slice(1, j).start + k] = production - convection

            # energy balance: heat from the furnace, reaction heat, convection of enthalpy
            Cp = self._heat_capacities(T)
            enthalpies = list(p.reaction_enthalpies)
            if p.temperature_dependent_enthalpies:                                      # Eq. (7)
                for i in range(4):
                    heat_capacity_change = sum(STOICHIOMETRY[j, i] * Cp[j] for j in range(N_SPECIES))
                    enthalpies[i] = enthalpies[i] + heat_capacity_change * (T - 298.0)
            rho_cp = sum(Cp[j] * C[j] for j in range(N_SPECIES))
            rho_cv = sum((Cp[j] - R) * C[j] for j in range(N_SPECIES))
            heating = p.heat_transfer_coefficient * p.heat_transfer_area_per_volume * (furnace_temperature - T)
            reaction_heat = sum(enthalpies[i] * rates[i] for i in range(4))
            enthalpy_convection = rho_cp * velocity * (T - upstream_temperature) / dz
            state_derivative[self.state_slice(1, INDEX_TEMPERATURE).start + k] = (
                (heating - reaction_heat - enthalpy_convection) / rho_cv)

            # this node is the upstream node of the next one
            upstream_concentrations, upstream_velocity, upstream_temperature = C, velocity, T

        # ------------------------------------------------------------- stage 2: membrane separation
        # Eqs. (8), (9), (10a). The gas leaving stage 1 enters stage 2 (the upstream_* values).
        dz = self.node_spacing_stage_2
        dz_temperature = self.node_spacing_stage_1 if p.stage_2_gradient_uses_stage_1_spacing else dz
        total_flow = A * upstream_velocity * sum(upstream_concentrations)
        total_permeate_flow = 0.0

        for k in range(n):
            C = [state[self.state_slice(2, j)][k] for j in range(N_SPECIES)]
            T = state[self.state_slice(2, INDEX_TEMPERATURE)][k]

            # hydrogen permeation through the membrane of this cell (Sieverts' law, Eq. 9)
            permeate_flow = self._permeate_flow(C[INDEX_H2], T, Pe_scale)
            permeate_flow_per_volume = permeate_flow / (A * dz)

            # the permeated hydrogen leaves the gas: the total flow decreases along the stage
            total_permeate_flow = total_permeate_flow + permeate_flow
            total_flow = total_flow - permeate_flow
            node_flows.append(total_flow)
            if flows is not None:
                residuals.append(flows[n + k] - total_flow)
                total_flow = flows[n + k]
            velocity = R * T / (P * A) * total_flow

            # species balances: convection only; hydrogen also loses the permeated flow
            for j in range(N_SPECIES):
                convection = (velocity * C[j] - upstream_velocity * upstream_concentrations[j]) / dz
                permeation = permeate_flow_per_volume if j == INDEX_H2 else 0.0
                state_derivative[self.state_slice(2, j).start + k] = -convection - permeation

            # energy balance: furnace heat, convection, and the internal energy the permeated
            # hydrogen carries away
            Cp = self._heat_capacities(T)
            rho_cp = sum(Cp[j] * C[j] for j in range(N_SPECIES))
            rho_cv = sum((Cp[j] - R) * C[j] for j in range(N_SPECIES))
            heating = p.heat_transfer_coefficient * p.heat_transfer_area_per_volume * (furnace_temperature - T)
            enthalpy_convection = rho_cp * velocity * (T - upstream_temperature) / dz_temperature
            hydrogen_internal_energy = (Cp[INDEX_H2] - R) * T
            state_derivative[self.state_slice(2, INDEX_TEMPERATURE).start + k] = (
                (heating - enthalpy_convection - permeate_flow_per_volume * hydrogen_internal_energy) / rho_cv)

            upstream_concentrations, upstream_velocity, upstream_temperature = C, velocity, T

        # ------------------------------------------------------------- outputs (at the reactor outlet)
        waste_gas_flow = A * upstream_velocity                                   # m3/min at reactor conditions
        outputs = {
            "F_H2_permeate": total_permeate_flow,                                 # mol/min, pure hydrogen
            "F_retentate": ca.vertcat(*[waste_gas_flow * c for c in upstream_concentrations]),   # mol/min per species
            "Q_waste": waste_gas_flow,                                            # m3/min
            "Q_H2": total_permeate_flow * R * upstream_temperature / p.permeate_pressure,   # m3/min at permeate conditions
            "T_out": upstream_temperature,                                        # K
        }
        return ca.vertcat(*state_derivative), outputs, node_flows, residuals

    # ----------------------------------------------------------------- states

    def steam_filled_state(self, T_in, P_in):
        """Initial condition scenario 1 of Table 1: the reactor filled with steam at T_in and P_in."""
        state = np.zeros(self.n_states)
        for stage in (1, 2):
            state[self.state_slice(stage, INDEX_H2O)] = P_in * 1e5 / (self.parameters.gas_constant * T_in)
            state[self.state_slice(stage, INDEX_TEMPERATURE)] = T_in
        return state

    def operating_mode_steady_state(self, mode):
        """Steady state of operating mode 1, 2 or 3 (Table 2), nominal reactor. Returns (state, u, d).
        (Used by the tests of the plant model.)"""
        m = OPERATING_MODES[mode]
        inputs = np.array([m.F_EtOH, m.F_H2O])
        model_parameters = self.parameter_vector(m.T_in, m.P_in)
        return self.steady_state(inputs, model_parameters), inputs, model_parameters

    def measure(self, state, inputs, model_parameters):
        """The outputs as NumPy values (dict). (Used by the tests of the plant model.)"""
        values = self.outputs(x=state, u=inputs, d=model_parameters)
        return {name: np.array(v).ravel() if v.numel() > 1 else float(v) for name, v in values.items()}

    def steady_state(self, inputs, model_parameters, initial_guess=None, settling_time=20.0):
        """Steady state f(x, u, d) = 0: settle by integration, then refine with Newton's method.

        Newton's method alone does not converge from the steam-filled reactor (the start is too
        far away). Integrating for `settling_time` minutes (many residence times, ~0.3 min each)
        first brings the state close to the steady state, from where Newton converges.
        Raises RuntimeError unless max |f| < 1e-6 afterwards.
        """
        inputs, model_parameters = np.asarray(inputs, float), np.asarray(model_parameters, float)
        state = (self.steam_filled_state(model_parameters[0], model_parameters[1]) if initial_guess is None
                 else np.asarray(initial_guess, float))

        if settling_time > 0:
            settle = PlantIntegrator(self, sampling_time=settling_time, n_substeps=1)
            state = settle.step(state, inputs, model_parameters)

        unknown = ca.SX.sym("x", self.n_states)
        residual = ca.Function("residual", [unknown], [self.rhs(unknown, inputs, model_parameters)])
        newton = ca.rootfinder("steady_state", "newton", residual, {"abstol": 1e-10, "max_iter": 50})
        state = np.array(newton(state)).ravel()

        largest_residual = np.abs(np.array(self.rhs(state, inputs, model_parameters))).max()
        if not np.isfinite(largest_residual) or largest_residual > 1e-6:
            raise RuntimeError(f"steady state not converged, max |f| = {largest_residual:.2e}")
        return state



# =========================================================================== integrator

class PlantIntegrator:
    """CVODES integrator of a PhysicalModel over one sampling interval.

    The signals are held constant over each interval (zero-order hold). The integrator returns
    the state at `n_substeps` equally spaced instants of the interval, the last one being its end.

        sampling_time   min (0.1 min = 6 s in the study)
        n_substeps      stored states per interval (e.g. 10: every 0.6 s)
        tolerances      relative / absolute of CVODES (default 1e-6 / 1e-8)
    """

    def __init__(self, model, sampling_time=0.1, n_substeps=10, relative_tolerance=1e-6, absolute_tolerance=1e-8):
        self.model, self.sampling_time, self.n_substeps = model, sampling_time, n_substeps

        # The ODE dx/dt = f(x, p) with the parameter vector p = [u, d], which is constant over
        # the interval. CVODES (variable-order BDF, suited to this stiff system) reports the
        # state at the given output times; "csparse" solves its linear systems with the sparse
        # Jacobian of f (each node couples only to its upstream neighbour).
        symbols = model.symbols
        problem = {"x": symbols["x"], "p": ca.vertcat(symbols["u"], symbols["d"]), "ode": symbols["xdot"]}
        options = {"reltol": relative_tolerance, "abstol": absolute_tolerance, "max_num_steps": 100000,
                   "linear_solver": "csparse"}
        output_times = list(np.linspace(0.0, sampling_time, n_substeps + 1)[1:])
        self.integrator = ca.integrator("plant", "cvodes", problem, 0.0, output_times, options)

    def simulate_interval(self, state, inputs, model_parameters):
        """States at the n_substeps instants of one interval, (n_substeps, n_states)."""
        result = self.integrator(x0=state, p=np.concatenate([inputs, model_parameters]))
        return np.array(result["xf"]).T

    def step(self, state, inputs, model_parameters):
        """State at the end of one interval, (n_states,)."""
        return self.simulate_interval(state, inputs, model_parameters)[-1]

    def simulate(self, initial_state, signals):
        """Trajectory for the signals (n_intervals, 6) = [F_EtOH, F_H2O, T_in, P_in, k_scale, Pe_scale].

        Returns the states at t = 0, dt, 2 dt, ..., n_intervals * sampling_time with
        dt = sampling_time / n_substeps: (n_intervals * n_substeps + 1, n_states).
        """
        states = [np.asarray(initial_state, float)[None]]
        state = states[0][0]

        for signal in np.asarray(signals, float):
            interval = self.simulate_interval(state, signal[:2], signal[2:])
            states.append(interval)
            state = interval[-1]                         # the next interval starts at this end

        return np.concatenate(states)


# =========================================================================== data generator

@dataclass
class GeneratorSettings:
    """Settings of the TrainingDataGenerator. Defaults: those of the existing 100-point data.

    Excitation. Each signal is piecewise constant. In every sampling interval it changes with
    probability sampling_time / mean_hold, so the time between changes is geometric with that
    mean. A change is, with probability `large_move_probability`, a new uniform level over
    the whole range, otherwise a normal step of `small_move_std` x range around the current
    level, clipped to the range. "Slow" trajectories use the longer `slow_mean_hold_min` and
    jump to a range limit with probability `slow_bound_probability` (saturated actuators), so
    that settled states are well covered. Constant-input trajectories hold F_EtOH, F_H2O,
    T_in, P_in at one random level for the whole trajectory; k_scale and Pe_scale still vary.

    Move grid and move limit. With `move_interval_min` set, the
    four inputs may change only at multiples of it (e.g. every 6 s with 1 s sampling intervals),
    with probability move_interval / mean_hold at each of these instants (instead of
    sampling_time / mean_hold in every interval). With `max_move_fraction` set, every small
    move is clipped to +- max_move_fraction x range before it is clipped to the range. None
    (default) for both: changes in any sampling interval, and no move limit.

    Degradation. k_scale and Pe_scale are piecewise constant: a new level on average every
    `degradation_mean_hold_min`, drawn uniformly from its range, or exactly 1 (nominal) with
    probability `nominal_probability`.

    Start. Every trajectory starts from the steam-filled reactor settled for
    `initial_settling_min` with the first signals (10 min >> the ~0.3 min residence time).
    """

    # grid and time
    n_nodes_per_stage: int = 50
    sampling_time_min: float = 0.1                 # 6 s
    n_substeps: int = 10                           # stored states per interval (every 0.6 s)
    trajectory_length_min: float = 15.0

    # number and kind of trajectories
    n_trajectories: int = 100                      # with changing inputs
    n_constant_input_trajectories: int = 0         # additional, inputs held for the whole trajectory
    slow_fraction: float = 1 / 3                   # share of the changing-input trajectories that are "slow"

    # input excitation
    input_ranges: tuple = ((0.0018, 0.0024),       # F_EtOH, mol/min
                           (0.0085, 0.0112),       # F_H2O, mol/min
                           (760.0, 910.0),         # T_in, K
                           (3.5, 8.5))             # P_in, bar
    mean_hold_min: tuple = (0.4, 0.8, 3.0, 3.0)            # per input signal
    slow_mean_hold_min: tuple = (3.0, 4.0, 6.0, 6.0)
    slow_bound_probability: float = 0.2
    large_move_probability: float = 0.5
    small_move_std: float = 0.15                   # fraction of the range
    move_interval_min: float = None                # None: inputs may change in every sampling interval
    max_move_fraction: float = None                # None: no limit on a small move (fraction of the range)

    # degradation
    k_scale_range: tuple = (1.0, 1.0)              # catalyst activity
    Pe_scale_range: tuple = (0.5, 1.0)             # membrane fouling
    degradation_mean_hold_min: float = 6.0
    nominal_probability: float = 0.2

    # start, randomness, parallelism
    initial_settling_min: float = 10.0
    seed: int = 0                                  # trajectory i uses numpy.random.default_rng(seed + i)
    n_workers: int = 20

    @property
    def n_intervals(self):
        return int(round(self.trajectory_length_min / self.sampling_time_min))

    @property
    def intervals_per_move(self):
        """Sampling intervals between two possible input moves (1 without a move grid)."""
        if self.move_interval_min is None:
            return 1
        ratio = self.move_interval_min / self.sampling_time_min
        if abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
            raise ValueError(f"move interval {self.move_interval_min} min is no multiple of the sampling time")
        return int(round(ratio))


class TrainingDataGenerator:
    """Simulates trajectories of the PhysicalModel with random excitation (GeneratorSettings).

    generate()   -> dict of arrays
        states    (n, n_intervals * n_substeps + 1, n_states) float32
        signals   (n, n_intervals, 6)  [F_EtOH, F_H2O, T_in, P_in, k_scale, Pe_scale]
        time_min  (n_intervals * n_substeps + 1,)
        is_slow, is_constant_input  (n,) bool
    save(arrays, directory, set_name) writes <descriptive name>.npz and .json.

    Trajectory i is fully determined by `seed + i`: the indices 0 .. n_slow - 1 are slow,
    the following ones up to n_trajectories - 1 normal, then come the constant-input ones.
    """

    def __init__(self, settings=GeneratorSettings(), parameters=ReactorParameters()):
        self.settings, self.parameters = settings, parameters

    # ----------------------------------------------------------------- random signals

    def random_inputs(self, rng, mean_hold, bound_probability=0.0):
        """Piecewise-constant F_EtOH, F_H2O, T_in, P_in, (n_intervals, 4). See GeneratorSettings."""
        s = self.settings
        low, high = np.array(s.input_ranges).T
        every = s.intervals_per_move                                  # intervals between possible moves
        change_probability = every * s.sampling_time_min / np.asarray(mean_hold, float)

        level = rng.uniform(low, high)
        inputs = np.empty((s.n_intervals, 4))

        for k in range(s.n_intervals):
            if k > 0 and k % every == 0:
                # which signals change at this instant, and whether as a large or a small move
                changes = rng.random(4) < change_probability
                large = rng.random(4) < s.large_move_probability
                small_move = rng.normal(0, s.small_move_std * (high - low))
                if s.max_move_fraction is not None:                   # move limit: clipped to +- max x range
                    small_move = np.clip(small_move, -s.max_move_fraction * (high - low),
                                         s.max_move_fraction * (high - low))
                new_level = np.where(large, rng.uniform(low, high), level + small_move)

                # slow trajectories: sometimes jump to a range limit instead
                if bound_probability > 0:
                    at_bound = rng.random(4) < bound_probability
                    new_level = np.where(at_bound, np.where(rng.random(4) < 0.5, low, high), new_level)

                level = np.where(changes, np.clip(new_level, low, high), level)
            inputs[k] = level

        return inputs

    def random_degradation(self, rng):
        """Piecewise-constant k_scale and Pe_scale, (n_intervals, 2). See GeneratorSettings."""
        s = self.settings
        low, high = np.array([s.k_scale_range, s.Pe_scale_range]).T

        def draw():
            # exactly nominal with probability nominal_probability, otherwise uniform in the range
            return np.where(rng.random(2) < s.nominal_probability, 1.0, rng.uniform(low, high))

        level, factors = draw(), np.empty((s.n_intervals, 2))
        change_probability = s.sampling_time_min / s.degradation_mean_hold_min

        for k in range(s.n_intervals):
            if k > 0:
                level = np.where(rng.random(2) < change_probability, draw(), level)
            factors[k] = level

        return factors

    def trajectory_signals(self, index, seed_offset=0):
        """Signals (n_intervals, 6) of trajectory `index` and its type (is_slow, is_constant_input).

        seed_offset: other random signals of the same type (the type depends on the index only)."""
        s = self.settings
        rng = np.random.default_rng(s.seed + index + seed_offset)

        constant_input = index >= s.n_trajectories
        n_slow = int(round(s.slow_fraction * s.n_trajectories))
        slow = (not constant_input) and index < n_slow

        if constant_input:
            level = rng.uniform(*np.array(s.input_ranges).T)
            inputs = np.repeat(level[None], s.n_intervals, axis=0)
        elif slow:
            inputs = self.random_inputs(rng, s.slow_mean_hold_min, s.slow_bound_probability)
        else:
            inputs = self.random_inputs(rng, s.mean_hold_min)

        return np.hstack([inputs, self.random_degradation(rng)]), slow, constant_input

    # ----------------------------------------------------------------- simulation

    def generate(self):
        """Simulate all trajectories in parallel (n_workers processes)."""
        s = self.settings
        n_total = s.n_trajectories + s.n_constant_input_trajectories
        n_records = s.n_intervals * s.n_substeps + 1
        n_states = 2 * N_FIELDS * s.n_nodes_per_stage

        arrays = {"states": np.empty((n_total, n_records, n_states), np.float32),
                  "signals": np.empty((n_total, s.n_intervals, 6)),
                  "time_min": np.arange(n_records) * s.sampling_time_min / s.n_substeps,
                  "is_slow": np.zeros(n_total, bool),
                  "is_constant_input": np.zeros(n_total, bool)}

        # Every worker process builds its own model and integrator once (_initialise_worker),
        # then simulates trajectories by index. Results arrive in the order they finish, so
        # each is stored at its own index.
        start = time.time()
        with Pool(s.n_workers, initializer=_initialise_worker, initargs=(self,)) as pool:
            finished = pool.imap_unordered(_simulate_trajectory, range(n_total))
            for done, (i, states, signals, slow, constant) in enumerate(finished, 1):
                arrays["states"][i], arrays["signals"][i] = states, signals
                arrays["is_slow"][i], arrays["is_constant_input"][i] = slow, constant
                if done % 50 == 0 or done == n_total:
                    print(f"  {done}/{n_total} trajectories, {time.time() - start:.0f} s", flush=True)

        return arrays

    def simulate_trajectory(self, model, integrator, index):
        """States of trajectory `index`, (n_records, n_states), with its signals and type."""
        signals, slow, constant = self.trajectory_signals(index)

        # start: the steam-filled reactor, settled with the first signals of the trajectory
        settle = PlantIntegrator(model, sampling_time=self.settings.initial_settling_min, n_substeps=1)
        first = signals[0]
        initial_state = settle.step(model.steam_filled_state(first[2], first[3]), first[:2], first[2:])

        return integrator.simulate(initial_state, signals).astype(np.float32), signals, slow, constant

    # ----------------------------------------------------------------- storage

    def dataset_name(self, set_name):
        """Descriptive file name, e.g. train_n50_100traj_15min_Ts6s_k1-1_Pe0.5-1_seed0; with a move grid
        the origin also names it, e.g. ..._moves6s_p0.5_max30_seed0 (moves every 6 s, change probability
        0.5 per move instant of the first input, moves limited to 30 % of the range)."""
        s = self.settings
        origin = f"seed{s.seed}"
        if s.move_interval_min is not None:
            probability = s.move_interval_min / s.mean_hold_min[0]
            limit = "" if s.max_move_fraction is None else f"_max{100 * s.max_move_fraction:g}"
            origin = f"moves{60 * s.move_interval_min:g}s_p{probability:g}{limit}_{origin}"
        return describe_dataset(set_name, s.n_nodes_per_stage, s.n_trajectories + s.n_constant_input_trajectories,
                                s.trajectory_length_min, s.sampling_time_min, s.k_scale_range, s.Pe_scale_range,
                                origin)

    def save(self, arrays, directory, set_name):
        """Write <directory>/<dataset_name>.npz (arrays) and .json (settings). Returns the npz path."""
        path = Path(directory) / f"{self.dataset_name(set_name)}.npz"
        save_dataset(path, arrays, {"generator_settings": asdict(self.settings),
                                    "reactor_parameters": asdict(self.parameters)})
        return path


# =========================================================================== storage of data sets

def describe_dataset(set_name, n_nodes_per_stage, n_trajectories, length_min, sampling_time_min,
                     k_scale_range, Pe_scale_range, origin):
    """The naming scheme of all data sets:
    <set>_n<nodes per stage>_<N>traj_<length>min_Ts<seconds>s_k<range>_Pe<range>_<origin>."""
    def span(value_range):
        return f"{value_range[0]:g}-{value_range[1]:g}"

    return (f"{set_name}_n{n_nodes_per_stage}_{n_trajectories}traj_{length_min:g}min_Ts{60 * sampling_time_min:g}s"
            f"_k{span(k_scale_range)}_Pe{span(Pe_scale_range)}_{origin}")


def save_dataset(path, arrays, description):
    """Store a data set: arrays in <path>.npz (uncompressed), a readable description in <path>.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, signal_names=np.array(SIGNAL_NAMES), **arrays)

    description = {"file": path.name,
                   "n_trajectories": int(len(arrays["signals"])),
                   "states_shape": list(arrays["states"].shape),
                   "signal_names": list(SIGNAL_NAMES),
                   "signal_units": list(SIGNAL_UNITS),
                   "state_layout": "[C_1..C_7, T] of stage 1, then of stage 2; n node values each (node k at z = k dz)",
                   **description}
    path.with_suffix(".json").write_text(json.dumps(description, indent=1))


# =========================================================================== worker processes
# TrainingDataGenerator.generate runs these in separate processes. CasADi objects cannot be
# sent between processes (pickled), so every worker builds its own model and integrator once
# and keeps them in a module-level variable for all trajectories it simulates.

def _initialise_worker(generator):
    global _WORKER
    model = PhysicalModel(generator.settings.n_nodes_per_stage, generator.parameters)
    integrator = PlantIntegrator(model, generator.settings.sampling_time_min, generator.settings.n_substeps)
    _WORKER = (generator, model, integrator)


def _simulate_trajectory(index):
    generator, model, integrator = _WORKER
    return (index, *generator.simulate_trajectory(model, integrator, index))
