"""Full-window DeepONet MPC with an exact cold-spot path constraint: FullWindowExactPathConOPC.

The model is a 30 s window DeepONet (_deepO_window_lib.DeepONetWindow, translated to CasADi by
_torch2do_mpc.WindowDeepONetToCasadi), and the prediction is ONE window. Nothing is chained, so there are no state decision variables: every predicted value is a function of the
start profile (a parameter) and the input moves (single shooting).

  time    the window of W = 30 s; the inputs move every seconds_per_move = 6 s (the sampling time
          Ts of the closed loop), so M = W / 6 = 5 moves, each held for 6 s. The objective and the
          constraints are evaluated at the evaluation instants t_1 .. t_J (settings, seconds
          within the window, default 1, 2, ..., 30 s: the 1 s grid of the input signals; they may
          be placed freely, as they are only used by the objective and the constraints)
  axis    the cold spot (the coldest point of the reaction stage) is a decision variable at every
          evaluation instant, and only there is the lower temperature limit imposed

Optimal control problem

    decision variables
        U_0 .. U_{M-1}    the manipulated inputs of the M moves (a subset of F_EtOH, F_H2O,
                          T_in, P_in); the other inputs stay at their last applied value
        xi*_j, T*_j       cold-spot position and temperature at t_j, j = 1 .. J

    parameters (per make_step)
        x0 (the stored start profile, 16 (n + 1) values incl. the stage inlets), u_prev (the last
        applied 4 inputs), Pe (held over the window), p_tv at t_now + t_j (optional)

    w(U)               the window signals: second s uses move floor(s / 6), plus Pe
    G(x0, w)(tau, xi)  the DeepONet prediction, tau = t / W

    min   (1/J) sum_{j=1}^{J} l(x(t_j)) + m(x(t_J)) + sum_{m=0}^{M-1} (U_m - U_{m-1})^T R (U_m - U_{m-1})
    s.t.  U_{-1} = u_prev (manipulated part)
          T*_j   = G_T(x0, w(U))(t_j / W, xi*_j)                              cold-spot temperature
          dG_T/dxi   (t_j / W, xi*_j) = 0                                     stationary point ...
          d2G_T/dxi2 (t_j / W, xi*_j) >= curvature_min                        ... and a minimum
          T*_j >= T_min                                                       the path constraint (hard)
          xi_lo <= xi*_j <= xi_hi                                             search range (whole stage 1)
          lb <= x_f(t_j, node) <= ub          on chosen plant nodes, x(t_j) = G(x0, w(U))(t_j / W, .)
          u_lb <= U_m <= u_ub

    l, m: quadratic tracking terms  weight * mean over nodes of (x_f(t_j, node) - reference)^2
          and economic terms         weight * e(x(t_j), Pe [, p_tv(t_j)])  (stage terms only), e a
          CasADi function of the plant profile and Pe, e.g. the permeate H2 flow. The stage terms
          are summed over the evaluation instants and divided by their number J, so their
          weight against R does not depend on J.

Causality: the window DeepONet sees the inputs of all 30 s at once, so its prediction at t_j may
depend on later moves (not causal), which the optimizer can exploit. MaskedFullWindowExactPathConOPC
removes this dependence (masked evaluation).

Plant profile: the n model nodes per stage without the stage inlets, 16 n values in the layout
[stage][field][node]; plant node indices 0 .. 2 n - 1 (0 .. n - 1 stage 1). The derivatives in
xi are exact (CasADi automatic differentiation through the trunk network).

Usage (do-mpc-like)

    mpc = FullWindowExactPathConOPC(WindowDeepONetToCasadi(network), FullWindowOPCSettings(R_term={"T_in": 1e-3}))
    mpc.set_lb("T_cold_spot", 780.0)
    mpc.set_input_bounds("T_in", lower=760.0, upper=910.0)
    mpc.set_economic_objective(objective, 1.0)
    mpc.add_scaling("T", 100.0)
    mpc.setup()
    mpc.set_initial_state(x0_stored_profile, u_prev, Pe)
    u = mpc.make_step(x0_stored_profile, Pe)        # every sampling instant (6 s)

Initial guess: first call: all moves = u_prev, xi*_j at a fixed position near the inlet
(cold_spot_initial_z_cm), T*_j the model temperature there. Later calls: the moves of the previous
solution shifted by one move (the last one repeated), xi*_j and T*_j of the previous solution,
and the previous multipliers (IPOPT warm start).
"""

import time
from dataclasses import dataclass, field

import casadi as ca
import numpy as np

from _physical_model import FIELD_NAMES, SIGNAL_NAMES, ReactorParameters

INPUT_NAMES = SIGNAL_NAMES[:4]                     # F_EtOH, F_H2O, T_in, P_in
COLD_SPOT = "T_cold_spot"                          # the name of the cold-spot constraint (set_lb)


def _default_ipopt_options():
    """IPOPT settings of all MPCs of the study: exact Hessian, MA57, warm start, at most 200 iterations."""
    return {"ipopt.linear_solver": "ma57", "ipopt.hessian_approximation": "exact",
            "ipopt.max_iter": 200, "ipopt.tol": 1e-6, "ipopt.sb": "yes",
            "ipopt.warm_start_init_point": "yes", "ipopt.mu_init": 1e-4}


def z_to_xi(z_cm, parameters=None):
    """Axial position z (cm from the inlet) -> trunk coordinate xi (stage 1: (0, 0.5], stage 2: (0.5, 1])."""
    p = parameters or ReactorParameters()
    length_1, length_2 = 100 * p.length_stage_1, 100 * p.length_stage_2
    z_cm = np.asarray(z_cm, float)
    return np.where(z_cm <= length_1, z_cm / (2 * length_1), 0.5 + (z_cm - length_1) / (2 * length_2))


def xi_to_z(xi, parameters=None):
    """Inverse of z_to_xi: xi -> z in cm."""
    p = parameters or ReactorParameters()
    length_1, length_2 = 100 * p.length_stage_1, 100 * p.length_stage_2
    xi = np.asarray(xi, float)
    return np.where(xi <= 0.5, 2 * xi * length_1, length_1 + 2 * (xi - 0.5) * length_2)

__all__ = ["FullWindowOPCSettings", "FullWindowExactPathConOPC", "MaskedFullWindowExactPathConOPC",
           "plant_profile_index", "COLD_SPOT", "INPUT_NAMES"]


# =========================================================================== settings

@dataclass
class FullWindowOPCSettings:
    """Tuning parameters of FullWindowExactPathConOPC.

    seconds_per_move        the inputs move every seconds_per_move s (= the sampling time Ts of the
                            closed loop) and are held in between; window / seconds_per_move moves
    evaluation_instants_s   seconds within the window (0, window] where the objective and the
                            constraints are evaluated; default every second 1 .. 30 (the 1 s grid of
                            the input signals); any values allowed
    manipulated_inputs      inputs the MPC chooses; the others keep their last applied value
    R_term                  input-change penalty {input: R_i}: the cost sum_m sum_i R_i (u_i,m - u_i,m-1)^2 over
                            the moves, the first change from the last applied input; physical units, the
                            weight taken as it is (no normalisation); inputs not listed: 0
    cold_spot_xi_bounds     search range of the cold spot in xi (default: the whole stage 1)
    cold_spot_initial_z_cm  first initial guess of the cold-spot position, cm from the inlet
    curvature_min           d2T/dxi2 >= curvature_min at the cold spot, K per (unit xi)^2 (only
                            excludes flat or saddle points)
    curvature_constraint    impose d2T/dxi2 >= curvature_min (True); False: only T* = T(xi*) and dT/dxi = 0
    store_predictions       store the predicted moves and profiles of every step in `data`
    nlpsol_opts             options of casadi.nlpsol("ipopt")
    """

    seconds_per_move: int = 6
    evaluation_instants_s: tuple = field(default_factory=lambda: tuple(range(1, 31)))
    manipulated_inputs: tuple = INPUT_NAMES
    R_term: dict = field(default_factory=dict)
    cold_spot_xi_bounds: tuple = (0.0, 0.5)
    cold_spot_initial_z_cm: float = 0.5
    curvature_min: float = 1.0
    curvature_constraint: bool = True
    store_predictions: bool = True
    nlpsol_opts: dict = field(default_factory=_default_ipopt_options)


# =========================================================================== helpers

def plant_profile_index(field_name, nodes, nodes_per_stage):
    """Positions of a field at plant nodes (0 .. 2 n - 1) inside a plant profile [stage][field][node] (16 n)."""
    f = FIELD_NAMES.index(field_name)
    nodes = np.asarray(nodes, int)
    stage, node_in_stage = nodes // nodes_per_stage, nodes % nodes_per_stage
    return stage * 8 * nodes_per_stage + f * nodes_per_stage + node_in_stage


# =========================================================================== the MPC

class FullWindowExactPathConOPC:
    """Full-window DeepONet MPC with the cold-spot temperature as an exact path constraint (module docstring).

    model     _torch2do_mpc.WindowDeepONetToCasadi of a trained window DeepONet
    settings  FullWindowOPCSettings

    Configure with set_lb / set_ub (states on plant nodes, and the cold spot), set_input_bounds,
    set_objective, set_economic_objective, set_tvp / set_tvp_fun, add_scaling (the input-change
    penalty is settings.R_term); then
    setup(), set_initial_state(), make_step(). Results of every step are appended to `data`.
    """

    def __init__(self, model, settings=None):
        self.model = model
        self.settings = settings or FullWindowOPCSettings()
        self.n = model.nodes_per_stage                          # plant nodes per stage
        self.flags = {"setup": False, "initial_state": False}

        # configuration, collected by the set_* methods and used by setup()
        self._state_bounds = []                         # (field, nodes, "lower"/"upper", value)
        self._cold_spot_T_min = None
        self._input_bounds = {}                          # input -> (lower, upper)
        self._objective_terms = []                       # (field, nodes, weight, reference, kind)
        self._economic_terms = []                        # (CasADi function (profile, Pe[, p_tv]) -> scalar, weight)
        self._scaling = {}                               # field or input -> scale
        self._n_tvp, self._tvp_fun = 0, None             # time-varying parameters (set_tvp, set_tvp_fun)

        self.data = {key: [] for key in ("time_min", "x0", "Pe", "u", "cold_spot_xi", "cold_spot_z_cm",
                                         "cold_spot_T", "cost", "solve_time_s", "iterations", "status", "success",
                                         "tvp", "predicted_inputs", "predicted_profiles")}

    @property
    def evaluation_instants_s(self):
        return np.asarray(self.settings.evaluation_instants_s, float)

    @property
    def t_step_min(self):
        """Sampling time of the closed loop, min (one move)."""
        return self.settings.seconds_per_move / 60

    # ------------------------------------------------------------------ configuration

    def _check_not_set_up(self):
        if self.flags["setup"]:
            raise RuntimeError("the MPC is already set up; configure it before setup()")

    def _check_nodes(self, nodes):
        nodes = np.atleast_1d(np.asarray(nodes, int))
        if nodes.size == 0 or nodes.min() < 0 or nodes.max() >= 2 * self.n:
            raise ValueError(f"nodes must be plant node indices 0 .. {2 * self.n - 1}")
        return nodes

    def _set_bound(self, name, value, nodes, side):
        self._check_not_set_up()
        if name == COLD_SPOT:
            if side != "lower":
                raise ValueError("the cold spot only has a lower bound (T_min)")
            if nodes is not None:
                raise ValueError("the cold-spot bound has no nodes (its position is a decision variable)")
            self._cold_spot_T_min = float(value)
            return
        if name not in FIELD_NAMES:
            raise ValueError(f"unknown state field {name!r}; fields: {FIELD_NAMES}, or {COLD_SPOT!r}. "
                             "Input bounds: set_input_bounds")
        if nodes is None:
            raise ValueError(f"state bounds need the plant nodes (indices 0 .. {2 * self.n - 1}) where they hold")
        self._state_bounds.append((name, self._check_nodes(nodes), side, float(value)))

    def set_lb(self, name, value, nodes=None):
        """Lower bound of a state field at plant nodes, or of the cold-spot temperature ("T_cold_spot", no nodes)."""
        self._set_bound(name, value, nodes, "lower")

    def set_ub(self, name, value, nodes):
        """Upper bound of a state field at plant nodes, at every evaluation instant."""
        self._set_bound(name, value, nodes, "upper")

    def set_input_bounds(self, name, lower=None, upper=None):
        """Box constraints lower <= u <= upper of a manipulated input (None: unbounded on that side)."""
        self._check_not_set_up()
        if name not in self.settings.manipulated_inputs:
            raise ValueError(f"{name!r} is not a manipulated input {self.settings.manipulated_inputs}")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"lower bound {lower} > upper bound {upper} for {name}")
        self._input_bounds[name] = (-np.inf if lower is None else float(lower), np.inf if upper is None else float(upper))

    def set_objective(self, field_name, nodes, weight, reference, kind="stage"):
        """Add a quadratic tracking term  weight * mean over the nodes of (x_field(node) - reference)^2.

        kind "stage": at every evaluation instant (mean over the instants); "terminal": at the last
        evaluation instant only (in addition). reference: a number, or one value per node."""
        self._check_not_set_up()
        if field_name not in FIELD_NAMES:
            raise ValueError(f"unknown state field {field_name!r}; fields: {FIELD_NAMES}")
        if kind not in ("stage", "terminal"):
            raise ValueError("kind must be 'stage' or 'terminal'")
        if weight < 0:
            raise ValueError("the weight must be non-negative")
        nodes = self._check_nodes(nodes)
        reference = np.broadcast_to(np.asarray(reference, float), nodes.shape).copy()
        self._objective_terms.append((field_name, nodes, float(weight), reference, kind))

    def set_economic_objective(self, function, weight):
        """Add an economic stage term  weight * function(x(t_j), Pe [, p_tv(t_j)])  (mean over the instants).

        function: CasADi Function with the inputs (plant profile (16 n, 1), Pe (1, 1)) and, optionally,
        the time-varying parameters p_tv (n_tvp, 1) of the same instant, and one scalar output."""
        self._check_not_set_up()
        if not isinstance(function, ca.Function) or function.n_in() not in (2, 3) or function.n_out() != 1:
            raise ValueError("function must be a CasADi Function (profile, Pe[, p_tv]) -> scalar")
        if function.size_in(0) != (16 * self.n, 1) or function.size_in(1) != (1, 1) or function.size_out(0) != (1, 1):
            raise ValueError(f"function must map a plant profile ({16 * self.n}, 1), Pe (1, 1)[, p_tv] to a scalar")
        self._economic_terms.append((function, float(weight)))

    def set_tvp(self, n_tvp):
        """Declare n_tvp time-varying parameters p_tv (like do-mpc's tvp), e.g. a demand schedule."""
        self._check_not_set_up()
        if n_tvp < 1:
            raise ValueError("n_tvp must be at least 1")
        self._n_tvp = int(n_tvp)

    def set_tvp_fun(self, function):
        """function(t_min) -> the n_tvp values of p_tv at the absolute time t_min (min since the start).

        Called in make_step for the evaluation instants t_now + t_j."""
        self._tvp_fun = function

    def add_scaling(self, name, value):
        """Scale T*_j (name "T") or a manipulated input: the solver sees variable / value. No effect on the solution."""
        self._check_not_set_up()
        if name not in FIELD_NAMES and name not in self.settings.manipulated_inputs:
            raise ValueError(f"{name!r} is neither a state field nor a manipulated input")
        if value <= 0:
            raise ValueError("the scaling must be positive")
        self._scaling[name] = float(value)

    # ------------------------------------------------------------------ setup

    def _check_configuration(self):
        """The checks of setup(); returns the lower and upper state bounds per (field, node)."""
        s, window = self.settings, self.model.window_seconds
        if s.seconds_per_move < 1 or window % s.seconds_per_move:
            raise ValueError(f"seconds_per_move must divide the window of {window} s")
        instants = self.evaluation_instants_s
        if instants.size == 0 or instants.min() <= 0 or instants.max() > window:
            raise ValueError(f"evaluation_instants_s must lie in (0, {window}] s")
        if not s.manipulated_inputs or any(name not in INPUT_NAMES for name in s.manipulated_inputs):
            raise ValueError(f"manipulated_inputs must be a non-empty subset of {INPUT_NAMES}")
        low, high = s.cold_spot_xi_bounds
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("cold_spot_xi_bounds must satisfy 0 <= low < high <= 1")
        if not low <= float(z_to_xi(s.cold_spot_initial_z_cm)) <= high:
            raise ValueError("cold_spot_initial_z_cm lies outside the cold-spot search range")
        if s.curvature_min < 0:
            raise ValueError("curvature_min must be non-negative")
        if self._cold_spot_T_min is None:
            raise RuntimeError(f"set the cold-spot limit first: set_lb({COLD_SPOT!r}, T_min)")
        if (self._n_tvp > 0) != (self._tvp_fun is not None):
            raise RuntimeError("time-varying parameters need both set_tvp(n) and set_tvp_fun(function)")
        for function, _ in self._economic_terms:
            if function.n_in() == 3 and self._n_tvp == 0:
                raise RuntimeError("an economic function uses p_tv: declare it with set_tvp and set_tvp_fun")
            if function.n_in() == 3 and function.size_in(2) != (self._n_tvp, 1):
                raise ValueError(f"an economic function expects p_tv of size {function.size_in(2)}, "
                                 f"but set_tvp declared {self._n_tvp}")
        for name, weight in s.R_term.items():
            if name not in s.manipulated_inputs:
                raise ValueError(f"R_term: {name!r} is not a manipulated input {s.manipulated_inputs}")
            if weight < 0:
                raise ValueError(f"R_term: the weight of {name!r} must be non-negative")
        if not self._objective_terms and not self._economic_terms and not any(s.R_term.values()):
            raise RuntimeError("no objective: call set_objective and/or set_economic_objective, or set "
                               "settings.R_term")

        # contradicting state bounds at the same node
        lower, upper = {}, {}
        for name, nodes, side, value in self._state_bounds:
            target = lower if side == "lower" else upper
            for node in nodes:
                key = (name, int(node))
                target[key] = max(target.get(key, -np.inf), value) if side == "lower" else min(target.get(key, np.inf), value)
        for key in lower.keys() & upper.keys():
            if lower[key] > upper[key]:
                raise ValueError(f"lower bound > upper bound for {key[0]} at node {key[1]}")
        return lower, upper

    def setup(self):
        """Check the configuration and build the NLP and the IPOPT solver."""
        lower, upper = self._check_configuration()
        s, model = self.settings, self.model
        window, n = model.window_seconds, self.n
        M = window // s.seconds_per_move                                  # number of moves
        instants = self.evaluation_instants_s
        J = len(instants)
        manipulated = [INPUT_NAMES.index(name) for name in s.manipulated_inputs]
        n_u = len(manipulated)
        self._manipulated = manipulated

        # scaling: per manipulated input, and T*_j with the scale of "T"
        u_scale = np.array([self._scaling.get(name, 1.0) for name in s.manipulated_inputs])
        T_scale = self._scaling.get("T", 1.0)

        # decision variables (scaled) and their physical values
        U_scaled = ca.MX.sym("U", n_u, M)
        cold_xi = ca.MX.sym("xi_cold", J)
        cold_T_scaled = ca.MX.sym("T_cold", J)
        U, cold_T = U_scaled * u_scale, cold_T_scaled * T_scale

        # parameters: stored start profile, last applied inputs (all 4), Pe, p_tv at the evaluation instants
        x0, u_prev, Pe = ca.MX.sym("x0", model.n_profile), ca.MX.sym("u_prev", 4), ca.MX.sym("Pe")
        tvp = ca.MX.sym("tvp", self._n_tvp, J)                            # column j: t_now + t_j; empty without tvp

        # the window signals (5, W): second s uses move s // seconds_per_move; the others from u_prev; Pe
        columns = []
        for m in range(M):
            entries = [u_prev[i] for i in range(4)]
            for j, i in enumerate(manipulated):
                entries[i] = U[j, m]
            columns += [ca.vertcat(*entries, Pe)] * s.seconds_per_move
        signals = ca.horzcat(*columns)

        # the DeepONet: profiles on the plant nodes at the evaluation instants and the cold-spot
        # terms at (t_j, xi*_j), all from one branch evaluation
        window_function = self._window_function(instants / window)
        outputs = window_function(x0, signals, cold_xi)
        profiles, T, slopes = outputs[0], outputs[1], outputs[2]

        constraints, g_lower, g_upper = [], [], []

        def add(expression, low, high):
            constraints.append(expression)
            size = expression.shape[0]
            g_lower.append(np.broadcast_to(low, size))
            g_upper.append(np.broadcast_to(high, size))

        # cold spot at every evaluation instant: T* is the temperature at xi*, a stationary point,
        # and (with the curvature constraint) a minimum
        add(cold_T - T, 0.0, 0.0)
        add(slopes, 0.0, 0.0)
        if s.curvature_constraint:
            add(outputs[3], s.curvature_min, np.inf)

        # bounds on the plant nodes, collected per (field, node) as one vector of indices
        bound_keys = sorted(lower.keys() | upper.keys())
        bound_index = [int(plant_profile_index(name, [node], n)[0]) for name, node in bound_keys]
        bound_low = np.array([lower.get(key, -np.inf) for key in bound_keys])
        bound_high = np.array([upper.get(key, np.inf) for key in bound_keys])

        stage_cost, terminal_cost = 0, 0
        for j in range(J):
            profile = profiles[:, j]
            if bound_keys:
                add(profile[bound_index], bound_low, bound_high)
            for name, nodes, weight, reference, kind in self._objective_terms:
                error = profile[plant_profile_index(name, nodes, n).tolist()] - reference
                term = weight * ca.sumsqr(error) / len(nodes)
                if kind == "stage":
                    stage_cost += term
                elif j == J - 1:
                    terminal_cost += term
            for function, weight in self._economic_terms:
                arguments = (profile, Pe) if function.n_in() == 2 else (profile, Pe, tvp[:, j])
                stage_cost += weight * function(*arguments)
        stage_cost = stage_cost / J                                       # sum over the instants / J

        # penalty on the changes of the moves (settings.R_term, physical units), the first one from the last
        # applied input
        R = np.array([s.R_term.get(name, 0.0) for name in s.manipulated_inputs])
        previous = ca.vertcat(*[u_prev[i] for i in manipulated])
        input_change_cost = 0
        for m in range(M):
            input_change_cost += ca.sum1(R * (U[:, m] - previous) ** 2)
            previous = U[:, m]

        # variable bounds (scaled)
        u_low = np.array([self._input_bounds.get(name, (-np.inf, np.inf))[0] for name in s.manipulated_inputs])
        u_high = np.array([self._input_bounds.get(name, (-np.inf, np.inf))[1] for name in s.manipulated_inputs])
        xi_low, xi_high = s.cold_spot_xi_bounds
        self._lbx = np.concatenate([np.tile(u_low / u_scale, M), np.full(J, xi_low),
                                    np.full(J, self._cold_spot_T_min / T_scale)])
        self._ubx = np.concatenate([np.tile(u_high / u_scale, M), np.full(J, xi_high), np.full(J, np.inf)])
        self._lbg, self._ubg = np.concatenate(g_lower), np.concatenate(g_upper)

        # the NLP: the decision vector is [vec(U), xi*, T*] (column major, scaled)
        decision = ca.vertcat(ca.vec(U_scaled), cold_xi, cold_T_scaled)
        parameters = ca.vertcat(x0, u_prev, Pe, ca.vec(tvp))
        cost = stage_cost + terminal_cost + input_change_cost
        nlp = {"x": decision, "p": parameters, "f": cost, "g": ca.vertcat(*constraints)}
        self._solver = ca.nlpsol("FullWindowExactPathConOPC", "ipopt", nlp, s.nlpsol_opts)

        # functions to read a solution, and the cold-spot temperature for the first guess
        self._unpack = ca.Function("unpack", [decision, parameters], [U, cold_xi, cold_T, profiles, cost])
        self._window_function, self._signals_of = window_function, ca.Function("signals", [U_scaled, u_prev, Pe], [signals])
        self._sizes = (n_u, M, J)
        self._scales = (u_scale, T_scale)
        self.flags["setup"] = True

    def _window_function(self, tau_eval):
        """The DeepONet prediction of the window (WindowDeepONetToCasadi.window); overridden by the masked MPC."""
        return self.model.window(tau_eval, curvature=self.settings.curvature_constraint)

    # ------------------------------------------------------------------ initial state and guess

    def _check_profile(self, x0):
        x0 = np.asarray(x0, float).ravel()
        if x0.shape != (self.model.n_profile,):
            raise ValueError(f"x0 must be the stored profile incl. the stage inlets ({self.model.n_profile} values)")
        return x0

    def set_initial_state(self, x0, u_prev, Pe):
        """The first stored profile x0 (16 (n + 1)), the inputs applied so far (4), and Pe; builds the first guess."""
        if not self.flags["setup"]:
            raise RuntimeError("call setup() first")
        x0 = self._check_profile(x0)
        self.u_prev = np.asarray(u_prev, float).ravel()
        if self.u_prev.shape != (4,):
            raise ValueError("u_prev must hold the 4 inputs F_EtOH, F_H2O, T_in, P_in")
        n_u, M, J = self._sizes
        u_scale, T_scale = self._scales

        moves = np.tile(self.u_prev[self._manipulated] / u_scale, M)
        xi_guess = np.full(J, float(z_to_xi(self.settings.cold_spot_initial_z_cm)))
        signals = self._signals_of(moves.reshape(M, n_u).T, self.u_prev, Pe)
        T_guess = np.array(self._window_function(x0, signals, xi_guess)[1]).ravel()
        self._guess = np.concatenate([moves, xi_guess, T_guess / T_scale])
        self._lam_x, self._lam_g = np.zeros(len(self._lbx)), np.zeros(len(self._lbg))
        self._step = 0
        self.flags["initial_state"] = True

    def _shifted(self, solution):
        """The next initial guess: the moves shifted by one (last repeated), xi*_j and T*_j unchanged."""
        n_u, M, J = self._sizes
        moves = solution[:n_u * M].reshape(M, n_u)
        moves = np.concatenate([moves[1:], moves[-1:]])
        return np.concatenate([moves.ravel(), solution[n_u * M:]])

    # ------------------------------------------------------------------ the MPC step

    def make_step(self, x0, Pe):
        """Solve the OCP for the stored profile x0 (16 (n + 1)) and Pe; return the 4 inputs to apply.

        Appends to `data`: time, x0, Pe, the applied input (4,), the cold spots at all evaluation
        instants (xi*, z* in cm, T*; (J,) each), cost, solve time, iterations, IPOPT status, p_tv,
        and, with store_predictions, the predicted moves (M, n_u) and the profiles at the
        evaluation instants (J, 16 n)."""
        if not (self.flags["setup"] and self.flags["initial_state"]):
            raise RuntimeError("call setup() and set_initial_state() first")
        x0 = self._check_profile(x0)
        n_u, M, J = self._sizes
        t_now = self._step * self.t_step_min
        tvp_values = np.zeros((self._n_tvp, J))
        if self._n_tvp:
            for j, second in enumerate(self.evaluation_instants_s):
                tvp_values[:, j] = np.asarray(self._tvp_fun(t_now + second / 60), float).ravel()
        parameters = np.concatenate([x0, self.u_prev, [Pe], tvp_values.ravel(order="F")])

        start = time.perf_counter()
        result = self._solver(x0=self._guess, p=parameters, lbx=self._lbx, ubx=self._ubx,
                              lbg=self._lbg, ubg=self._ubg, lam_x0=self._lam_x, lam_g0=self._lam_g)
        solve_time = time.perf_counter() - start
        stats = self._solver.stats()
        solution = np.array(result["x"]).ravel()

        U, cold_xi, cold_T, profiles, cost = (np.array(v) for v in self._unpack(solution, parameters))
        u = self.u_prev.copy()
        u[self._manipulated] = U[:, 0]

        d = self.data
        d["time_min"].append(t_now)
        d["x0"].append(x0)
        d["Pe"].append(float(Pe))
        d["tvp"].append(tvp_values.T)                            # (J, n_tvp)
        d["u"].append(u)
        d["cold_spot_xi"].append(cold_xi.ravel())
        d["cold_spot_z_cm"].append(xi_to_z(cold_xi.ravel()))
        d["cold_spot_T"].append(cold_T.ravel())
        d["cost"].append(float(cost.squeeze()))
        d["solve_time_s"].append(solve_time)
        d["iterations"].append(int(stats.get("iter_count", -1)))
        d["status"].append(stats.get("return_status", ""))
        d["success"].append(bool(stats.get("success", False)))
        if self.settings.store_predictions:
            d["predicted_inputs"].append(U.T)                    # (M, n_u)
            d["predicted_profiles"].append(profiles.T)           # (J, 16 n)

        self._guess = self._shifted(solution)
        self._lam_x, self._lam_g = np.array(result["lam_x"]).ravel(), np.array(result["lam_g"]).ravel()
        self.u_prev = u
        self._step += 1
        return u


# =========================================================================== the causal (masked) MPC

class MaskedFullWindowExactPathConOPC(FullWindowExactPathConOPC):
    """FullWindowExactPathConOPC with a causal prediction (masked evaluation).

    The window DeepONet sees the inputs of all 30 s at once, so its prediction at t_j may depend on
    later moves, which the optimizer can exploit. Here the instant t_j in (m Ts, (m + 1) Ts] is predicted from the window signals with every move
    after move m replaced by move m (held to the end of the window): it sees only the moves 0 .. m
    (WindowDeepONetToCasadi.masked_window; one branch evaluation per move, 5 for 30 s and 6 s moves).
    The network is the normally trained one. Everything else (decision variables, objective,
    constraints, warm start, data) is the parent class.
    """

    def _window_function(self, tau_eval):
        return self.model.masked_window(tau_eval, self.settings.seconds_per_move,
                                        curvature=self.settings.curvature_constraint)
