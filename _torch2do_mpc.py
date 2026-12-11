"""Translation of the trained PyTorch networks into CasADi functions for the MPCs.

Why. IPOPT (through CasADi, and do-mpc for the NARX MPC) needs the prediction models as CasADi
expressions, so that it can evaluate and differentiate them exactly (no finite differences, no
callbacks to PyTorch). The networks are rebuilt with the same weights, copied as float64.

1. TorchToCasadi translates a feed-forward PyTorch network (nn.Sequential of nn.Linear and SiLU
   layers, nested Sequentials allowed) into a CasADi expression.

2. WindowDeepONetToCasadi builds the CasADi functions of a 30 s window DeepONet
   (_deepO_window_lib.DeepONetWindow) for _deepOPC_full_window.FullWindowExactPathConOPC: the
   profiles at chosen instants of the window and the cold-spot terms, unmasked (window) or masked
   (masked_window).

3. narx_step_function and narx_window_do_mpc_model build one second of the NARX
   (_narx_window_lib.NarxStep) and the do-mpc model that chains it over one input move, for
   _narx_mpc_full_window.NarxWindowMPC.

SX or MX. SX expands every matrix product into scalar operations, MX keeps matrix operations,
which stays compact for large networks (the study uses MX). The functions take `symbol_type`.
"""

import copy

import casadi as ca
import do_mpc
import numpy as np
import torch
from torch import nn

from _deepO_window_lib import NETWORK_SIGNALS, axial_coordinates


# =========================================================================== activation functions
# The CasADi version of each supported PyTorch activation layer (the networks of the study use SiLU).

ACTIVATIONS = {
    nn.SiLU: lambda layer, x: x / (1 + ca.exp(-x)),                       # x sigmoid(x)
}


# =========================================================================== network translation

class TorchToCasadi:
    """CasADi version of a feed-forward PyTorch network.

    network      nn.Sequential (or a single layer) of nn.Linear and activation layers (ACTIVATIONS)
    symbol_type  "SX" or "MX"

    expression(x)          the network output for a CasADi column vector x (n_inputs, 1)
    function(name)         a CasADi Function x -> output
    n_inputs, n_outputs    sizes of the first and last linear layer
    """

    def __init__(self, network, symbol_type="SX"):
        if symbol_type not in ("SX", "MX"):
            raise ValueError("symbol_type must be 'SX' or 'MX'")
        self.symbol_type = symbol_type
        self.layers = list(self._flatten(network))

        linear_layers = [layer for layer in self.layers if isinstance(layer, nn.Linear)]
        if not linear_layers:
            raise ValueError("the network has no linear layer")
        self.n_inputs = linear_layers[0].in_features
        self.n_outputs = linear_layers[-1].out_features

    @staticmethod
    def _flatten(module):
        """The layers in evaluation order; nested nn.Sequential containers are unpacked."""
        if isinstance(module, nn.Sequential):
            for child in module:
                yield from TorchToCasadi._flatten(child)
        elif isinstance(module, nn.Linear) or type(module) in ACTIVATIONS:
            yield module
        else:
            raise TypeError(f"layer {type(module).__name__} is not supported "
                            f"(supported: Linear, {', '.join(a.__name__ for a in ACTIVATIONS)})")

    def expression(self, x):
        """Evaluate the layers one after another on the CasADi expression x."""
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                # y = W x + b, with the weights as constant float64 matrices
                weight = layer.weight.detach().cpu().double().numpy()
                x = ca.mtimes(ca.DM(weight), x)
                if layer.bias is not None:
                    x = x + ca.DM(layer.bias.detach().cpu().double().numpy())
            else:
                x = ACTIVATIONS[type(layer)](layer, x)
        return x

    def function(self, name="network"):
        symbol = getattr(ca, self.symbol_type)
        x = symbol.sym("x", self.n_inputs)
        return ca.Function(name, [x], [self.expression(x)], ["x"], ["y"])


def _to_numpy(tensor):
    """A tensor as a float64 NumPy array (the weights and normalisation constants of the CasADi functions)."""
    return tensor.detach().cpu().double().numpy()


# =========================================================================== the 30 s window DeepONet

class WindowDeepONetToCasadi:
    """CasADi functions of a trained window DeepONet (_deepO_window_lib.DeepONetWindow), for the
    full-window MPC _deepOPC_full_window.FullWindowExactPathConOPC.

    The network predicts the 8 fields at any time tau in [0, 1] of the window (tau = t / window)
    and any axial position xi (stage 1: [0, 0.5], stage 2: [0.5, 1]):

        x_f(tau, xi) = mu_f + sigma_f * ( sum_k b_fk(x_0, w) phi_k(tau, xi) + c_f )

        x_0      the stored start profile, 16 (n + 1) values in the layout [stage][field][point]
                 (point 0 the stage inlet, points 1 .. n the model nodes); the branch sees the
                 points model.branch_index of it (all, or the downsampled ones)
        w        the signals of the window, a (5, W) matrix: column s = [F_EtOH, F_H2O, T_in,
                 P_in, Pe_scale] of second s
        b        branch output (8, p), divided by sqrt(p) as in DeepONetWindow.branch_coefficients

    Plant profile: the n model nodes of both stages without the inlets, 16 n values in the layout
    [stage][field][node] (the state of _physical_model.PhysicalModel(n)).

    Functions (CasADi, inputs are column vectors or matrices)
        coefficients(profile, signals) -> b (8, p)
        window(tau_eval, curvature=True) -> a Function (profile, signals, xi (J, 1)) ->
            (profiles (16 n, J) on the plant nodes at the J evaluation instants tau_eval,
             T (J, 1) at (tau_j, xi_j), dT/dxi (J, 1), d2T/dxi2 (J, 1) [with curvature]),
            all from ONE branch evaluation (the branch is differentiated once in the NLP)
        masked_window(tau_eval, seconds_per_move, curvature=True) -> the same Function, causal: an
            instant t in (m Ts, (m + 1) Ts] (Ts = seconds_per_move) is predicted from the signals
            with every second from (m + 1) Ts on replaced by the last second of move m, i.e. it sees
            only moves 0 .. m; one branch evaluation per move (5 for 30 s and 6 s moves), run in
            parallel threads (MX only). Assumes the signals are held within each move (as in the MPC)

    At the plant nodes the trunk is a constant matrix (evaluated once with float64 weights); the
    cold-spot terms contain the trunk as a function of xi_j (exact derivatives by automatic
    differentiation).

    symbol_type  "MX" (default) or "SX".
    """

    def __init__(self, model, symbol_type="MX"):
        if symbol_type not in ("SX", "MX"):
            raise ValueError("symbol_type must be 'SX' or 'MX'")
        self.symbol_type, self.model = symbol_type, model
        n = model.nodes_per_stage
        self.nodes_per_stage, self.window_seconds, self.basis_size = n, model.window_seconds, model.basis_size
        self.n_profile, self.n_plant = 16 * (n + 1), 16 * n

        # normalisation constants (float64): per value of the stored profile, then the branch points
        self.field_mean, self.field_std = _to_numpy(model.field_mean), _to_numpy(model.field_std)
        self.field_bias = _to_numpy(model.field_bias)
        self.branch_index = model.branch_index.cpu().numpy()
        profile_mean = np.tile(np.repeat(self.field_mean, n + 1), 2)
        profile_std = np.tile(np.repeat(self.field_std, n + 1), 2)
        self.branch_mean, self.branch_std = profile_mean[self.branch_index], profile_std[self.branch_index]
        self.signal_low, self.signal_high = _to_numpy(model.signal_low), _to_numpy(model.signal_high)

        # axial coordinates of the plant nodes (the stored points without the two stage inlets)
        stored_xi = axial_coordinates(n)
        self.plant_xi = np.concatenate([stored_xi[1:n + 1], stored_xi[n + 2:]])

        self.branch = TorchToCasadi(model.branch, symbol_type)
        self.trunk = TorchToCasadi(model.trunk, symbol_type)
        symbol = getattr(ca, symbol_type)
        self._profile = symbol.sym("profile", self.n_profile)
        self._signals = symbol.sym("signals", len(NETWORK_SIGNALS), self.window_seconds)
        self._b = self._coefficient_expression(self._profile, self._signals)
        self.coefficients = ca.Function("coefficients", [self._profile, self._signals], [self._b],
                                        ["profile", "signals"], ["b"])

    # ------------------------------------------------------------------ helpers

    def _coefficient_expression(self, profile, signals):
        """b (8, p) / sqrt(p): the branch of the scaled branch points and the scaled signals (second-major)."""
        W = self.window_seconds
        scaled_profile = (profile[self.branch_index.tolist()] - self.branch_mean) / self.branch_std
        low, high = ca.repmat(ca.DM(self.signal_low), 1, W), ca.repmat(ca.DM(self.signal_high), 1, W)
        scaled_signals = 2 * (signals - low) / (high - low) - 1
        # vec of the (5, W) matrix stacks second 0, second 1, ...: the order of PyTorch's flatten of (W, 5)
        output = self.branch.expression(ca.vertcat(scaled_profile, ca.vec(scaled_signals)))          # (8 p, 1)
        return ca.reshape(output, self.basis_size, 8).T / np.sqrt(self.basis_size)                 # row-wise view(8, p)

    def _fields_from_basis(self, coefficients, basis):
        """Fields at M points: b (8, p), phi (p, M) -> (8, M) in physical units."""
        return self.field_mean[:, None] + self.field_std[:, None] * (ca.mtimes(coefficients, basis)
                                                                     + self.field_bias[:, None])

    def trunk_values(self, tau, xi):
        """phi at fixed points: tau scalar, xi (M,) -> NumPy (p, M), with the float64 trunk weights."""
        trunk = copy.deepcopy(self.model.trunk).double().cpu()
        xi = np.atleast_1d(np.asarray(xi, float))
        coordinates = torch.as_tensor(np.stack([np.full_like(xi, tau), xi], axis=1))
        with torch.no_grad():
            return trunk(coordinates).numpy().T

    def plant_layout(self, values):
        """(8, 2 n) fields x [stage-1 nodes, stage-2 nodes] -> (16 n, 1) in the layout [stage][field][node]."""
        n = self.nodes_per_stage
        return ca.vertcat(ca.vec(values[:, :n].T), ca.vec(values[:, n:].T))

    # ------------------------------------------------------------------ the window function

    def plant_profile(self, stored_profile):
        """The plant profile (16 n,) of a stored profile (16 (n + 1),): the stage inlets removed (NumPy).
        (Used by the tests.)"""
        n = self.nodes_per_stage
        return np.asarray(stored_profile, float).reshape(2, 8, n + 1)[..., 1:].ravel()

    def window(self, tau_eval, curvature=True):
        """CasADi Function (profile, signals, xi (J, 1)) -> profiles (16 n, J), T, dT/dxi[, d2T/dxi2] (J, 1)
        at the evaluation instants tau_eval (J,) in [0, 1], from one branch evaluation (see the class)."""
        tau_eval = self._check_tau(tau_eval)
        return self._window_function(tau_eval, [self._b], np.zeros(len(tau_eval), int), curvature, "window")

    def masked_window(self, tau_eval, seconds_per_move, curvature=True):
        """The causal version of window (see the class): the instant t = tau W in (m Ts, (m + 1) Ts] uses
        the coefficients of the signals masked after move m (seconds >= (m + 1) Ts set to second (m + 1) Ts - 1).
        The M branch evaluations are one coefficients Function mapped over the M masked signal matrices
        (Function.map(M, "thread", M)), so the branches and their derivatives run in parallel (MX only)."""
        tau_eval = self._check_tau(tau_eval)
        W, Ts = self.window_seconds, int(seconds_per_move)
        if W % Ts:
            raise ValueError("seconds_per_move must divide the window")
        move = np.maximum(np.ceil(np.round(tau_eval * W, 9) / Ts).astype(int) - 1, 0)   # t in (m Ts, (m+1) Ts] -> m
        if self.symbol_type != "MX":
            raise ValueError("masked_window needs symbol_type 'MX' (the thread map)")
        M = W // Ts
        masked = []
        for m in range(M):
            last = (m + 1) * Ts - 1                                                    # last second of move m
            columns = [self._signals[:, k] for k in range(last + 1)] + [self._signals[:, last]] * (W - last - 1)
            masked.append(ca.horzcat(*columns))
        p = self.basis_size
        mapped = self.coefficients.map(M, "thread", M)(ca.repmat(self._profile, 1, M), ca.horzcat(*masked))
        coefficients = [mapped[:, m * p:(m + 1) * p] for m in range(M)]                   # (8, p) per move
        return self._window_function(tau_eval, coefficients, move, curvature, "masked_window")

    def _check_tau(self, tau_eval):
        tau_eval = np.atleast_1d(np.asarray(tau_eval, float))
        if tau_eval.min() < 0 or tau_eval.max() > 1:
            raise ValueError("the evaluation instants tau must lie in [0, 1]")
        return tau_eval

    def _window_function(self, tau_eval, coefficients, group, curvature, name):
        """The window Function of the class with the coefficients coefficients[group[j]] at instant j."""
        symbol = getattr(ca, self.symbol_type)
        profile, signals = self._profile, self._signals
        width = 2 * self.nodes_per_stage

        # profiles on the plant nodes at every evaluation instant: per coefficient set one constant basis matrix
        profile_columns = [None] * len(tau_eval)
        for g in np.unique(group):
            members = np.flatnonzero(group == g)
            basis = np.hstack([self.trunk_values(tau_eval[j], self.plant_xi) for j in members])    # (p, 2 n J_g)
            values = self._fields_from_basis(coefficients[g], ca.DM(basis))                         # (8, 2 n J_g)
            for position, j in enumerate(members):
                profile_columns[j] = self.plant_layout(values[:, position * width:(position + 1) * width])
        profiles = ca.horzcat(*profile_columns)

        # cold-spot terms: the temperature at (tau_j, xi_j) and its axial derivatives (one scalar symbol per instant)
        xi = [symbol.sym(f"xi_{j}") for j in range(len(tau_eval))]
        temperatures, slopes, curvatures = [], [], []
        for j, (tau, xi_j) in enumerate(zip(tau_eval, xi)):
            phi = self.trunk.expression(ca.vertcat(tau, xi_j))
            b = coefficients[group[j]]
            T = self.field_mean[7] + self.field_std[7] * (ca.mtimes(b[7, :], phi) + self.field_bias[7])
            slope = ca.jacobian(T, xi_j)
            temperatures.append(T)
            slopes.append(slope)
            if curvature:
                curvatures.append(ca.jacobian(slope, xi_j))
        outputs = [profiles, ca.vertcat(*temperatures), ca.vertcat(*slopes)]
        names = ["profiles", "T", "dT_dxi"]
        if curvature:
            outputs.append(ca.vertcat(*curvatures))
            names.append("d2T_dxi2")
        return ca.Function(name, [profile, signals, ca.vertcat(*xi)], outputs, ["profile", "signals", "xi"], names)


# =========================================================================== the one-second NARX

def narx_step_function(model, symbol_type="MX"):
    """CasADi Function narx_step(profile (16 (n + 1)), signals (5)) -> profile one second later, of a
    _narx_window_lib.NarxStep (scaling included; the network reads the profile at its input points)."""
    n = model.nodes_per_stage
    mean = np.tile(np.repeat(_to_numpy(model.field_mean), n + 1), 2)
    std = np.tile(np.repeat(_to_numpy(model.field_std), n + 1), 2)
    signal_low, signal_high = _to_numpy(model.signal_low), _to_numpy(model.signal_high)
    index = model.input_index.cpu().numpy()
    symbol = getattr(ca, symbol_type)
    profile, signals = symbol.sym("profile", 16 * (n + 1)), symbol.sym("signals", len(NETWORK_SIGNALS))
    scaled_profile = (profile[index.tolist()] - mean[index]) / std[index]
    scaled_signals = 2 * (signals - signal_low) / (signal_high - signal_low) - 1
    output = TorchToCasadi(model.mlp, symbol_type).expression(ca.vertcat(scaled_profile, scaled_signals))
    return ca.Function("narx_step", [profile, signals], [mean + std * output], ["profile", "signals"], ["profile_next"])


def narx_window_do_mpc_model(model, steps_per_move=6, symbol_type="MX", n_tvp=0):
    """Discrete-time do-mpc model of a one-second NarxStep for the NARX MPC.

    One model step = one input move of steps_per_move seconds: the NARX chained steps_per_move times
    with the input held. _x "profile" the stored profile (16 (n + 1), with the stage inlets), _u
    F_EtOH, F_H2O, T_in, P_in, _p Pe_scale, optional _tvp "p_tv" (n_tvp, 1). Returns the set-up model."""
    n = model.nodes_per_stage
    do_mpc_model = do_mpc.model.Model("discrete", symbol_type)
    profile = do_mpc_model.set_variable("_x", "profile", shape=(16 * (n + 1), 1))
    inputs = [do_mpc_model.set_variable("_u", name) for name in ("F_EtOH", "F_H2O", "T_in", "P_in")]
    Pe_scale = do_mpc_model.set_variable("_p", "Pe_scale")
    if n_tvp > 0:
        do_mpc_model.set_variable("_tvp", "p_tv", shape=(n_tvp, 1))
    step = narx_step_function(model, symbol_type)
    signals = ca.vertcat(*inputs, Pe_scale)
    profile_next = profile
    for _ in range(steps_per_move):                          # the input is held over the move
        profile_next = step(profile_next, signals)
    do_mpc_model.set_rhs("profile", profile_next)
    do_mpc_model.setup()
    return do_mpc_model
