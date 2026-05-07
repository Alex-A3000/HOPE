# -*- coding: utf-8 -*-
"""
Reusable functions for comparing R(tau) models across channels.

Import-safe by design: this file defines loaders, models, fit helpers, and plot
helpers, but does not run fits at import time.
"""

import os
import pickle
import warnings
from dataclasses import dataclass
from math import pi

import numpy as np
from joblib import Parallel, delayed
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq, least_squares

from hope import function_kaon as tb


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=IntegrationWarning)


ENSEMBLES = [
    ["B451", 500, 0.136981, 0.136409, 64, [10, 12, 14], 0.075, 32],
    ["B452", 400, 0.137045, 0.136378, 64, [10, 12, 14, 16], 0.075, 32],
    ["N450", 280, 0.137099, 0.136353, 128, [10, 12, 14, 16], 0.075, 48],
    ["N304", 420, 0.137079, 0.136665, 128, [15, 18, 21, 24], 0.049, 48],
    ["N305", 250, 0.137025, 0.136676, 128, [15, 18, 21, 24], 0.049, 48],
]

FMINV_TO_GEV = 1 / 5.068
KAPPA_HS = ["0.115000", "0.124500"]
CF = 4 / 3

MODEL_KINDS = ("tree", "one_loop", "mu_q")

CHANNEL_SPECS = {
    "even_im": {
        "mr": "im_eve",
        "br": "im_eve",
        "moment": "even",
        "q4_part": "even",
        "phase": -1j,
        "fit_range": (3, 7),
        "p0": (3.3e-2, 0.8),
        "bounds": ((0.01, 100.0), (0.0, 100.0)),
        "fit_role": "fk_mpsi",
        "title": r"$R_{\mathrm{even,Im}}(\tau)$",
        "filenames": {
            "tree": "EITx12.pickle",
            "one_loop": "EIO15x12.pickle",
            "mu_q": "EIQx12.pickle",
        },
    },
    "even_re": {
        "mr": "re_eve",
        "br": "re_eve",
        "moment": "even",
        "q4_part": "odd",
        "phase": 1j,
        "fit_range": (3, 7),
        "p0": (3.3e-2,),
        "bounds": ((-7 / 12, 10.0),),
        "fit_role": "a2",
        "title": r"$R_{\mathrm{even,Re}}(\tau)$",
        "filenames": {
            "tree": "ERTx12.pickle",
            "one_loop": "ERO15x12.pickle",
            "mu_q": "ERQx12.pickle",
        },
    },
    "odd_re": {
        "mr": "re_odd",
        "br": "re_odd",
        "moment": "odd",
        "q4_part": "odd",
        "phase": 1j,
        "fit_range": (3, 7),
        "p0": (3.3e-2,),
        "bounds": ((-100.0, 100.0),),
        "fit_role": "a1",
        "title": r"$R_{\mathrm{odd,Re}}(\tau)$",
        "filenames": {
            "tree": "ORT12.pickle",
            "one_loop": "ORO1512.pickle",
            "mu_q": "ORQ12.pickle",
        },
    },
    "odd_im": {
        "mr": "im_odd",
        "br": "im_odd",
        "moment": "odd",
        "q4_part": "even",
        "phase": -1j,
        "fit_range": (3, 7),
        "p0": (3.3e-2,),
        "bounds": ((-100.0, 100.0),),
        "fit_role": "a1",
        "title": r"$R_{\mathrm{odd,Im}}(\tau)$",
        "filenames": {
            "tree": "OIT12.pickle",
            "one_loop": "OIO1512.pickle",
            "mu_q": "OIQ12.pickle",
        },
    },
}


@dataclass(frozen=True)
class RunConfig:
    ensemble_index: int = 1
    heavy_index: int = 1
    ntau: int = 20
    channels: tuple = ("even_im", "even_re", "odd_re", "odd_im")
    model_kinds: tuple = MODEL_KINDS
    fit_ranges: dict = None
    mu_list: tuple = (2.0,)
    rlist: tuple = (1.0,)
    bsteps: int = 100
    n_jobs: int = 4
    quad_limit: int = 300
    quad_epsabs: float = 1e-7
    quad_epsrel: float = 1e-6
    x_dense_points: int = 40
    data_dir: str = "Vuv_fittingresults_16"
    output_dir: str = "OneLoopfitting2"


@dataclass
class Context:
    conf_name: str
    latt_space: float
    lx: int
    t_space: np.ndarray
    mr: dict
    br: dict
    ek: float
    p_square_3d: float
    q_square_3d: float
    q3: float
    pq_3d: float

    @property
    def a_gev_inv(self):
        return self.latt_space / FMINV_TO_GEV


@dataclass
class ChannelFitResults:
    tree: object = None
    one_loop: dict = None
    mu_q: dict = None

    def __post_init__(self):
        if self.one_loop is None:
            self.one_loop = {}
        if self.mu_q is None:
            self.mu_q = {}


@dataclass
class AllFitResults:
    ctx: Context
    config: RunConfig
    channels: dict


def load_context(config):
    row = ENSEMBLES[config.ensemble_index]
    conf_name = row[0]
    latt_space = row[6]
    lx = row[7]
    t_space = np.linspace(0, config.ntau - 1, config.ntau)

    fname = os.path.join(
        config.data_dir,
        f"{conf_name}_Rconstfit_KappaHs{KAPPA_HS}.pickle",
    )
    with open(fname, "rb") as f:
        out = pickle.load(f)

    op_name = os.path.join("kaon_result", conf_name + "GEVP_OP_fitting_result.pickle")
    with open(op_name, "rb") as f:
        fitting_result = pickle.load(f)

    opfit = fitting_result["exponential"]
    ek = opfit[1].best_fit.res[0]

    p_square_3d = 2 * np.pi / lx * 2 * np.pi / lx
    q_square_3d = (1 + 1 / 4) * 2 * np.pi / lx * 2 * np.pi / lx
    q3 = 2 * np.pi / lx
    pq_3d = -0.5 * 2 * np.pi / lx * 2 * np.pi / lx

    return Context(
        conf_name=conf_name,
        latt_space=latt_space,
        lx=lx,
        t_space=t_space,
        mr=out["MR"],
        br=out["BR"],
        ek=ek,
        p_square_3d=p_square_3d,
        q_square_3d=q_square_3d,
        q3=q3,
        pq_3d=pq_3d,
    )


def channel_data(ctx, channel, h):
    spec = CHANNEL_SPECS[channel]
    return np.array(ctx.mr[spec["mr"]][h]), np.array(ctx.br[spec["br"]][h])[:, :]


def channel_fit_range(config, channel):
    if config.fit_ranges is not None and channel in config.fit_ranges:
        return config.fit_ranges[channel]
    return CHANNEL_SPECS[channel]["fit_range"]


def fit_real(values):
    values = np.asarray(values)
    return values.real.astype(float, copy=False)


def beta_coeffs(nf):
    beta0 = 11 - 2 / 3 * nf
    beta1 = 102 - 38 / 3 * nf
    beta2 = 2857 / 2 - 5033 / 18 * nf + 325 / 54 * nf**2
    return beta0, beta1, beta2


def running_alpha_s(mu, Lambda=0.288, nf=4):
    beta0, beta1, beta2 = beta_coeffs(nf)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        L = np.log(mu**2 / Lambda**2)
        logL = np.log(L)
        term1 = 1
        term2 = -(beta1 / beta0**2) * logL / L
        term3 = (1 / (beta0**2 * L**2)) * (
            (beta1 / beta0) ** 2 * (logL**2 - logL - 1) + beta2 / beta0
        )
        return (4 * np.pi / (beta0 * L)) * (term1 + term2 + term3)


def gegenbauer(mu1, n, mu2=2):
    ratio = running_alpha_s(mu1) / running_alpha_s(mu2)
    beta = 11 - 2 * 4 / 3
    harmonic = sum(i**-1 for i in range(2, n + 2))
    gamma = 4 / 3 * (1 - 2 / (n + 1) / (n + 2) + 4 * harmonic)
    return ratio ** (gamma / beta)


def running_mass_ratio(mu, gamma0=8.0, mu0=2.0, nf=4, Lambda=0.288):
    beta0, _, _ = beta_coeffs(nf)
    exponent = gamma0 / (2.0 * beta0)
    a_mu = running_alpha_s(mu, Lambda=Lambda, nf=nf)
    a_mu0 = running_alpha_s(mu0, Lambda=Lambda, nf=nf)
    return (a_mu / a_mu0) ** exponent


def omega_power(order_n, pq, q2):
    return (2 * pq / q2) ** order_n


def Mmoment2Gmoment(M, n=2, inv=False):
    if n == 1 and inv is False:
        return 5 / 3 * M
    if n == 1 and inv is True:
        return 3 / 5 * M
    if n == 2 and inv is False:
        return 7 / 12 * (5 * M - 1)
    if n == 2 and inv is True:
        return 1 / 5 * (12 / 7 * M + 1)
    if n == 3 and inv is False:
        return 21 / 4 * (-3 / 7 * M[0] + M[1])
    if n == 3 and inv is True:
        return 9 / 35 * M[0] + 4 / 21 * M[1]
    raise ValueError(f"Unsupported moment conversion: n={n}, inv={inv}")


def moment_role_to_mellin(role, value):
    if role == "a1":
        return Mmoment2Gmoment(value, n=1, inv=True)
    if role == "a2":
        return Mmoment2Gmoment(value, n=2, inv=True)
    raise ValueError(f"Unknown moment role: {role}")


def moment_role_label(role):
    if role == "a1":
        return "M_1"
    if role == "a2":
        return "M_2"
    raise ValueError(f"Unknown moment role: {role}")


class MuSolver:
    """Cached solver for mu(q4, mphi) in the mu=R Q prescription."""

    def __init__(self, ctx, R, Lambda=0.288, nf=4):
        self.ctx = ctx
        self.R = float(R)
        self.Lambda = Lambda
        self.nf = nf
        self.min_mu = Lambda * 1.05
        self.cache = {}

    def solve(self, q4, mphi_2gev):
        if np.ndim(q4) > 0:
            return np.array([self.solve(q4_i, mphi_2gev) for q4_i in q4])

        q4 = complex(q4)
        key = self._cache_key(q4, mphi_2gev)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        mu = self._solve_fixed_point(q4, float(mphi_2gev))
        if mu is None:
            if abs(q4.imag) < 1e-13:
                mu = self._solve_real(q4.real, float(mphi_2gev))
            else:
                mu = self._solve_complex(q4, float(mphi_2gev))

        self.cache[key] = mu
        return mu

    def _cache_key(self, q4, mphi_2gev):
        q4_sq = q4 * q4
        return (
            round(q4_sq.real, 12),
            round(q4_sq.imag, 12),
            round(float(mphi_2gev), 10),
        )

    def _mu_equation(self, mu, q4, mphi_2gev):
        ratio = running_mass_ratio(mu, nf=self.nf, Lambda=self.Lambda)
        q2 = q4**2 + self.ctx.q_square_3d + mphi_2gev**2 * ratio**2
        return mu**2 * self.ctx.a_gev_inv**2 - self.R**2 * q2

    def _solve_fixed_point(self, q4, mphi_2gev, max_iter=10):
        mu = self.R * np.sqrt(q4**2 + self.ctx.q_square_3d + mphi_2gev**2) / self.ctx.a_gev_inv
        if not np.isfinite(mu.real) or not np.isfinite(mu.imag):
            return None
        if mu.real < self.min_mu:
            mu = self.min_mu + 1j * mu.imag

        for _ in range(max_iter):
            ratio = running_mass_ratio(mu, nf=self.nf, Lambda=self.Lambda)
            next_mu = (
                self.R
                * np.sqrt(q4**2 + self.ctx.q_square_3d + mphi_2gev**2 * ratio**2)
                / self.ctx.a_gev_inv
            )
            if not np.isfinite(next_mu.real) or not np.isfinite(next_mu.imag):
                return None
            if next_mu.real < self.min_mu:
                next_mu = self.min_mu + 1j * next_mu.imag
            if abs(next_mu - mu) <= 1e-9 * max(1.0, abs(next_mu)):
                mu = next_mu
                break
            mu = next_mu

        residual = self._mu_equation(mu, q4, mphi_2gev)
        scale = max(1.0, abs(mu**2 * self.ctx.a_gev_inv**2))
        if np.isfinite(residual.real) and np.isfinite(residual.imag) and abs(residual) / scale < 1e-7:
            return mu
        return None

    def _solve_real(self, q4, mphi_2gev):
        def residual(mu):
            value = self._mu_equation(mu, q4, mphi_2gev)
            return float(np.real(value))

        lower = self.min_mu
        upper = max(
            2.0,
            abs(self.R) * np.sqrt(q4**2 + self.ctx.q_square_3d + mphi_2gev**2) / self.ctx.a_gev_inv * 2,
            lower * 2,
        )
        f_lower = residual(lower)
        for _ in range(40):
            f_upper = residual(upper)
            if np.isfinite(f_lower) and np.isfinite(f_upper) and f_lower * f_upper <= 0:
                return brentq(residual, lower, upper, xtol=1e-10, rtol=1e-10, maxiter=80)
            upper *= 2
        return self._solve_complex(q4 + 0j, mphi_2gev).real

    def _solve_complex(self, q4, mphi_2gev):
        guess = self.R * np.sqrt(q4**2 + self.ctx.q_square_3d + mphi_2gev**2) / self.ctx.a_gev_inv
        x0 = [max(float(np.real(guess)), self.min_mu), float(np.imag(guess))]

        def residual(z):
            mu = z[0] + 1j * z[1]
            value = self._mu_equation(mu, q4, mphi_2gev)
            if not np.isfinite(value.real) or not np.isfinite(value.imag):
                return [1e20, 1e20]
            return [value.real, value.imag]

        sol = least_squares(
            residual,
            x0,
            bounds=([self.min_mu, -np.inf], [np.inf, np.inf]),
            max_nfev=120,
            xtol=1e-9,
            ftol=1e-9,
            gtol=1e-9,
        )
        return sol.x[0] + 1j * sol.x[1]


class ChannelModel:
    def __init__(self, ctx, config, channel, kind, scale_value=None, base_params=None):
        self.ctx = ctx
        self.config = config
        self.channel = channel
        self.spec = CHANNEL_SPECS[channel]
        self.kind = kind
        self.scale_value = scale_value
        self.base_params = None if base_params is None else np.asarray(base_params, dtype=float)
        self.mu_solver = MuSolver(ctx, scale_value) if kind == "mu_q" else None

    def __call__(self, taus, *a):
        if self.config.n_jobs == 1:
            results = [self.c_integrand(tau, 1, *a) for tau in taus]
        else:
            results = Parallel(n_jobs=self.config.n_jobs, prefer="threads")(
                delayed(self.c_integrand)(tau, 1, *a) for tau in taus
            )
        return fit_real(np.array(results) * self.spec["phase"])

    def c_integrand(self, tau, q_abs, *a):
        def integrand_1(q4):
            return np.exp(1j * q4 * tau) * self.q4_projected(q4, *a)

        result_1 = self.complex_quad(integrand_1, -q_abs, q_abs)

        def integrand_2(q4):
            return np.exp(-q4 * tau) * self.q4_projected(q_abs + 1j * q4, *a)

        def integrand_3(q4):
            return np.exp(-q4 * tau) * self.q4_projected(-q_abs + 1j * q4, *a)

        result_2 = self.complex_quad(integrand_2, 0, np.inf)
        result_3 = self.complex_quad(integrand_3, 0, np.inf)

        return (
            result_1
            + 1j * np.exp(1j * q_abs * tau) * result_2
            - 1j * np.exp(-1j * q_abs * tau) * result_3
        ) / (2 * np.pi)

    def complex_quad(self, func, lower, upper):
        opts = {
            "limit": self.config.quad_limit,
            "epsabs": self.config.quad_epsabs,
            "epsrel": self.config.quad_epsrel,
        }
        real_part = quad(lambda x: np.real(func(x)), lower, upper, **opts)[0]
        imag_part = quad(lambda x: np.imag(func(x)), lower, upper, **opts)[0]
        return real_part + 1j * imag_part

    def q4_projected(self, q4, *a):
        plus = self.loop_value(q4, *a)
        minus = self.loop_value(-q4, *a)
        if self.spec["q4_part"] == "even":
            return (plus + minus) / 2
        return (plus - minus) / 2

    def loop_value(self, q4, *a):
        f_m, m_phi_2gev, moment = self.params_for_loop(*a)
        mu = self.mu_for_q4(q4, m_phi_2gev)
        m_phi = m_phi_2gev * running_mass_ratio(mu)
        alpha_s = running_alpha_s(mu)

        pq = 1j * q4 * self.ctx.ek - self.ctx.pq_3d
        p_square = self.ctx.ek**2 - self.ctx.p_square_3d
        q_square = -q4**2 - self.ctx.q_square_3d
        q2 = -q_square + m_phi**2
        tau = -q_square / q2

        if self.spec["moment"] == "even":
            return self.even_value(f_m, moment, pq, p_square, q_square, q2, mu, tau, alpha_s)
        return self.odd_value(f_m, moment, pq, p_square, q_square, q2, mu, tau, alpha_s)

    def params_for_loop(self, *a):
        if self.spec["fit_role"] == "fk_mpsi":
            f_m, m_phi_2gev = a[0], a[1]
            moment = None
        else:
            if self.base_params is None:
                raise ValueError(f"{self.channel} requires base fk and mpsi from even_im.")
            f_m, m_phi_2gev = self.base_params[:2]
            moment = a[0]
        return f_m, m_phi_2gev, moment

    def mu_for_q4(self, q4, m_phi_2gev):
        if self.kind == "mu_q":
            return self.mu_solver.solve(q4, m_phi_2gev)
        if self.kind in ("tree", "one_loop"):
            return 2.0 if self.kind == "tree" else float(self.scale_value)
        raise ValueError(f"Unknown model kind: {self.kind}")

    def even_value(self, f_m, mom2, pq, p_square, q_square, q2, mu, tau, alpha_s):
        omega2 = omega_power(2, pq, q2)
        if mom2 is None:
            if self.kind == "one_loop":
                mom2 = -7 / 12 / gegenbauer(mu, 2)
            else:
                mom2 = -7 / 12

        if self.kind == "tree":
            leading = gegenbauer(2.0, 0)
            moment2 = (
                (1 / 2) ** 2
                * 1
                / 5
                * (12 / 7 * gegenbauer(2.0, 2) * mom2 + gegenbauer(2.0, 0))
                * omega2
            )
            return 2 * 1j * self.ctx.ek * self.ctx.q3 * f_m / q2 * (leading + moment2)

        leading = gegenbauer(mu, 0) * self.cw0(q2, mu, tau, omega2, alpha_s)
        moment2 = (
            1
            / 5
            * (12 / 7 * gegenbauer(mu, 2) * mom2 + gegenbauer(mu, 0))
            * omega2
            * self.cw2(q2, mu, tau, alpha_s)
            * (1 - p_square * q_square / (6 * pq**2))
        )
        return 4 * 1j * self.ctx.ek * self.ctx.q3 * f_m / q2 * (leading + moment2)

    def odd_value(self, f_m, mom1, pq, p_square, q_square, q2, mu, tau, alpha_s):
        omega1 = omega_power(1, pq, q2)
        omega2 = omega_power(2, pq, q2)
        omega3 = omega_power(3, pq, q2)

        if self.kind == "one_loop":
            mom3 = -27 / 20 * mom1 / gegenbauer(mu, 3) * gegenbauer(mu, 1)
        else:
            mom3 = -27 / 20 * mom1

        if self.kind == "tree":
            mu_tree = 2.0
            alpha_tree = running_alpha_s(mu_tree)
            term1 = (
                (1 / 2)
                * 3
                / 5
                * gegenbauer(mu_tree, 1)
                * mom1
                * omega1
                * self.cw1(q2, mu_tree, tau, omega2, alpha_tree)
            )
            term3 = (
                (1 / 2) ** 3
                * (4 / 21 * gegenbauer(mu_tree, 3) * mom3 + 9 / 35 * gegenbauer(mu_tree, 1) * mom1)
                * omega3
            )
            return 2 * 1j * self.ctx.ek * self.ctx.q3 * f_m / q2 * (term1 + term3)

        term1 = (
            3
            / 5
            * gegenbauer(mu, 1)
            * mom1
            * omega1
            * self.cw1(q2, mu, tau, omega2, alpha_s)
        )
        term3 = (
            (4 / 21 * gegenbauer(mu, 3) * mom3 + 9 / 35 * gegenbauer(mu, 1) * mom1)
            * omega3
            * self.cw3(q2, mu, tau, alpha_s)
            * (1 - 3 * p_square * q_square / (8 * pq**2))
        )
        return 4 * 1j * self.ctx.ek * self.ctx.q3 * f_m / q2 * (term1 + term3)

    def cw0(self, q2, mu, tau, omega2, alpha_s):
        log_term = np.log(mu**2 * self.ctx.a_gev_inv**2 / q2)
        term1 = 1 / 2
        term2 = alpha_s * CF / (4 * pi) * (144 * (tau - 1) - 5 * omega2) / 48 * log_term
        term3 = alpha_s * CF / (4 * pi) * (1 / (96 * tau**4)) * (
            48 * (8 * tau - 11) * tau**4
            - 2
            * (tau - 1) ** 2
            * (144 * tau**3 + (5 * tau * (tau + 2) - 9) * omega2)
            * np.log(1 - tau)
            + (tau * (2 * (13 - 6 * tau) * tau - 47) + 18) * tau * omega2
        )
        return term1 + term2 + term3

    def cw1(self, q2, mu, tau, omega2, alpha_s):
        log_term = np.log(mu**2 * self.ctx.a_gev_inv**2 / q2)
        term1 = 1 / 4
        term2 = alpha_s * CF / (4 * pi) * (160 * (9 * tau - 7) - 33 * omega2) / 480 * log_term
        term3 = alpha_s * CF / (4 * pi) * (1 / (960 * tau**5)) * (
            80 * (tau * (tau * (48 * tau - 43) - 7) - 2) * tau**3
            - 2
            * (tau - 1) ** 2
            * (
                80 * (tau * (18 * tau + 5) + 1) * tau**2
                + 3 * (tau * (11 * tau * (tau + 2) - 7) - 16) * omega2
            )
            * np.log(1 - tau)
            + (96 - tau * (tau * (2 * tau * (48 * tau - 77) + 163) + 102)) * tau * omega2
        )
        return term1 + term2 + term3

    def cw2(self, q2, mu, tau, alpha_s):
        log_term = np.log(mu**2 * self.ctx.a_gev_inv**2 / q2)
        term1 = 1 / 8
        term2 = alpha_s * CF / (4 * pi) * (108 * tau - 83) / 48 * log_term
        term3 = alpha_s * CF / (4 * pi) * (1 / (96 * tau**4)) * (
            tau * (tau * (2 * tau * (6 * tau * (24 * tau - 17) - 17) - 17) - 18)
            - 2
            * (tau - 1) ** 2
            * (tau * (tau * (108 * tau + 47) + 22) + 9)
            * np.log(1 - tau)
        )
        return term1 + term2 + term3

    def cw3(self, q2, mu, tau, alpha_s):
        log_term = np.log(mu**2 * self.ctx.a_gev_inv**2 / q2)
        term1 = 1 / 16
        term2 = alpha_s * CF / (4 * pi) * (720 * tau - 563) / 480 * log_term
        term3 = alpha_s * CF / (4 * pi) * (1 / (960 * tau**5)) * (
            tau * (tau * (tau * (2 * tau * (32 * tau * (30 * tau - 19) - 93) - 113) - 42) - 144)
            - 2
            * (tau - 1) ** 2
            * (tau * (tau * (tau * (720 * tau + 383) + 226) + 129) + 72)
            * np.log(1 - tau)
        )
        return term1 + term2 + term3


def model_filename(ctx, h, channel, kind, value=None, output_dir="OneLoopfitting2"):
    decimals = 1 if channel == "even_im" else 2
    if kind == "tree":
        tag = ""
    elif kind == "one_loop":
        tag = f"_mu{value:.{decimals}f}".replace(".", "p")
    elif kind == "mu_q":
        tag = f"_R{value:.{decimals}f}".replace(".", "p")
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    return os.path.join(
        output_dir,
        ctx.conf_name + str(KAPPA_HS[h]) + tag + CHANNEL_SPECS[channel]["filenames"][kind],
    )


def enabled_model_kinds(config):
    return tuple(kind for kind in MODEL_KINDS if kind in config.model_kinds)


def fit_one_model(model, ctx, config, channel, fit_data, fit_data_b):
    spec = CHANNEL_SPECS[channel]
    ini, fin = channel_fit_range(config, channel)
    return tb.Fit_cov(
        model,
        ctx.t_space[ini:fin],
        fit_data[ini:fin],
        fit_data_b[ini:fin],
        p0=list(spec["p0"]),
        bounds=list(spec["bounds"]),
        bsteps=config.bsteps,
        maxfev=1e7,
    )


def fit_channel_models(ctx, config, channel, base_results=None):
    h = config.heavy_index
    fit_data, fit_data_b = channel_data(ctx, channel, h)
    out = ChannelFitResults()
    os.makedirs(config.output_dir, exist_ok=True)
    model_kinds = enabled_model_kinds(config)

    if CHANNEL_SPECS[channel]["fit_role"] == "fk_mpsi":
        tree_base = None
        one_loop_base = {}
        mu_q_base = {}
    else:
        if base_results is None:
            raise ValueError(f"{channel} needs even_im base fits.")
        tree_base = base_results.tree.res[:2] if "tree" in model_kinds else None
        one_loop_base = (
            {mu: base_results.one_loop[mu].res[:2] for mu in config.mu_list}
            if "one_loop" in model_kinds
            else {}
        )
        mu_q_base = (
            {R: base_results.mu_q[R].res[:2] for R in config.rlist}
            if "mu_q" in model_kinds
            else {}
        )

    if "tree" in model_kinds:
        tree_model = ChannelModel(ctx, config, channel, "tree", scale_value=2.0, base_params=tree_base)
        out.tree = fit_one_model(tree_model, ctx, config, channel, fit_data, fit_data_b)
        with open(model_filename(ctx, h, channel, "tree", output_dir=config.output_dir), "wb") as file:
            pickle.dump(out.tree, file)

    if "one_loop" in model_kinds:
        for mu in config.mu_list:
            model = ChannelModel(
                ctx,
                config,
                channel,
                "one_loop",
                scale_value=mu,
                base_params=one_loop_base.get(mu) if CHANNEL_SPECS[channel]["fit_role"] != "fk_mpsi" else None,
            )
            fit = fit_one_model(model, ctx, config, channel, fit_data, fit_data_b)
            with open(model_filename(ctx, h, channel, "one_loop", mu, config.output_dir), "wb") as file:
                pickle.dump(fit, file)
            out.one_loop[mu] = fit

    if "mu_q" in model_kinds:
        for R in config.rlist:
            model = ChannelModel(
                ctx,
                config,
                channel,
                "mu_q",
                scale_value=R,
                base_params=mu_q_base.get(R) if CHANNEL_SPECS[channel]["fit_role"] != "fk_mpsi" else None,
            )
            fit = fit_one_model(model, ctx, config, channel, fit_data, fit_data_b)
            with open(model_filename(ctx, h, channel, "mu_q", R, config.output_dir), "wb") as file:
                pickle.dump(fit, file)
            out.mu_q[R] = fit
            print(f"{channel}, mu=RQ cache points for R={R}: {len(model.mu_solver.cache)}")

    return out


def fit_all_channels(config):
    ctx = load_context(config)
    results = {}

    if "even_im" in config.channels:
        results["even_im"] = fit_channel_models(ctx, config, "even_im")

    base = results.get("even_im")
    if base is None:
        base = load_channel_results(ctx, config, "even_im")
        results["even_im"] = base

    for channel in config.channels:
        if channel == "even_im":
            continue
        results[channel] = fit_channel_models(ctx, config, channel, base_results=base)

    return AllFitResults(ctx=ctx, config=config, channels=results)


def load_channel_results(ctx, config, channel):
    h = config.heavy_index
    out = ChannelFitResults()
    model_kinds = enabled_model_kinds(config)

    if "tree" in model_kinds:
        with open(model_filename(ctx, h, channel, "tree", output_dir=config.output_dir), "rb") as file:
            out.tree = pickle.load(file)

    if "one_loop" in model_kinds:
        for mu in config.mu_list:
            with open(model_filename(ctx, h, channel, "one_loop", mu, config.output_dir), "rb") as file:
                out.one_loop[mu] = pickle.load(file)

    if "mu_q" in model_kinds:
        for R in config.rlist:
            with open(model_filename(ctx, h, channel, "mu_q", R, config.output_dir), "rb") as file:
                out.mu_q[R] = pickle.load(file)

    return out


def load_all_channel_results(config):
    ctx = load_context(config)
    channels_to_load = list(config.channels)
    if "even_im" not in channels_to_load:
        channels_to_load.insert(0, "even_im")
    return AllFitResults(
        ctx=ctx,
        config=config,
        channels={channel: load_channel_results(ctx, config, channel) for channel in channels_to_load},
    )


def fit_label(channel, title, fit_obj):
    role = CHANNEL_SPECS[channel]["fit_role"]
    parts = [title, rf"$\chi^2$: {fit_obj.chi.real:.3f}"]

    if role == "fk_mpsi":
        fk_err = tb.Bootstrap_erro(fit_obj.boots_res[:, 0])
        mpsi_err = tb.Bootstrap_erro(fit_obj.boots_res[:, 1])
        parts.append(rf"$f_K$: {fit_obj.res[0]:.3e} $\pm$ {fk_err:.3e}")
        parts.append(rf"$m_{{\Psi}}$: {fit_obj.res[1]:.3e} $\pm$ {mpsi_err:.3e}")
    else:
        mellin_value = moment_role_to_mellin(role, fit_obj.res[0])
        mellin_boots = moment_role_to_mellin(role, fit_obj.boots_res[:, 0])
        mellin_err = tb.Bootstrap_erro(mellin_boots)
        parts.append(
            rf"${moment_role_label(role)}$: {mellin_value:.3e} $\pm$ {mellin_err:.3e}"
        )

    return "\n".join(parts)


def add_fit_to_axis(ax, x_data, x_dense, fit_obj, model, label, alpha=0.15):
    mean_dense = model(x_dense, *fit_obj.res)
    mean_data = model(x_data, *fit_obj.res)
    band_vals = np.array([model(x_dense, *pars) for pars in fit_obj.boots_res])
    band_err = tb.Bootstrap_erro(band_vals, 0)

    line = ax.plot(x_dense, mean_dense, linewidth=2, label=label)[0]
    ax.fill_between(
        x_dense,
        mean_dense - band_err,
        mean_dense + band_err,
        alpha=alpha,
        color=line.get_color(),
    )
    ax.plot(x_data, mean_data, linestyle="", marker="x", ms=5, color=line.get_color())


def model_for_plot(ctx, config, channel, kind, value, base_fit=None):
    base_params = None
    if CHANNEL_SPECS[channel]["fit_role"] != "fk_mpsi":
        base_params = base_fit.res[:2]
    return ChannelModel(ctx, config, channel, kind, scale_value=value, base_params=base_params)


def plot_channel_comparison(results, channel, save=True, show=True):
    import matplotlib.pyplot as plt

    ctx = results.ctx
    config = results.config
    h = config.heavy_index
    channel_results = results.channels[channel]
    base_results = results.channels["even_im"]
    fit_data, fit_data_b = channel_data(ctx, channel, h)
    x_data = np.array(ctx.t_space)
    x_dense = np.linspace(x_data[0], x_data[-1], config.x_dense_points)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.grid(color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_title(f"{CHANNEL_SPECS[channel]['title']} for {ctx.conf_name}")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$R(\tau)$")

    ax.errorbar(
        x_data,
        fit_data,
        yerr=tb.Bootstrap_erro(fit_data_b, 1),
        linestyle="",
        marker="s",
        ms=4,
        capsize=3,
        color="black",
        label="data",
    )

    if channel_results.tree is not None:
        tree_base = None if channel == "even_im" else base_results.tree
        tree_model = model_for_plot(ctx, config, channel, "tree", 2.0, tree_base)
        add_fit_to_axis(
            ax,
            x_data,
            x_dense,
            channel_results.tree,
            tree_model,
            fit_label(channel, "Tree", channel_results.tree),
            alpha=0.20,
        )

    for mu in sorted(channel_results.one_loop):
        base_fit = None if channel == "even_im" else base_results.one_loop[mu]
        fit_obj = channel_results.one_loop[mu]
        model = model_for_plot(ctx, config, channel, "one_loop", mu, base_fit)
        add_fit_to_axis(
            ax,
            x_data,
            x_dense,
            fit_obj,
            model,
            fit_label(channel, rf"1-loop, $\mu={mu:.2f}$", fit_obj),
            alpha=0.15,
        )

    for R in sorted(channel_results.mu_q):
        base_fit = None if channel == "even_im" else base_results.mu_q[R]
        fit_obj = channel_results.mu_q[R]
        model = model_for_plot(ctx, config, channel, "mu_q", R, base_fit)
        add_fit_to_axis(
            ax,
            x_data,
            x_dense,
            fit_obj,
            model,
            fit_label(channel, rf"1-loop, $\mu=RQ$, $R={R:.2f}$", fit_obj),
            alpha=0.15,
        )

    leg = ax.legend(loc="best", fontsize=8)
    for text, handle in zip(leg.get_texts(), leg.legend_handles):
        try:
            text.set_color(handle.get_color())
        except Exception:
            pass

    plt.tight_layout()

    plot_path = os.path.join(
        config.output_dir,
        f"{ctx.conf_name}{KAPPA_HS[h]}_{channel}_model_comparison.png",
    )
    if save:
        os.makedirs(config.output_dir, exist_ok=True)
        fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        print(f"Saved plot: {plot_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return plot_path


def plot_all_channel_comparisons(results, save=True, show=True):
    paths = {}
    for channel in results.config.channels:
        if channel in results.channels:
            paths[channel] = plot_channel_comparison(results, channel, save=save, show=show)
    return paths


# Backward-compatible names for the first helper version.
def fit_even_im_models(config):
    ctx = load_context(config)
    return fit_channel_models(ctx, config, "even_im")


def load_even_im_fit_results(config):
    ctx = load_context(config)
    return load_channel_results(ctx, config, "even_im")


def plot_even_im_comparison(results, save=True, show=True):
    if isinstance(results, ChannelFitResults):
        config = RunConfig(channels=("even_im",))
        ctx = load_context(config)
        results = AllFitResults(ctx=ctx, config=config, channels={"even_im": results})
    return plot_channel_comparison(results, "even_im", save=save, show=show)
