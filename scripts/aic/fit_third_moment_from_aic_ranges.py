# -*- coding: utf-8 -*-
"""
Fast third-moment fits using the already selected AIC best-fit ranges.

This does not rescan AIC windows.  For each ensemble/heavy mass it loads the
existing R=1, mu=Q AIC pickle, reuses that channel's best_subset as the fit
range, and refits the odd channel with two free Gegenbauer parameters
(`mom1`, `mom3`).  The plotted value is the Mellin moment <xi^3>.
"""

import csv
import os
import pickle
import sys
import warnings
from dataclasses import dataclass

import numpy as np


SAVE_PLOTS = True
SHOW_PLOTS = False
# Set this to True after changing the AIC pickles or input data.
REFIT_EXISTING = False

DATA_DIR = "Vuv_fittingresults"
OUTPUT_ROOT = "OneLoopfitting2"
AIC_DIR = os.path.join(OUTPUT_ROOT, "AIC_PLOT")
FIT_OUTPUT_DIR = os.path.join(OUTPUT_ROOT, "AIC_THIRD_MOMENT")
SUMMARY_DIR = os.path.join(OUTPUT_ROOT, "AIC_SUMMARY")

MODEL_TAG = "R1p00"
BSTEP = 10
N_JOBS = 12

# The main third-moment plot uses odd_im; odd_re is written separately.
TARGET_CHANNELS = ("odd_im", "odd_re")

ADD_PRELIMINARY_WATERMARK = True

ENSEMBLE_COLORS = {
    "B451": "tab:blue",
    "B452": "tab:orange",
    "N450": "tab:green",
    "N304": "tab:red",
    "N305": "0.55",
}

HEAVY_MARKERS = {
    "0.115000": "o",
    "0.124500": "^",
}

HEAVY_X_OFFSETS = {
    "0.115000": -6.0e-5,
    "0.124500": 6.0e-5,
}


if not SHOW_PLOTS:
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt

import function_kaon as tb
from diffR_functions import (
    CHANNEL_SPECS,
    ENSEMBLES,
    FMINV_TO_GEV,
    KAPPA_HS,
    ChannelModel,
    Mmoment2Gmoment,
    RunConfig,
    channel_data,
    channel_fit_range,
    gegenbauer,
    load_context,
    omega_power,
    running_alpha_s,
)

warnings.filterwarnings(
    "ignore",
    message="Unable to import Axes3D.*",
    category=UserWarning,
)


def install_numpy_pickle_compat():
    """Allow NumPy 2.x pickles to load in NumPy 1.x environments."""
    try:
        import numpy.core as numpy_core
        import numpy.core._multiarray_umath as numpy_core_multiarray_umath
        import numpy.core.multiarray as numpy_core_multiarray
        import numpy.core.numeric as numpy_core_numeric
        import numpy.core.umath as numpy_core_umath
    except Exception:
        return

    if not hasattr(np, "_core"):
        setattr(np, "_core", numpy_core)

    sys.modules.setdefault("numpy._core", numpy_core)
    sys.modules.setdefault("numpy._core._multiarray_umath", numpy_core_multiarray_umath)
    sys.modules.setdefault("numpy._core.multiarray", numpy_core_multiarray)
    sys.modules.setdefault("numpy._core.numeric", numpy_core_numeric)
    sys.modules.setdefault("numpy._core.umath", numpy_core_umath)


install_numpy_pickle_compat()


@dataclass
class AICScanResult:
    channel: str
    kind: str
    value: float | None
    best_fit: object
    best_range: tuple
    best_subset: list
    all_results: list
    all_chi_square: list
    all_log_aic: list
    all_rel_aic: list
    all_ranges: list
    all_subsets: list


class AICUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "AICScanResult" and module in ("__main__", "AIC_plot"):
            return AICScanResult
        if module == "function_kaon" and name == "Pair":
            return tb.Pair
        return super().find_class(module, name)


class ThirdMomentChannelModel(ChannelModel):
    """Odd-channel model with mom3 free instead of tied to mom1."""

    def params_for_loop(self, *a):
        if self.base_params is None:
            raise ValueError(f"{self.channel} requires base fk and mpsi from even_im.")
        if len(a) != 2:
            raise ValueError("Third-moment fits expect two parameters: mom1, mom3.")

        f_m, m_phi_2gev = self.base_params[:2]
        return f_m, m_phi_2gev, (a[0], a[1])

    def odd_value(self, f_m, moments, pq, p_square, q_square, q2, mu, tau, alpha_s):
        mom1, mom3 = moments
        omega1 = omega_power(1, pq, q2)
        omega2 = omega_power(2, pq, q2)
        omega3 = omega_power(3, pq, q2)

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
                * (
                    4 / 21 * gegenbauer(mu_tree, 3) * mom3
                    + 9 / 35 * gegenbauer(mu_tree, 1) * mom1
                )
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
            (
                4 / 21 * gegenbauer(mu, 3) * mom3
                + 9 / 35 * gegenbauer(mu, 1) * mom1
            )
            * omega3
            * self.cw3(q2, mu, tau, alpha_s)
            * (1 - 3 * p_square * q_square / (8 * pq**2))
        )
        return 4 * 1j * self.ctx.ek * self.ctx.q3 * f_m / q2 * (term1 + term3)


def make_config(ensemble_index, heavy_index):
    return RunConfig(
        ensemble_index=ensemble_index,
        heavy_index=heavy_index,
        channels=("even_im", "odd_im", "odd_re"),
        model_kinds=("mu_q",),
        fit_ranges={
            "even_im": (1, 15),
            "odd_im": (1, 15),
            "odd_re": (1, 15),
        },
        mu_list=(),
        rlist=(1.0,),
        bsteps=BSTEP,
        n_jobs=N_JOBS,
        quad_limit=300,
        quad_epsabs=1e-7,
        quad_epsrel=1e-6,
        x_dense_points=20,
        data_dir=DATA_DIR,
        output_dir=OUTPUT_ROOT,
    )


def aic_pickle_path(conf_name, kappa_h, channel):
    return os.path.join(
        AIC_DIR,
        f"{conf_name}{kappa_h}_{channel}_{MODEL_TAG}_AIC_scan.pickle",
    )


def load_scan(conf_name, kappa_h, channel):
    path = aic_pickle_path(conf_name, kappa_h, channel)
    with open(path, "rb") as file:
        return AICUnpickler(file).load()


def normalized_best_subset(config, scan):
    subset = np.asarray(scan.best_subset, dtype=int)
    if subset.size == 0:
        raise ValueError(f"{scan.channel} has an empty best_subset.")

    best_start = float(scan.best_range[0])
    if np.isclose(subset[0], best_start):
        return subset

    ini, _ = channel_fit_range(config, scan.channel)
    shifted = subset + ini
    if np.isclose(shifted[0], best_start):
        return shifted

    return subset


def old_third_fit_seed(conf_name, kappa_h, channel, fallback):
    tag = {"odd_im": "OI", "odd_re": "OR"}.get(channel)
    if tag is None:
        return fallback

    path = os.path.join(OUTPUT_ROOT, f"{conf_name}{kappa_h}{tag}.pickle")
    if not os.path.exists(path):
        return fallback

    try:
        with open(path, "rb") as file:
            fit = pickle.load(file)
        res = np.asarray(fit.res, dtype=float)
    except Exception:
        return fallback

    if res.size >= 2 and np.isfinite(res[1]):
        return float(res[1])
    return fallback


def fit_output_path(conf_name, kappa_h, channel):
    return os.path.join(
        FIT_OUTPUT_DIR,
        f"{conf_name}{kappa_h}_{channel}_{MODEL_TAG}_third_moment_b{BSTEP}.pickle",
    )


def third_moment_values(fit):
    boots = np.asarray(fit.boots_res, dtype=float)
    mom1 = float(Mmoment2Gmoment(fit.res[0], n=1, inv=True))
    mom3 = float(Mmoment2Gmoment([fit.res[0], fit.res[1]], n=3, inv=True))

    if boots.size == 0:
        return mom1, np.nan, mom3, np.nan

    mom1_boots = Mmoment2Gmoment(boots[:, 0], n=1, inv=True)
    mom3_boots = Mmoment2Gmoment([boots[:, 0], boots[:, 1]], n=3, inv=True)
    return (
        mom1,
        float(tb.Bootstrap_erro(mom1_boots)),
        mom3,
        float(tb.Bootstrap_erro(mom3_boots)),
    )


def linear_cov_fit(model, x, meandata, bootsdata, bsteps):
    """Covariance fit for models linear in (mom1, mom3)."""
    print("Building linear third-moment basis")
    basis_mom1 = model(x, 1.0, 0.0)
    basis_mom3 = model(x, 0.0, 1.0)
    design = np.column_stack([basis_mom1, basis_mom3])

    bootsdata_t = bootsdata.T
    covariance = np.cov(bootsdata_t, rowvar=False)
    inv_covariance = np.linalg.pinv(covariance)
    normal = design.T @ inv_covariance @ design
    normal_inv = np.linalg.pinv(normal)

    def solve(data):
        return normal_inv @ design.T @ inv_covariance @ data

    def reduced_chi(params, data):
        residuals = data - design @ params
        dof = max(1, len(data) - len(params))
        return float(np.real(residuals @ inv_covariance @ residuals.T / dof))

    main_result = solve(meandata)
    main_chi = reduced_chi(main_result, meandata)
    print(f"main result: {main_result}")
    print(f"chi square: {main_chi}")

    nboot = min(bsteps, bootsdata.shape[1])
    boot_results = []
    boot_chi = []
    for idx in range(nboot):
        params = solve(bootsdata[:, idx])
        boot_results.append(params)
        boot_chi.append(reduced_chi(params, bootsdata[:, idx]))
        tb.progress_bar(idx, nboot)

    boot_results = np.asarray(boot_results)
    print(f"erro: {tb.Bootstrap_erro(boot_results)}")
    print("fin")

    return tb.Pair(
        res=main_result,
        chi=main_chi,
        chi_aic=main_chi * (len(meandata) - len(main_result)),
        boots_res=boot_results,
        boots_chi=boot_chi,
        x0=main_result,
        x=x,
        lambdas=0,
    )


def fit_one_third_moment(ensemble_index, heavy_index, channel):
    conf_name = ENSEMBLES[ensemble_index][0]
    a_fm = float(ENSEMBLES[ensemble_index][6])
    kappa_h = KAPPA_HS[heavy_index]
    output_path = fit_output_path(conf_name, kappa_h, channel)

    if os.path.exists(output_path) and not REFIT_EXISTING:
        with open(output_path, "rb") as file:
            return pickle.load(file)

    config = make_config(ensemble_index, heavy_index)
    ctx = load_context(config)
    even_scan = load_scan(conf_name, kappa_h, "even_im")
    odd_scan = load_scan(conf_name, kappa_h, channel)

    subset = normalized_best_subset(config, odd_scan)
    mean, boot = channel_data(ctx, channel, heavy_index)

    x = ctx.t_space[subset]
    y = mean[subset]
    yb = boot[subset, :]

    base_params = np.asarray(even_scan.best_fit.res[:2], dtype=float)
    model = ThirdMomentChannelModel(
        ctx,
        config,
        channel,
        "mu_q",
        scale_value=1.0,
        base_params=base_params,
    )

    print("")
    print(
        f"Third-moment fit: {conf_name} kappa_h={kappa_h} {channel}, "
        f"range index {subset[0]}-{subset[-1]}, bsteps={BSTEP}"
    )
    fit = linear_cov_fit(model, x, y, yb, BSTEP)

    mom1, mom1_err, mom3, mom3_err = third_moment_values(fit)
    ampsi = float(base_params[1])
    ampsi_err = float(tb.Bootstrap_erro(np.asarray(even_scan.best_fit.boots_res)[:, 1]))

    row = {
        "ensemble": conf_name,
        "kappa_h": kappa_h,
        "heavy_index": heavy_index,
        "channel": channel,
        "a_fm": a_fm,
        "a2_fm2": a_fm**2,
        "x_plot": a_fm**2 + HEAVY_X_OFFSETS.get(kappa_h, 0.0),
        "ampsi": ampsi,
        "ampsi_err": ampsi_err,
        "mpsi_gev": ampsi * FMINV_TO_GEV / a_fm,
        "mpsi_gev_err": ampsi_err * FMINV_TO_GEV / a_fm,
        "raw_mom1": float(fit.res[0]),
        "raw_mom3": float(fit.res[1]),
        "m1": mom1,
        "m1_err": mom1_err,
        "m3": mom3,
        "m3_err": mom3_err,
        "chi2_dof": float(np.real(fit.chi)),
        "best_range_start": float(odd_scan.best_range[0]),
        "best_range_end": float(odd_scan.best_range[1]),
        "best_subset": "-".join(str(int(idx)) for idx in subset),
        "bsteps": BSTEP,
    }

    payload = {
        "row": row,
        "fit": fit,
        "base_params": base_params,
        "best_subset": subset,
        "best_range": odd_scan.best_range,
    }

    os.makedirs(FIT_OUTPUT_DIR, exist_ok=True)
    with open(output_path, "wb") as file:
        pickle.dump(payload, file)
    print(f"Saved fit: {output_path}")
    return payload


def write_csv(rows, filename):
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    path = os.path.join(SUMMARY_DIR, filename)
    fieldnames = [
        "ensemble",
        "kappa_h",
        "heavy_index",
        "channel",
        "a_fm",
        "a2_fm2",
        "ampsi",
        "ampsi_err",
        "mpsi_gev",
        "mpsi_gev_err",
        "raw_mom1",
        "raw_mom3",
        "m1",
        "m1_err",
        "m3",
        "m3_err",
        "chi2_dof",
        "best_range_start",
        "best_range_end",
        "best_subset",
        "bsteps",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})
    print(f"Saved CSV: {path}")
    return path


def set_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
        }
    )


def point_label(row):
    return (
        rf"{row['ensemble']} "
        rf"($m_\Psi={row['mpsi_gev']:.3f}\,$GeV)"
    )


def add_watermark(ax):
    if not ADD_PRELIMINARY_WATERMARK:
        return
    ax.text(
        0.50,
        0.55,
        "Preliminary",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=34,
        color="0.55",
        alpha=0.45,
    )


def plot_third_moment(rows, channel):
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=150)

    for row in rows:
        ensemble = row["ensemble"]
        kappa_h = row["kappa_h"]
        color = ENSEMBLE_COLORS.get(ensemble, "black")
        marker = HEAVY_MARKERS.get(kappa_h, "o")
        ax.errorbar(
            row["x_plot"],
            row["m3"],
            yerr=row["m3_err"],
            fmt=marker,
            color=color,
            capsize=4,
            markersize=6,
            linewidth=1.5,
            label=point_label(row),
        )

    title_suffix = " (odd real)" if channel == "odd_re" else ""
    add_watermark(ax)
    ax.set_title(
        rf"Third Moment $\langle \xi^3 \rangle$ vs. $(a^2)$ for Different Ensemble{title_suffix}"
    )
    ax.set_xlabel(r"$a^2\ (fm^2)$")
    ax.set_ylabel(r"$\langle \xi^3 \rangle$")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=True)
    fig.tight_layout()

    name_part = "odd_re_" if channel == "odd_re" else ""
    path = os.path.join(SUMMARY_DIR, f"aic_{name_part}third_moment_summary.png")
    if SAVE_PLOTS:
        os.makedirs(SUMMARY_DIR, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved plot: {path}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)
    return path


def fit_all_for_channel(channel):
    rows = []
    missing = []
    for ensemble_index, ensemble in enumerate(ENSEMBLES):
        conf_name = ensemble[0]
        for heavy_index, kappa_h in enumerate(KAPPA_HS):
            paths = [
                aic_pickle_path(conf_name, kappa_h, "even_im"),
                aic_pickle_path(conf_name, kappa_h, channel),
            ]
            if not all(os.path.exists(path) for path in paths):
                missing.extend(path for path in paths if not os.path.exists(path))
                continue
            payload = fit_one_third_moment(ensemble_index, heavy_index, channel)
            rows.append(payload["row"])

    if missing:
        print("Missing AIC scan files:")
        for path in missing:
            print("  " + path)
    return rows


def main():
    for channel in TARGET_CHANNELS:
        rows = fit_all_for_channel(channel)
        if not rows:
            raise RuntimeError(f"No third-moment fits were produced for {channel}.")

        name_part = "odd_re_" if channel == "odd_re" else ""
        write_csv(rows, f"aic_{name_part}third_moment_summary.csv")
        plot_third_moment(rows, channel)


if __name__ == "__main__":
    main()
