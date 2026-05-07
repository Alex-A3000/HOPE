# -*- coding: utf-8 -*-
"""
Summarize AIC-reweighted moments across ensembles and heavy-quark masses.

Inputs:
    OneLoopfitting2/AIC_PLOT/*_R1p00_AIC_scan.pickle

Outputs:
    OneLoopfitting2/AIC_SUMMARY/aic_moment_summary.csv
    OneLoopfitting2/AIC_SUMMARY/aic_first_moment_summary.png
    OneLoopfitting2/AIC_SUMMARY/aic_second_moment_summary.png
    OneLoopfitting2/AIC_SUMMARY/aic_second_moment_extrapolation.csv
    OneLoopfitting2/AIC_SUMMARY/aic_second_moment_extrapolation.png
    OneLoopfitting2/AIC_SUMMARY/aic_odd_re_moment_summary.csv
    OneLoopfitting2/AIC_SUMMARY/aic_odd_re_first_moment_summary.png
    OneLoopfitting2/AIC_SUMMARY/aic_bestfit_moment_summary.csv
    OneLoopfitting2/AIC_SUMMARY/aic_bestfit_first_moment_summary.png
    OneLoopfitting2/AIC_SUMMARY/aic_bestfit_second_moment_summary.png
    OneLoopfitting2/AIC_SUMMARY/aic_bestfit_second_moment_extrapolation.csv
    OneLoopfitting2/AIC_SUMMARY/aic_bestfit_second_moment_extrapolation.png
    OneLoopfitting2/AIC_SUMMARY/aic_bestfit_odd_re_moment_summary.csv
    OneLoopfitting2/AIC_SUMMARY/aic_bestfit_odd_re_first_moment_summary.png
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

OUTPUT_DIR = os.path.join("OneLoopfitting2", "AIC_SUMMARY")
AIC_DIR = os.path.join("OneLoopfitting2", "AIC_PLOT")
AIC_REL_WEIGHT_CUTOFF = 1e-4

MODEL_TAG = "R1p00"
FIRST_MOMENT_CHANNELS = ("odd_im",)
ODD_REAL_FIRST_MOMENT_CHANNELS = ("odd_re",)
SECOND_MOMENT_CHANNEL = "even_re"

ADD_PRELIMINARY_WATERMARK = True

# Edit these if you want a different literature point.
REFERENCE_POINTS = {
    "m1": {
        "label": "Bali, et al. (2019)",
        "x": 0.0,
        "y": 0.0315,
        "yerr": 0.0009,
    },
    "m2": {
        "label": "Bali, et al. (2019)",
        "x": 0.0,
        "y": 0.236,
        "yerr": 0.004,
    },
}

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
from scipy.optimize import curve_fit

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

import function_kaon as tb
from diffR_functions import CHANNEL_SPECS, ENSEMBLES, FMINV_TO_GEV, KAPPA_HS, Mmoment2Gmoment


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


@dataclass
class ReweightedScan:
    scan: AICScanResult
    mask: np.ndarray
    weights: np.ndarray
    params: np.ndarray
    central_params: np.ndarray
    param_spread: np.ndarray


class AICUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "AICScanResult" and module in ("__main__", "AIC_plot"):
            return AICScanResult
        if module == "function_kaon" and name == "Pair":
            return tb.Pair
        return super().find_class(module, name)


def aic_pickle_path(conf_name, kappa_h, channel):
    return os.path.join(
        AIC_DIR,
        f"{conf_name}{kappa_h}_{channel}_{MODEL_TAG}_AIC_scan.pickle",
    )


def load_scan(conf_name, kappa_h, channel):
    path = aic_pickle_path(conf_name, kappa_h, channel)
    with open(path, "rb") as file:
        return AICUnpickler(file).load()


def reweight_scan(scan):
    rel_aic = np.asarray(scan.all_rel_aic, dtype=float)
    params = np.asarray(scan.all_results, dtype=float)
    if params.ndim == 1:
        params = params[:, None]

    mask = rel_aic >= AIC_REL_WEIGHT_CUTOFF
    if not np.any(mask):
        mask[int(np.argmax(rel_aic))] = True

    kept_params = params[mask]
    weights = rel_aic[mask]
    weights = weights / np.sum(weights)

    central_params = np.sum(kept_params * weights[:, None], axis=0)
    param_spread = np.sqrt(np.sum(weights[:, None] * (kept_params - central_params) ** 2, axis=0))

    return ReweightedScan(
        scan=scan,
        mask=mask,
        weights=weights,
        params=kept_params,
        central_params=central_params,
        param_spread=param_spread,
    )


def weighted_mean_and_spread(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mean = np.sum(values * weights)
    spread = np.sqrt(np.sum(weights * (values - mean) ** 2))
    return mean, spread


def channel_moment(reweighted):
    role = CHANNEL_SPECS[reweighted.scan.channel]["fit_role"]
    raw_values = reweighted.params[:, 0]
    if role == "a1":
        moment_values = Mmoment2Gmoment(raw_values, n=1, inv=True)
    elif role == "a2":
        moment_values = Mmoment2Gmoment(raw_values, n=2, inv=True)
    else:
        raise ValueError(f"{reweighted.scan.channel} is not a moment channel.")
    return weighted_mean_and_spread(moment_values, reweighted.weights)


def bestfit_channel_moment(scan):
    role = CHANNEL_SPECS[scan.channel]["fit_role"]
    raw_value = scan.best_fit.res[0]
    raw_boots = np.asarray(scan.best_fit.boots_res, dtype=float)[:, 0]

    if role == "a1":
        moment_value = Mmoment2Gmoment(raw_value, n=1, inv=True)
        moment_boots = Mmoment2Gmoment(raw_boots, n=1, inv=True)
    elif role == "a2":
        moment_value = Mmoment2Gmoment(raw_value, n=2, inv=True)
        moment_boots = Mmoment2Gmoment(raw_boots, n=2, inv=True)
    else:
        raise ValueError(f"{scan.channel} is not a moment channel.")

    return float(moment_value), float(tb.Bootstrap_erro(moment_boots))


def combine_estimates(estimates):
    values = np.asarray([item[0] for item in estimates], dtype=float)
    errors = np.asarray([item[1] for item in estimates], dtype=float)

    good = np.isfinite(errors) & (errors > 0)
    if np.any(good):
        inv_var = np.zeros_like(errors)
        inv_var[good] = 1.0 / errors[good] ** 2
        mean = np.sum(values * inv_var) / np.sum(inv_var)
        error = np.sqrt(1.0 / np.sum(inv_var))
        return mean, error

    return float(np.mean(values)), float(np.std(values))


def base_row(ensemble_index, heavy_index):
    row = ENSEMBLES[ensemble_index]
    conf_name = row[0]
    a_fm = float(row[6])
    kappa_h = KAPPA_HS[heavy_index]
    return conf_name, a_fm, kappa_h


def read_one_reweighted_result(ensemble_index, heavy_index, first_moment_channels=FIRST_MOMENT_CHANNELS):
    conf_name, a_fm, kappa_h = base_row(ensemble_index, heavy_index)

    even_im = reweight_scan(load_scan(conf_name, kappa_h, "even_im"))
    ampsi = even_im.central_params[1]
    ampsi_err = even_im.param_spread[1]
    mpsi_gev = ampsi * FMINV_TO_GEV / a_fm
    mpsi_gev_err = ampsi_err * FMINV_TO_GEV / a_fm

    first_estimates = [
        channel_moment(reweight_scan(load_scan(conf_name, kappa_h, channel)))
        for channel in first_moment_channels
    ]
    m1, m1_err = combine_estimates(first_estimates)

    second = reweight_scan(load_scan(conf_name, kappa_h, SECOND_MOMENT_CHANNEL))
    m2, m2_err = channel_moment(second)

    return {
        "ensemble": conf_name,
        "kappa_h": kappa_h,
        "heavy_index": heavy_index,
        "a_fm": a_fm,
        "a2_fm2": a_fm**2,
        "x_plot": a_fm**2 + HEAVY_X_OFFSETS.get(kappa_h, 0.0),
        "ampsi": ampsi,
        "ampsi_err": ampsi_err,
        "mpsi_gev": mpsi_gev,
        "mpsi_gev_err": mpsi_gev_err,
        "m1": m1,
        "m1_err": m1_err,
        "m2": m2,
        "m2_err": m2_err,
    }


def read_one_bestfit_result(ensemble_index, heavy_index, first_moment_channels=FIRST_MOMENT_CHANNELS):
    conf_name, a_fm, kappa_h = base_row(ensemble_index, heavy_index)

    even_im = load_scan(conf_name, kappa_h, "even_im")
    ampsi = even_im.best_fit.res[1]
    ampsi_err = tb.Bootstrap_erro(np.asarray(even_im.best_fit.boots_res, dtype=float)[:, 1])
    mpsi_gev = ampsi * FMINV_TO_GEV / a_fm
    mpsi_gev_err = ampsi_err * FMINV_TO_GEV / a_fm

    first_estimates = [
        bestfit_channel_moment(load_scan(conf_name, kappa_h, channel))
        for channel in first_moment_channels
    ]
    m1, m1_err = combine_estimates(first_estimates)

    second = load_scan(conf_name, kappa_h, SECOND_MOMENT_CHANNEL)
    m2, m2_err = bestfit_channel_moment(second)

    return {
        "ensemble": conf_name,
        "kappa_h": kappa_h,
        "heavy_index": heavy_index,
        "a_fm": a_fm,
        "a2_fm2": a_fm**2,
        "x_plot": a_fm**2 + HEAVY_X_OFFSETS.get(kappa_h, 0.0),
        "ampsi": ampsi,
        "ampsi_err": ampsi_err,
        "mpsi_gev": mpsi_gev,
        "mpsi_gev_err": mpsi_gev_err,
        "m1": m1,
        "m1_err": m1_err,
        "m2": m2,
        "m2_err": m2_err,
    }


def read_all_results(reader, first_moment_channels=FIRST_MOMENT_CHANNELS):
    rows = []
    missing = []
    for ensemble_index, ensemble in enumerate(ENSEMBLES):
        conf_name = ensemble[0]
        for heavy_index, kappa_h in enumerate(KAPPA_HS):
            paths = [
                aic_pickle_path(conf_name, kappa_h, "even_im"),
                aic_pickle_path(conf_name, kappa_h, SECOND_MOMENT_CHANNEL),
                *[
                    aic_pickle_path(conf_name, kappa_h, channel)
                    for channel in first_moment_channels
                ],
            ]
            if not all(os.path.exists(path) for path in paths):
                missing.extend(path for path in paths if not os.path.exists(path))
                continue
            rows.append(reader(ensemble_index, heavy_index, first_moment_channels))

    if missing:
        print("Missing AIC scan files:")
        for path in missing:
            print("  " + path)
    return rows


def write_csv(rows, filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fieldnames = [
        "ensemble",
        "kappa_h",
        "heavy_index",
        "a_fm",
        "a2_fm2",
        "ampsi",
        "ampsi_err",
        "mpsi_gev",
        "mpsi_gev_err",
        "m1",
        "m1_err",
        "m2",
        "m2_err",
    ]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})
    print(f"Saved CSV: {path}")
    return path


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


def plot_moment(rows, key, err_key, ylabel, title, filename, reference_key):
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=150)

    for row in rows:
        ensemble = row["ensemble"]
        kappa_h = row["kappa_h"]
        color = ENSEMBLE_COLORS.get(ensemble, "black")
        marker = HEAVY_MARKERS.get(kappa_h, "o")
        ax.errorbar(
            row["x_plot"],
            row[key],
            yerr=row[err_key],
            fmt=marker,
            color=color,
            capsize=4,
            markersize=6,
            linewidth=1.5,
            label=point_label(row),
        )

    ref = REFERENCE_POINTS.get(reference_key)
    if ref is not None:
        ax.errorbar(
            ref["x"],
            ref["y"],
            yerr=ref["yerr"],
            fmt="s",
            color="black",
            capsize=4,
            markersize=7,
            linewidth=1.5,
            label=ref["label"],
        )

    add_watermark(ax)
    ax.set_title(title)
    ax.set_xlabel(r"$a^2\ (fm^2)$")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.55)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=True)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    if SAVE_PLOTS:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved plot: {path}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)
    return path


def second_moment_extrapolation_model(vars, xi2, A, B, C, D):
    a2, mpsi = vars
    return xi2 + A / mpsi + B * a2 + C * a2 * mpsi + D * a2 * mpsi**2


def second_moment_reduced_extrapolation_model(vars, xi2, A, B):
    a2, mpsi = vars
    return xi2 + A / mpsi + B * a2


def extrapolation_model_spec(model_kind):
    if model_kind == "full":
        return {
            "func": second_moment_extrapolation_model,
            "param_names": ["xi2", "A", "B", "C", "D"],
            "p0_size": 5,
        }
    if model_kind == "reduced":
        return {
            "func": second_moment_reduced_extrapolation_model,
            "param_names": ["xi2", "A", "B"],
            "p0_size": 3,
        }
    raise ValueError(f"Unknown extrapolation model: {model_kind}")


def fit_second_moment_extrapolation(rows, model_kind="full"):
    spec = extrapolation_model_spec(model_kind)
    a2 = np.asarray([row["a2_fm2"] for row in rows], dtype=float)
    mpsi = np.asarray([row["mpsi_gev"] for row in rows], dtype=float)
    y = np.asarray([row["m2"] for row in rows], dtype=float)
    yerr = np.asarray([row["m2_err"] for row in rows], dtype=float)
    good_err = np.isfinite(yerr) & (yerr > 0)
    if not np.all(good_err):
        fallback = np.nanmedian(yerr[good_err]) if np.any(good_err) else 1.0
        yerr = np.where(good_err, yerr, fallback)

    p0 = [float(np.mean(y)), *([0.0] * (spec["p0_size"] - 1))]
    params, covariance = curve_fit(
        spec["func"],
        (a2, mpsi),
        y,
        sigma=yerr,
        absolute_sigma=True,
        p0=p0,
        maxfev=100000,
    )

    fit_y = spec["func"]((a2, mpsi), *params)
    residuals = (y - fit_y) / yerr
    dof = max(0, len(y) - len(params))
    chi2 = float(np.sum(residuals**2))
    chi2_dof = chi2 / dof if dof > 0 else np.nan
    errors = np.sqrt(np.diag(covariance))

    return {
        "params": params,
        "param_names": spec["param_names"],
        "model_kind": model_kind,
        "model_func": spec["func"],
        "errors": errors,
        "covariance": covariance,
        "chi2": chi2,
        "dof": dof,
        "chi2_dof": chi2_dof,
        "fit_y": fit_y,
    }


def write_extrapolation_csv(fit, filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["parameter", "value", "error"])
        for name, value, error in zip(fit["param_names"], fit["params"], fit["errors"]):
            writer.writerow([name, value, error])
        writer.writerow([])
        writer.writerow(["chi2", fit["chi2"]])
        writer.writerow(["dof", fit["dof"]])
        writer.writerow(["chi2_dof", fit["chi2_dof"]])
    print(f"Saved extrapolation CSV: {path}")
    return path


def plot_second_moment_extrapolation(rows, filename, csv_filename, model_kind="full"):
    set_plot_style()
    fit = fit_second_moment_extrapolation(rows, model_kind=model_kind)
    write_extrapolation_csv(fit, csv_filename)

    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=150)

    for row in rows:
        ensemble = row["ensemble"]
        kappa_h = row["kappa_h"]
        color = ENSEMBLE_COLORS.get(ensemble, "black")
        marker = HEAVY_MARKERS.get(kappa_h, "o")
        ax.errorbar(
            row["x_plot"],
            row["m2"],
            yerr=row["m2_err"],
            fmt=marker,
            color=color,
            capsize=4,
            markersize=6,
            linewidth=1.5,
            label=point_label(row),
        )

    xi2, xi2_err = fit["params"][0], fit["errors"][0]
    ax.errorbar(
        0.0,
        xi2,
        yerr=xi2_err,
        fmt="*",
        color="tab:purple",
        capsize=4,
        markersize=12,
        linewidth=1.6,
        label=rf"extrapolated $\langle \xi^2 \rangle={xi2:.3f}\pm{xi2_err:.3f}$",
    )

    ref = REFERENCE_POINTS.get("m2")
    if ref is not None:
        ax.errorbar(
            ref["x"],
            ref["y"],
            yerr=ref["yerr"],
            fmt="s",
            color="black",
            capsize=4,
            markersize=7,
            linewidth=1.5,
            label=ref["label"],
        )

    ax.text(
        0.02,
        0.04,
        rf"$\chi^2/\mathrm{{dof}}={fit['chi2_dof']:.2f}$",
        transform=ax.transAxes,
        fontsize=9,
        ha="left",
        va="bottom",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.75, "edgecolor": "0.75"},
    )
    add_watermark(ax)
    ax.set_title(r"Second Moment $\langle \xi^2 \rangle$ vs. $(a^2)$ for Different Ensemble")
    ax.set_xlabel(r"$a^2\ (fm^2)$")
    ax.set_ylabel(r"$\langle \xi^2 \rangle$")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=True)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    if SAVE_PLOTS:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved extrapolation plot: {path}")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)
    return path


def set_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.unicode_minus": False,
        }
    )


def plot_first_moment(rows, name_part="", title_suffix=""):
    set_plot_style()
    return plot_moment(
        rows,
        "m1",
        "m1_err",
        r"$\langle \xi \rangle$",
        rf"First Moment $\langle \xi \rangle$ vs. $(a^2)$ for Different Ensemble{title_suffix}",
        f"aic_{name_part}first_moment_summary.png",
        "m1",
    )


def plot_all(rows, name_part="", title_suffix=""):
    first_path = plot_first_moment(rows, name_part=name_part, title_suffix=title_suffix)
    set_plot_style()
    second_path = plot_moment(
        rows,
        "m2",
        "m2_err",
        r"$\langle \xi^2 \rangle$",
        rf"Second Moment $\langle \xi^2 \rangle$ vs. $(a^2)$ for Different Ensemble{title_suffix}",
        f"aic_{name_part}second_moment_summary.png",
        "m2",
    )
    return first_path, second_path


def main():
    reweighted_rows = read_all_results(read_one_reweighted_result)
    if not reweighted_rows:
        raise RuntimeError("No AIC moment results were found.")
    write_csv(reweighted_rows, "aic_moment_summary.csv")
    plot_all(reweighted_rows)
    plot_second_moment_extrapolation(
        reweighted_rows,
        "aic_second_moment_extrapolation.png",
        "aic_second_moment_extrapolation.csv",
    )
    plot_second_moment_extrapolation(
        reweighted_rows,
        "aic_second_moment_reduced_extrapolation.png",
        "aic_second_moment_reduced_extrapolation.csv",
        model_kind="reduced",
    )

    odd_real_rows = read_all_results(
        read_one_reweighted_result,
        ODD_REAL_FIRST_MOMENT_CHANNELS,
    )
    if not odd_real_rows:
        raise RuntimeError("No odd-real moment results were found.")
    write_csv(odd_real_rows, "aic_odd_re_moment_summary.csv")
    plot_first_moment(odd_real_rows, name_part="odd_re_", title_suffix=" (odd real)")

    bestfit_rows = read_all_results(read_one_bestfit_result)
    if not bestfit_rows:
        raise RuntimeError("No AIC best-fit moment results were found.")
    write_csv(bestfit_rows, "aic_bestfit_moment_summary.csv")
    plot_all(bestfit_rows, name_part="bestfit_")
    plot_second_moment_extrapolation(
        bestfit_rows,
        "aic_bestfit_second_moment_extrapolation.png",
        "aic_bestfit_second_moment_extrapolation.csv",
    )
    plot_second_moment_extrapolation(
        bestfit_rows,
        "aic_bestfit_second_moment_reduced_extrapolation.png",
        "aic_bestfit_second_moment_reduced_extrapolation.csv",
        model_kind="reduced",
    )

    bestfit_odd_real_rows = read_all_results(
        read_one_bestfit_result,
        ODD_REAL_FIRST_MOMENT_CHANNELS,
    )
    if not bestfit_odd_real_rows:
        raise RuntimeError("No best-fit odd-real moment results were found.")
    write_csv(bestfit_odd_real_rows, "aic_bestfit_odd_re_moment_summary.csv")
    plot_first_moment(
        bestfit_odd_real_rows,
        name_part="bestfit_odd_re_",
        title_suffix=" (odd real)",
    )


if __name__ == "__main__":
    main()
