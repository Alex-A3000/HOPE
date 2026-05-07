# -*- coding: utf-8 -*-
"""
Plot AIC-reweighted fit results from AIC scan pickles.

Fits with relative AIC weight below AIC_REL_WEIGHT_CUTOFF are dropped, and the
remaining weights are renormalized before averaging the fitted parameters.
"""

import os
import pickle
import sys
import warnings
from dataclasses import dataclass

import numpy as np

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
from diffR_functions import (
    CHANNEL_SPECS,
    KAPPA_HS,
    ChannelModel,
    RunConfig,
    channel_data,
    channel_fit_range,
    enabled_model_kinds,
    load_context,
    moment_role_label,
    moment_role_to_mellin,
)


# -----------------------------
# CONFIG
# -----------------------------
SAVE_PLOTS = True
SHOW_PLOTS = True
AIC_REL_WEIGHT_CUTOFF = 1e-4

config = RunConfig(
    ensemble_index=1,       # B452
    heavy_index=1,          # kappa_hs[1] = "0.124500"
    channels=("even_im",),
    model_kinds=("mu_q",),
    fit_ranges={
        "even_im": (1, 15),
        "even_re": (1, 15),
        "odd_re": (1, 15),
        "odd_im": (1, 15),
    },
    mu_list=(),
    rlist=(1.0,),
    bsteps=10,
    n_jobs=12,
    quad_limit=300,
    quad_epsabs=1e-7,
    quad_epsrel=1e-6,
    x_dense_points=40,
    data_dir="Vuv_fittingresults",
    output_dir="OneLoopfitting2",
)

AIC_OUTPUT_DIR = os.path.join(config.output_dir, "AIC_PLOT")
REWEIGHT_OUTPUT_DIR = os.path.join(config.output_dir, "AIC_REWEIGHT")


if not SHOW_PLOTS:
    import matplotlib

    matplotlib.use("Agg")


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
class AICReweightedResult:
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


def descriptor_label(kind, value):
    if kind == "tree":
        return "Tree"
    if kind == "one_loop":
        return rf"1-loop, mu={value:.2f}"
    if kind == "mu_q":
        return rf"1-loop, mu=RQ, R={value:.2f}"
    raise ValueError(f"Unknown model kind: {kind}")


def descriptor_tag(kind, value):
    if kind == "tree":
        return "tree"
    if kind == "one_loop":
        return f"mu{value:.2f}".replace(".", "p")
    if kind == "mu_q":
        return f"R{value:.2f}".replace(".", "p")
    raise ValueError(f"Unknown model kind: {kind}")


def make_descriptors(config):
    descriptors = []
    model_kinds = enabled_model_kinds(config)
    if "tree" in model_kinds:
        descriptors.append(("tree", None))
    if "one_loop" in model_kinds:
        descriptors.extend(("one_loop", mu) for mu in config.mu_list)
    if "mu_q" in model_kinds:
        descriptors.extend(("mu_q", R) for R in config.rlist)
    return descriptors


def aic_pickle_path(ctx, config, channel, kind, value):
    tag = descriptor_tag(kind, value)
    return os.path.join(
        AIC_OUTPUT_DIR,
        f"{ctx.conf_name}{KAPPA_HS[config.heavy_index]}_{channel}_{tag}_AIC_scan.pickle",
    )


def reweight_plot_path(ctx, config, channel, kind, value):
    tag = descriptor_tag(kind, value)
    return os.path.join(
        REWEIGHT_OUTPUT_DIR,
        f"{ctx.conf_name}{KAPPA_HS[config.heavy_index]}_{channel}_{tag}_AIC_reweight.png",
    )


def load_aic_scan(ctx, config, channel, kind, value):
    with open(aic_pickle_path(ctx, config, channel, kind, value), "rb") as file:
        return AICUnpickler(file).load()


def format_index(value):
    value = float(value)
    rounded = round(value)
    if np.isclose(value, rounded):
        return str(int(rounded))
    return f"{value:g}"


def subset_range_labels(config, scan):
    subsets = getattr(scan, "all_subsets", None)
    ranges = getattr(scan, "all_ranges", None)
    count = len(scan.all_rel_aic)
    ini, _ = channel_fit_range(config, scan.channel)

    if subsets is not None and len(subsets) == count:
        labels = []
        for idx, subset in enumerate(subsets):
            start = subset[0]
            end = subset[-1]

            if ranges is not None and len(ranges) == count:
                range_start = ranges[idx][0]
                if np.isclose(start + ini, range_start):
                    start += ini
                    end += ini

            labels.append(f"{format_index(start)}-{format_index(end)}")
        return labels

    if ranges is not None and len(ranges) == count:
        return [f"{format_index(start)}-{format_index(end)}" for start, end in ranges]

    return [str(idx) for idx in range(count)]


def reweight_aic_scan(scan, cutoff=AIC_REL_WEIGHT_CUTOFF):
    rel_aic = np.asarray(scan.all_rel_aic, dtype=float)
    params = np.asarray(scan.all_results, dtype=float)
    if params.ndim == 1:
        params = params[:, None]

    mask = rel_aic >= cutoff
    if not np.any(mask):
        mask[int(np.argmax(rel_aic))] = True

    kept_params = params[mask]
    weights = rel_aic[mask]
    weights = weights / np.sum(weights)

    central_params = np.sum(kept_params * weights[:, None], axis=0)
    param_spread = np.sqrt(np.sum(weights[:, None] * (kept_params - central_params) ** 2, axis=0))

    return AICReweightedResult(
        scan=scan,
        mask=mask,
        weights=weights,
        params=kept_params,
        central_params=central_params,
        param_spread=param_spread,
    )


def weighted_spread(values, weights):
    values = np.asarray(values, dtype=float)
    mean = np.sum(values * weights)
    spread = np.sqrt(np.sum(weights * (values - mean) ** 2))
    return mean, spread


def display_result_lines(reweighted):
    channel = reweighted.scan.channel
    role = CHANNEL_SPECS[channel]["fit_role"]
    params = reweighted.params
    weights = reweighted.weights
    central = reweighted.central_params
    spread = reweighted.param_spread

    if role == "fk_mpsi":
        return [
            rf"$f_K$ = {central[0]:.4e} +/- {spread[0]:.1e}",
            rf"$m_{{\Psi}}$ = {central[1]:.4e} +/- {spread[1]:.1e}",
        ]

    mellin_values = moment_role_to_mellin(role, params[:, 0])
    mellin_mean, mellin_spread = weighted_spread(mellin_values, weights)
    return [
        rf"${moment_role_label(role)}$ = {mellin_mean:.4e} +/- {mellin_spread:.1e}",
    ]


def build_model(ctx, config, reweighted, base_reweighted=None):
    channel = reweighted.scan.channel
    base_params = None
    if CHANNEL_SPECS[channel]["fit_role"] != "fk_mpsi":
        if base_reweighted is None:
            raise ValueError(f"{channel} requires an even_im reweighted base fit.")
        base_params = base_reweighted.central_params[:2]

    return ChannelModel(
        ctx,
        config,
        channel,
        reweighted.scan.kind,
        scale_value=reweighted.scan.value,
        base_params=base_params,
    )


def model_spread_on_x(model, x, params, weights):
    curves = np.asarray([model(x, *pars) for pars in params], dtype=float)
    mean = np.sum(curves * weights[:, None], axis=0)
    spread = np.sqrt(np.sum(weights[:, None] * (curves - mean) ** 2, axis=0))
    return mean, spread


def plot_reweighted_scan(ctx, config, reweighted, base_reweighted=None):
    import matplotlib.pyplot as plt

    scan = reweighted.scan
    h = config.heavy_index
    mean_data, boot_data = channel_data(ctx, scan.channel, h)
    data_sigma = tb.Bootstrap_erro(boot_data, 1)
    x_data = np.asarray(ctx.t_space, dtype=float)
    x_dense = np.linspace(x_data[0], x_data[-1], config.x_dense_points)

    model = build_model(ctx, config, reweighted, base_reweighted=base_reweighted)
    fit_dense = model(x_dense, *reweighted.central_params)
    fit_data = model(x_data, *reweighted.central_params)
    _, fit_spread_dense = model_spread_on_x(
        model,
        x_dense,
        reweighted.params,
        reweighted.weights,
    )
    _, fit_spread_data = model_spread_on_x(
        model,
        x_data,
        reweighted.params,
        reweighted.weights,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        pull = (mean_data - fit_data) / data_sigma
    pull = np.where(np.isfinite(pull), pull, np.nan)

    xidx = np.arange(len(scan.all_rel_aic))
    rel_aic = np.asarray(scan.all_rel_aic, dtype=float)
    kept_xidx = xidx[reweighted.mask]
    kept_rel = rel_aic[reweighted.mask]
    labels = subset_range_labels(config, scan)
    normalized_kept_weights = np.zeros_like(rel_aic)
    normalized_kept_weights[reweighted.mask] = reweighted.weights

    ini, fin = channel_fit_range(config, scan.channel)
    fit_slice = slice(ini, fin)
    finite_pull = pull[fit_slice][np.isfinite(pull[fit_slice])]
    fit_window_rms_pull = np.sqrt(np.mean(finite_pull**2)) if finite_pull.size else np.nan

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 10),
        dpi=150,
        sharex=False,
        gridspec_kw={"height_ratios": [2.2, 1.3, 1.4]},
    )
    ax_fit, ax_weight, ax_resid = axes

    title = (
        f"AIC reweighted fit: {ctx.conf_name}, {scan.channel}, "
        f"{descriptor_label(scan.kind, scan.value)}"
    )
    ax_fit.set_title(title)
    ax_fit.errorbar(
        x_data,
        mean_data,
        yerr=data_sigma,
        linestyle="",
        marker="s",
        ms=4,
        capsize=3,
        color="black",
        label="data",
    )
    fit_line = ax_fit.plot(x_dense, fit_dense, linewidth=2, color="tab:blue", label="AIC reweighted fit")[0]
    ax_fit.fill_between(
        x_dense,
        fit_dense - fit_spread_dense,
        fit_dense + fit_spread_dense,
        color=fit_line.get_color(),
        alpha=0.18,
        label="AIC subset band",
    )
    ax_fit.errorbar(
        x_data,
        fit_data,
        yerr=fit_spread_data,
        linestyle="",
        marker="x",
        ms=5,
        capsize=2,
        color=fit_line.get_color(),
        label="fit at data points",
    )
    ax_fit.axvspan(ini, fin - 1, color="0.9", alpha=0.45, label="fit window")
    ax_fit.set_ylabel(r"$R(\tau)$")
    ax_fit.grid(alpha=0.3)
    ax_fit.legend(loc="best", fontsize=8)

    result_text = "\n".join(
        [
            f"kept {np.sum(reweighted.mask)}/{len(rel_aic)} subsets",
            f"cutoff: relative AIC >= {AIC_REL_WEIGHT_CUTOFF:.2f}",
            f"fit-window RMS pull: {fit_window_rms_pull:.3g}",
            *display_result_lines(reweighted),
        ]
    )
    ax_fit.text(
        0.01,
        0.98,
        result_text,
        transform=ax_fit.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.7"},
    )

    ax_weight.bar(xidx, rel_aic, color="0.8", label="relative AIC weight")
    ax_weight.bar(
        kept_xidx,
        kept_rel,
        color="tab:green",
        label="kept before renormalization",
    )
    ax_weight.plot(
        xidx,
        normalized_kept_weights,
        color="tab:blue",
        marker="o",
        ms=3,
        linewidth=1,
        label="renormalized weight",
    )
    ax_weight.axhline(AIC_REL_WEIGHT_CUTOFF, color="tab:red", linestyle="--", linewidth=1)
    ax_weight.set_ylabel("AIC weight")
    ax_weight.set_xticks(xidx)
    ax_weight.set_xticklabels(labels, rotation=90, fontsize=6)
    ax_weight.set_xlabel("subset index (ini-fin)")
    ax_weight.grid(alpha=0.3)
    ax_weight.legend(loc="best", fontsize=8)

    ax_resid.plot(x_data, pull, marker="o", linewidth=1.2, color="tab:purple")
    ax_resid.axhline(0.0, color="black", linewidth=1)
    ax_resid.axhline(1.0, color="0.4", linestyle="--", linewidth=1)
    ax_resid.axhline(-1.0, color="0.4", linestyle="--", linewidth=1)
    ax_resid.axvspan(ini, fin - 1, color="0.9", alpha=0.45)
    ax_resid.set_ylim(-5, 5)
    ax_resid.set_xlabel(r"$\tau$")
    ax_resid.set_ylabel(r"$(data-fit)/\sigma$")
    ax_resid.grid(alpha=0.3)

    plt.tight_layout()

    path = reweight_plot_path(ctx, config, scan.channel, scan.kind, scan.value)
    if SAVE_PLOTS:
        os.makedirs(REWEIGHT_OUTPUT_DIR, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved plot: {path}")
    if SHOW_PLOTS:
        plt.show(block=False)
        plt.pause(0.1)
    else:
        plt.close(fig)
    return path


def run_reweighted_plots(config):
    ctx = load_context(config)
    paths = {}

    for kind, value in make_descriptors(config):
        key = descriptor_tag(kind, value)
        scans = {
            channel: load_aic_scan(ctx, config, channel, kind, value)
            for channel in config.channels
        }
        reweighted = {
            channel: reweight_aic_scan(scan)
            for channel, scan in scans.items()
        }
        base_reweighted = reweighted.get("even_im")

        paths[key] = {}
        for channel in config.channels:
            base = None if channel == "even_im" else base_reweighted
            paths[key][channel] = plot_reweighted_scan(
                ctx,
                config,
                reweighted[channel],
                base_reweighted=base,
            )

    if SHOW_PLOTS:
        import matplotlib.pyplot as plt

        plt.show(block=True)

    return paths


if __name__ == "__main__":
    run_reweighted_plots(config)
