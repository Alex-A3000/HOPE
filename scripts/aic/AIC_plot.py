# -*- coding: utf-8 -*-
"""
AIC scan over fitting ranges for the four separate diffR channels.

This is the separated-fit version:
    1. even_im fits fk and mpsi for each model.
    2. even_re uses the matching even_im fk/mpsi and fits M2/a2.
    3. odd_re and odd_im use the matching even_im fk/mpsi and fit M1/a1.

The fit still uses Gegenbauer moments internally. Plots display Mellin moments.
"""

import os
import pickle
from dataclasses import dataclass

import numpy as np

import function_kaon as tb
from diffR_functions import (
    CHANNEL_SPECS,
    KAPPA_HS,
    MODEL_KINDS,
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
RUN_AIC = True
LOAD_EXISTING = False
SAVE_PLOTS = True
SHOW_PLOTS = False

config = RunConfig(
    ensemble_index=4,       # B451,2 N450 N304,5 
    heavy_index=0,          # kappa_hs[1] = "0.124500"
    channels=("even_im", "even_re", "odd_re", "odd_im"),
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
    n_jobs=20,
    quad_limit=300,
    quad_epsabs=1e-7,
    quad_epsrel=1e-6,
    x_dense_points=20,
    data_dir="Vuv_fittingresults",
    output_dir="OneLoopfitting2",
)

MIN_SUBSET_SIZE = {
    "even_im": 5,
    "even_re": 5,
    "odd_re": 5,
    "odd_im": 5,
}

AIC_OUTPUT_DIR = os.path.join(config.output_dir, "AIC_PLOT")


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


def aic_plot_path(ctx, config, channel, kind, value):
    tag = descriptor_tag(kind, value)
    return os.path.join(
        AIC_OUTPUT_DIR,
        f"{ctx.conf_name}{KAPPA_HS[config.heavy_index]}_{channel}_{tag}_AIC_scan.png",
    )


def contiguous_subsets(npts, min_subset_size):
    subsets = []
    for start in range(0, npts - min_subset_size + 1):
        for end in range(start + min_subset_size - 1, npts):
            subsets.append(list(range(start, end + 1)))
    return subsets


def subset_index_subsets(subsets, offset):
    return [[idx + offset for idx in subset] for subset in subsets]


def log_aic_weight(fit, total_points, subset_points):
    npar = len(fit.res)
    ncut = total_points - subset_points
    return -0.5 * fit.chi_aic - npar - ncut


def build_channel_model(ctx, config, channel, kind, value, base_fit=None):
    base_params = None
    if CHANNEL_SPECS[channel]["fit_role"] != "fk_mpsi":
        if base_fit is None:
            raise ValueError(f"{channel} requires the matching even_im base fit.")
        base_params = base_fit.res[:2]
    return ChannelModel(ctx, config, channel, kind, scale_value=value, base_params=base_params)


def scan_aic_channel(ctx, config, channel, kind, value, base_fit=None):
    spec = CHANNEL_SPECS[channel]
    h = config.heavy_index
    mean, boot = channel_data(ctx, channel, h)
    ini, fin = channel_fit_range(config, channel)
    x = ctx.t_space[ini:fin]
    y = mean[ini:fin]
    yb = boot[ini:fin, :]

    min_size = MIN_SUBSET_SIZE.get(channel, len(spec["p0"]) + 1)
    subsets = contiguous_subsets(len(x), min_size)
    index_subsets = subset_index_subsets(subsets, ini)
    model = build_channel_model(ctx, config, channel, kind, value, base_fit=base_fit)

    all_results = []
    all_chi_square = []
    all_log_aic = []
    all_ranges = []

    print("")
    print(f"AIC scan: {channel}, {descriptor_label(kind, value)}, window=({ini}, {fin})")

    for idx, subset in enumerate(subsets):
        tb.progress_bar(idx, len(subsets))
        fit = tb.Fit_cov(
            model,
            x[subset],
            y[subset],
            yb[subset, :],
            boots=False,
            p0=list(spec["p0"]),
            bounds=list(spec["bounds"]),
            maxfev=1e7,
            shows=False,
        )
        all_results.append(fit.res)
        all_chi_square.append(fit.chi)
        all_log_aic.append(log_aic_weight(fit, len(x), len(subset)))
        all_ranges.append((x[subset][0], x[subset][-1]))

    all_log_aic = np.array(all_log_aic, dtype=float)
    all_rel_aic = np.exp(all_log_aic - np.max(all_log_aic))
    best_idx = int(np.argmax(all_log_aic))
    best_subset = subsets[best_idx]
    best_index_subset = index_subsets[best_idx]
    best_range = all_ranges[best_idx]

    print(f"best range: {best_range[0]} to {best_range[1]}")
    print(f"best subset index: {best_index_subset[0]}-{best_index_subset[-1]}")

    best_fit = tb.Fit_cov(
        model,
        x[best_subset],
        y[best_subset],
        yb[best_subset, :],
        boots=True,
        p0=list(spec["p0"]),
        bounds=list(spec["bounds"]),
        bsteps=config.bsteps,
        maxfev=1e7,
        shows=True,
    )

    result = AICScanResult(
        channel=channel,
        kind=kind,
        value=value,
        best_fit=best_fit,
        best_range=best_range,
        best_subset=best_index_subset,
        all_results=all_results,
        all_chi_square=all_chi_square,
        all_log_aic=all_log_aic.tolist(),
        all_rel_aic=all_rel_aic.tolist(),
        all_ranges=all_ranges,
        all_subsets=index_subsets,
    )

    os.makedirs(AIC_OUTPUT_DIR, exist_ok=True)
    with open(aic_pickle_path(ctx, config, channel, kind, value), "wb") as file:
        pickle.dump(result, file)

    plot_aic_scan(ctx, config, result)
    return result


def load_aic_scan(ctx, config, channel, kind, value):
    with open(aic_pickle_path(ctx, config, channel, kind, value), "rb") as file:
        return pickle.load(file)


def display_series(channel, all_results):
    role = CHANNEL_SPECS[channel]["fit_role"]
    arr = np.asarray(all_results, dtype=float)

    if role == "fk_mpsi":
        return [
            (r"$f_K$", arr[:, 0]),
            (r"$m_\Psi$", arr[:, 1]),
        ]

    mellin = moment_role_to_mellin(role, arr[:, 0])
    return [(rf"${moment_role_label(role)}$", mellin)]


def best_display_values(channel, best_fit):
    role = CHANNEL_SPECS[channel]["fit_role"]

    if role == "fk_mpsi":
        fk_err = tb.Bootstrap_erro(best_fit.boots_res[:, 0])
        mpsi_err = tb.Bootstrap_erro(best_fit.boots_res[:, 1])
        return [
            (r"$f_K$", best_fit.res[0], fk_err),
            (r"$m_\Psi$", best_fit.res[1], mpsi_err),
        ]

    mellin_value = moment_role_to_mellin(role, best_fit.res[0])
    mellin_boots = moment_role_to_mellin(role, best_fit.boots_res[:, 0])
    mellin_err = tb.Bootstrap_erro(mellin_boots)
    return [(rf"${moment_role_label(role)}$", mellin_value, mellin_err)]


def format_subset_index(value):
    value = float(value)
    rounded = round(value)
    if np.isclose(value, rounded):
        return str(int(rounded))
    return f"{value:g}"


def subset_range_labels(config, result, count):
    subsets = getattr(result, "all_subsets", None)
    ranges = getattr(result, "all_ranges", None)
    ini, _ = channel_fit_range(config, result.channel)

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

            labels.append(f"{format_subset_index(start)}-{format_subset_index(end)}")
        return labels

    if ranges is not None and len(ranges) == count:
        return [
            f"{format_subset_index(start)}-{format_subset_index(end)}"
            for start, end in ranges
        ]

    return [str(idx) for idx in range(count)]


def show_plot_nonblocking(plt):
    plt.show(block=False)
    plt.pause(0.1)


def wait_for_open_plots():
    if SHOW_PLOTS:
        import matplotlib.pyplot as plt

        plt.show(block=True)


def plot_aic_scan(ctx, config, result):
    import matplotlib.pyplot as plt

    rel_aic = np.asarray(result.all_rel_aic, dtype=float)
    chi = np.asarray(result.all_chi_square, dtype=float)
    xidx = np.arange(len(rel_aic))
    xlabels = subset_range_labels(config, result, len(rel_aic))
    best_idx = int(np.argmax(rel_aic))
    best_subset_label = xlabels[best_idx]
    series = display_series(result.channel, result.all_results)

    fig, axes = plt.subplots(
        len(series) + 1,
        1,
        figsize=(10, 3.0 + 2.4 * len(series)),
        dpi=150,
        sharex=True,
    )
    axes = np.atleast_1d(axes)

    title = (
        f"AIC scan: {ctx.conf_name}, {result.channel}, "
        f"{descriptor_label(result.kind, result.value)}"
    )
    axes[0].set_title(title)

    for ax, (ylabel, values) in zip(axes[:-1], series):
        scatter = ax.scatter(xidx, values, c=rel_aic, cmap="viridis", s=36)
        ax.scatter(xidx[best_idx], values[best_idx], marker="*", s=220, color="red", label="best")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.colorbar(scatter, ax=ax, label="relative AIC weight")

    ax = axes[-1]
    ax.plot(xidx, rel_aic, marker="o", ms=3, linewidth=1.2, label="relative AIC")
    ax2 = ax.twinx()
    ax2.plot(xidx, chi, color="tab:red", marker=".", ms=3, linewidth=1.0, alpha=0.65, label=r"$\chi^2$")
    ax.axvline(best_idx, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(xidx)
    ax.set_xticklabels(xlabels, rotation=90, fontsize=6)
    ax.set_xlabel("subset index (ini-fin)")
    ax.set_ylabel("relative AIC weight")
    ax2.set_ylabel(r"$\chi^2$")
    ax.grid(alpha=0.3)

    best_text = ", ".join(
        f"{label}={value:.3e}+/-{err:.1e}"
        for label, value, err in best_display_values(result.channel, result.best_fit)
    )
    ax.text(
        0.01,
        0.98,
        f"best subset: {best_subset_label}\n"
        f"best range: {result.best_range[0]} to {result.best_range[1]}\n"
        f"{best_text}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8, "edgecolor": "0.7"},
    )

    plt.tight_layout()

    path = aic_plot_path(ctx, config, result.channel, result.kind, result.value)
    if SAVE_PLOTS:
        os.makedirs(AIC_OUTPUT_DIR, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved plot: {path}")
    if SHOW_PLOTS:
        show_plot_nonblocking(plt)
    else:
        plt.close(fig)
    return path


def run_aic_scans(config):
    ctx = load_context(config)
    all_scans = {}

    for kind, value in make_descriptors(config):
        key = descriptor_tag(kind, value)
        all_scans[key] = {}

        even_im = scan_aic_channel(ctx, config, "even_im", kind, value)
        all_scans[key]["even_im"] = even_im

        for channel in config.channels:
            if channel == "even_im":
                continue
            scan = scan_aic_channel(ctx, config, channel, kind, value, base_fit=even_im.best_fit)
            all_scans[key][channel] = scan

    return ctx, all_scans


def load_aic_scans(config):
    ctx = load_context(config)
    all_scans = {}

    for kind, value in make_descriptors(config):
        key = descriptor_tag(kind, value)
        all_scans[key] = {}
        for channel in config.channels:
            all_scans[key][channel] = load_aic_scan(ctx, config, channel, kind, value)

    return ctx, all_scans


def run_config(config):
    if RUN_AIC:
        return run_aic_scans(config)
    if LOAD_EXISTING:
        ctx, scans = load_aic_scans(config)
        for model_scans in scans.values():
            for scan in model_scans.values():
                plot_aic_scan(ctx, config, scan)
        return ctx, scans
    raise RuntimeError("Set RUN_AIC=True or LOAD_EXISTING=True.")


if __name__ == "__main__":
    run_config(config)
    wait_for_open_plots()
