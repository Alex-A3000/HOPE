# -*- coding: utf-8 -*-
"""
Global four-channel fit for diffR models.

This fits even_im, even_re, odd_re, and odd_im together with shared
parameters:

    fk, mpsi, a1, a2

where a2 is used by even channels and a1 is used by odd channels.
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
    Mmoment2Gmoment,
    RunConfig,
    channel_data,
    channel_fit_range,
    enabled_model_kinds,
    load_context,
)


# -----------------------------
# CONFIG
# -----------------------------
RUN_FITS = True
LOAD_EXISTING_FITS = False
SAVE_PLOTS = True
SHOW_PLOTS = True

config = RunConfig(
    ensemble_index=1,       # B452
    heavy_index=1,          # kappa_hs[1] = "0.124500"
    channels=("even_im", "even_re", "odd_re", "odd_im"),
    model_kinds=("mu_q"),
    fit_ranges={
        "even_im": (3, 7),
        "even_re": (3, 7),
        "odd_re": (3, 7),
        "odd_im": (3, 7),
    },
    mu_list=(2.0, 1.5),
    rlist=(1.0,),
    bsteps=10,
    n_jobs=4,
    quad_limit=300,
    quad_epsabs=1e-7,
    quad_epsrel=1e-6,
    x_dense_points=40,
    output_dir="OneLoopfitting2",
)

GLOBAL_P0 = (3.3e-2, 0.8, 0.05, 0.10)  # fk, mpsi, a1, a2
GLOBAL_BOUNDS = (
    (0.01, 0.10),   # fk
    (0.0, 10.0),    # mpsi
    (-1.0, 1.0),    # a1
    (-1.0, 1.0),    # a2
)


@dataclass
class GlobalFitEntry:
    kind: str
    value: float | None
    fit: object

    @property
    def key(self):
        if self.kind == "tree":
            return "tree"
        if self.kind == "one_loop":
            return f"one_loop_mu{self.value:.2f}".replace(".", "p")
        if self.kind == "mu_q":
            return f"mu_q_R{self.value:.2f}".replace(".", "p")
        raise ValueError(f"Unknown kind: {self.kind}")


class GlobalChannelModel(ChannelModel):
    """ChannelModel wrapper that receives global parameters."""

    def __init__(self, ctx, config, channel, kind, scale_value=None):
        super().__init__(
            ctx=ctx,
            config=config,
            channel=channel,
            kind=kind,
            scale_value=scale_value,
            base_params=None,
        )
        self._global_params = None

    def __call__(self, taus, fk, mpsi, a1, a2):
        moment = a2 if self.spec["moment"] == "even" else a1
        self._global_params = (fk, mpsi, moment)
        return super().__call__(taus)

    def params_for_loop(self, *a):
        if self._global_params is None:
            raise RuntimeError("Global parameters were not set before model evaluation.")
        return self._global_params


def descriptor_label(kind, value):
    if kind == "tree":
        return "Tree"
    if kind == "one_loop":
        return rf"1-loop, $\mu={value:.2f}$"
    if kind == "mu_q":
        return rf"1-loop, $\mu=RQ$, $R={value:.2f}$"
    raise ValueError(f"Unknown model kind: {kind}")


def descriptor_filename(ctx, h, kind, value, output_dir):
    if kind == "tree":
        tag = "tree"
    elif kind == "one_loop":
        tag = f"mu{value:.2f}".replace(".", "p")
    elif kind == "mu_q":
        tag = f"R{value:.2f}".replace(".", "p")
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    return os.path.join(output_dir, f"{ctx.conf_name}{KAPPA_HS[h]}_global_4ch_{tag}.pickle")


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


def build_global_data(ctx, config):
    means = []
    boots = []
    taus_by_channel = {}

    for channel in config.channels:
        mean, boot = channel_data(ctx, channel, config.heavy_index)
        ini, fin = channel_fit_range(config, channel)
        means.append(mean[ini:fin])
        boots.append(boot[ini:fin, :])
        taus_by_channel[channel] = ctx.t_space[ini:fin]

    global_mean = np.concatenate(means)
    global_boot = np.concatenate(boots, axis=0)
    x_dummy = np.arange(len(global_mean))
    return x_dummy, global_mean, global_boot, taus_by_channel


def make_global_model(ctx, config, kind, value, taus_by_channel):
    models = {
        channel: GlobalChannelModel(ctx, config, channel, kind, scale_value=value)
        for channel in config.channels
    }

    def global_model(x_dummy, fk, mpsi, a1, a2):
        del x_dummy
        values = [
            models[channel](taus_by_channel[channel], fk, mpsi, a1, a2)
            for channel in config.channels
        ]
        return np.concatenate(values)

    return global_model, models


def fit_one_global_model(ctx, config, kind, value):
    x_dummy, global_mean, global_boot, taus_by_channel = build_global_data(ctx, config)
    model, _ = make_global_model(ctx, config, kind, value, taus_by_channel)

    fit = tb.Fit_cov(
        model,
        x_dummy,
        global_mean,
        global_boot,
        p0=list(GLOBAL_P0),
        bounds=list(GLOBAL_BOUNDS),
        bsteps=config.bsteps,
        maxfev=1e7,
        shows=True,
    )

    filename = descriptor_filename(ctx, config.heavy_index, kind, value, config.output_dir)
    os.makedirs(config.output_dir, exist_ok=True)
    with open(filename, "wb") as file:
        pickle.dump(fit, file)

    print_global_fit_summary(kind, value, fit, filename)
    return GlobalFitEntry(kind=kind, value=value, fit=fit)


def fit_global_models(config):
    ctx = load_context(config)
    entries = []
    for kind, value in make_descriptors(config):
        entries.append(fit_one_global_model(ctx, config, kind, value))
    return ctx, entries


def load_global_models(config):
    ctx = load_context(config)
    entries = []
    for kind, value in make_descriptors(config):
        filename = descriptor_filename(ctx, config.heavy_index, kind, value, config.output_dir)
        with open(filename, "rb") as file:
            fit = pickle.load(file)
        entries.append(GlobalFitEntry(kind=kind, value=value, fit=fit))
    return ctx, entries


def param_errors(fit):
    if getattr(fit, "boots_res", None) is None or len(fit.boots_res) == 0:
        return [np.nan] * 4
    return [tb.Bootstrap_erro(fit.boots_res[:, i]) for i in range(4)]


def global_mellin_moments(fit):
    m1 = Mmoment2Gmoment(fit.res[2], n=1, inv=True)
    m2 = Mmoment2Gmoment(fit.res[3], n=2, inv=True)

    if getattr(fit, "boots_res", None) is None or len(fit.boots_res) == 0:
        return m1, m2, np.nan, np.nan

    m1_boots = Mmoment2Gmoment(fit.boots_res[:, 2], n=1, inv=True)
    m2_boots = Mmoment2Gmoment(fit.boots_res[:, 3], n=2, inv=True)
    return m1, m2, tb.Bootstrap_erro(m1_boots), tb.Bootstrap_erro(m2_boots)


def print_global_fit_summary(kind, value, fit, filename):
    errs = param_errors(fit)
    m1, m2, m1_err, m2_err = global_mellin_moments(fit)
    print("")
    print(descriptor_label(kind, value))
    print(f"  fk   = {fit.res[0]:.6e} +- {errs[0]:.3e}")
    print(f"  mpsi = {fit.res[1]:.6e} +- {errs[1]:.3e}")
    print(f"  M1   = {m1:.6e} +- {m1_err:.3e}")
    print(f"  M2   = {m2:.6e} +- {m2_err:.3e}")
    print(f"  chi2 = {fit.chi:.6e}")
    print(f"  file = {filename}")


def global_plot_label(entry):
    fit = entry.fit
    errs = param_errors(fit)
    m1, m2, m1_err, m2_err = global_mellin_moments(fit)
    return (
        descriptor_label(entry.kind, entry.value)
        + "\n"
        + rf"$\chi^2$: {fit.chi:.3f}"
        + "\n"
        + rf"$f_K$: {fit.res[0]:.2e} $\pm$ {errs[0]:.1e}"
        + "\n"
        + rf"$m_\Psi$: {fit.res[1]:.2e} $\pm$ {errs[1]:.1e}"
        + "\n"
        + rf"$M_1$: {m1:.2e} $\pm$ {m1_err:.1e}, "
        + rf"$M_2$: {m2:.2e} $\pm$ {m2_err:.1e}"
    )


def evaluate_channel(ctx, config, channel, entry, taus, params):
    model = GlobalChannelModel(ctx, config, channel, entry.kind, scale_value=entry.value)
    return model(taus, *params)


def add_global_entry_to_axis(ax, ctx, config, channel, entry, x_data, x_dense):
    mean_dense = evaluate_channel(ctx, config, channel, entry, x_dense, entry.fit.res)
    mean_data = evaluate_channel(ctx, config, channel, entry, x_data, entry.fit.res)

    if getattr(entry.fit, "boots_res", None) is not None and len(entry.fit.boots_res) > 0:
        band_vals = np.array(
            [evaluate_channel(ctx, config, channel, entry, x_dense, pars) for pars in entry.fit.boots_res]
        )
        band_err = tb.Bootstrap_erro(band_vals, 0)
    else:
        band_err = np.zeros_like(mean_dense)

    line = ax.plot(x_dense, mean_dense, linewidth=2, label=global_plot_label(entry))[0]
    ax.fill_between(
        x_dense,
        mean_dense - band_err,
        mean_dense + band_err,
        alpha=0.15,
        color=line.get_color(),
    )
    ax.plot(x_data, mean_data, linestyle="", marker="x", ms=5, color=line.get_color())


def plot_global_channel(ctx, config, entries, channel, save=True, show=True):
    import matplotlib.pyplot as plt

    mean, boot = channel_data(ctx, channel, config.heavy_index)
    x_data = np.array(ctx.t_space)
    x_dense = np.linspace(x_data[0], x_data[-1], config.x_dense_points)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.grid(color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_title(f"Global fit: {CHANNEL_SPECS[channel]['title']} for {ctx.conf_name}")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$R(\tau)$")

    ax.errorbar(
        x_data,
        mean,
        yerr=tb.Bootstrap_erro(boot, 1),
        linestyle="",
        marker="s",
        ms=4,
        capsize=3,
        color="black",
        label="data",
    )

    for entry in entries:
        add_global_entry_to_axis(ax, ctx, config, channel, entry, x_data, x_dense)

    leg = ax.legend(loc="best", fontsize=8)
    for text, handle in zip(leg.get_texts(), leg.legend_handles):
        try:
            text.set_color(handle.get_color())
        except Exception:
            pass

    plt.tight_layout()

    plot_path = os.path.join(
        config.output_dir,
        f"{ctx.conf_name}{KAPPA_HS[config.heavy_index]}_{channel}_global_4ch_comparison.png",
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


def plot_global_comparisons(ctx, config, entries, save=True, show=True):
    paths = {}
    for channel in config.channels:
        paths[channel] = plot_global_channel(ctx, config, entries, channel, save=save, show=show)
    return paths


if RUN_FITS:
    ctx, entries = fit_global_models(config)
elif LOAD_EXISTING_FITS:
    ctx, entries = load_global_models(config)
else:
    raise RuntimeError("Set RUN_FITS=True or LOAD_EXISTING_FITS=True.")

plot_global_comparisons(ctx, config, entries, save=SAVE_PLOTS, show=SHOW_PLOTS)
