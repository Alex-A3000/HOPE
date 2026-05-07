# -*- coding: utf-8 -*-
"""
Run and plot model comparisons for diffR channels.

Edit the CONFIG block below, then run this file.
"""

from diffR_functions import (
    RunConfig,
    fit_all_channels,
    load_all_channel_results,
    plot_all_channel_comparisons,
)


# -----------------------------
# CONFIG
# -----------------------------
RUN_FITS = False
LOAD_EXISTING_FITS = True

config = RunConfig(
    ensemble_index=1,       # B452
    heavy_index=1,          # kappa_hs[1] = "0.124500"
    channels=("even_im", "even_re"), # "even_im", "even_re", "odd_re", "odd_im"
    model_kinds=("tree", "one_loop", "mu_q"), # "tree", "one_loop", "mu_q"
    fit_ranges={
        "even_im": (3, 7),
        "even_re": (3, 7),
        "odd_re": (3, 7),
        "odd_im": (3, 7),
    },
    mu_list=(1.5,),
    rlist=(1.0,),
    bsteps=10,
    n_jobs=10,
    quad_limit=300,
    quad_epsabs=1e-7,
    quad_epsrel=1e-6,
    x_dense_points=20,
    output_dir="OneLoopfitting2",
)


# -----------------------------
# RUN
# -----------------------------
if RUN_FITS:
    results = fit_all_channels(config)
elif LOAD_EXISTING_FITS:
    results = load_all_channel_results(config)
else:
    raise RuntimeError("Set RUN_FITS=True or LOAD_EXISTING_FITS=True.")

plot_all_channel_comparisons(results, save=True, show=True)
