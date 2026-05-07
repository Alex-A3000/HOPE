# -*- coding: utf-8 -*-
"""Batch runner for AIC_plot.py over all ensembles and heavy-quark masses."""

from dataclasses import replace

import AIC_plot as single
from diffR_functions import ENSEMBLES, KAPPA_HS


BATCH_ENSEMBLE_INDICES = tuple(range(len(ENSEMBLES)))
BATCH_HEAVY_INDICES = tuple(range(len(KAPPA_HS)))


def iter_batch_configs(base_config):
    for ensemble_index in BATCH_ENSEMBLE_INDICES:
        for heavy_index in BATCH_HEAVY_INDICES:
            yield replace(
                base_config,
                ensemble_index=ensemble_index,
                heavy_index=heavy_index,
            )


def run_batch(base_config):
    all_scans = {}
    for batch_config in iter_batch_configs(base_config):
        conf_name = ENSEMBLES[batch_config.ensemble_index][0]
        print("")
        print(
            f"=== {conf_name}, kappa_h={KAPPA_HS[batch_config.heavy_index]}, "
            f"data={batch_config.data_dir}, n_jobs={batch_config.n_jobs} ==="
        )
        ctx, scans = single.run_config(batch_config)
        all_scans[(ctx.conf_name, KAPPA_HS[batch_config.heavy_index])] = scans
    return all_scans


if __name__ == "__main__":
    run_batch(single.config)
    single.wait_for_open_plots()
