import argparse
from math import sqrt

import numpy as np
import matplotlib.pyplot as plt


# The sign follows the convention in the cited K+ LCDA moment papers.
# Set XI1_SIGN = -1.0 if your xi = 2x - 1 uses the opposite quark ordering.
XI1_SIGN = 1.0


STUDIES = [
    {
        "name": "RQCD/Bali et al. 2020",
        "xi1": XI1_SIGN * 0.03150,
        "xi1_plus": 0.00186,
        "xi1_minus": 0.00198,
        "xi2": 0.23634,
        "xi2_plus": 0.00514,
        "xi2_minus": 0.00549,
        "color": "#0072B2",
        "linestyle": "-",
        "linewidth": 2.6,
        "zorder": 5,
    },
    {
        "name": "Arthur et al. 2011",
        "xi1": XI1_SIGN * 0.036,
        "xi1_plus": sqrt(0.001**2 + 0.002**2),
        "xi1_minus": sqrt(0.001**2 + 0.002**2),
        "xi2": 0.260,
        "xi2_plus": sqrt(0.010**2 + 0.010**2),
        "xi2_minus": sqrt(0.010**2 + 0.010**2),
        "color": "#D55E00",
        "linestyle": "--",
        "linewidth": 2.2,
        "zorder": 4,
    },
    {
        "name": "Braun et al. 2006",
        # Paper quotes a1^K = 0.0453(9)(29), a2^K = 0.175(18)(47).
        # Converted by <xi> = 3 a1 / 5 and <xi^2> = [1 + (12/7) a2] / 5.
        "xi1": XI1_SIGN * (3.0 / 5.0) * 0.0453,
        "xi1_plus": (3.0 / 5.0) * sqrt(0.0009**2 + 0.0029**2),
        "xi1_minus": (3.0 / 5.0) * sqrt(0.0009**2 + 0.0029**2),
        "xi2": (1.0 + (12.0 / 7.0) * 0.175) / 5.0,
        "xi2_plus": (12.0 / 35.0) * sqrt(0.018**2 + 0.047**2),
        "xi2_minus": (12.0 / 35.0) * sqrt(0.018**2 + 0.047**2),
        "color": "#009E73",
        "linestyle": "-.",
        "linewidth": 2.2,
        "zorder": 3,
    },
]


def c1_gegenbauer_3half(xi):
    return 3.0 * xi


def c2_gegenbauer_3half(xi):
    return 1.5 * (5.0 * xi**2 - 1.0)


def gegenbauer_from_mellin(xi1, xi2):
    a1 = 5.0 * xi1 / 3.0
    a2 = (7.0 / 12.0) * (5.0 * xi2 - 1.0)
    return a1, a2


def kaon_lcda_xi(xi, xi1, xi2):
    a1, a2 = gegenbauer_from_mellin(xi1, xi2)
    return 0.75 * (1.0 - xi**2) * (
        1.0 + a1 * c1_gegenbauer_3half(xi) + a2 * c2_gegenbauer_3half(xi)
    )


def lcda_band_from_mellin_errors(xi, study):
    xi1_low = study["xi1"] - study["xi1_minus"]
    xi1_high = study["xi1"] + study["xi1_plus"]
    xi2_low = study["xi2"] - study["xi2_minus"]
    xi2_high = study["xi2"] + study["xi2_plus"]

    curves = []
    for xi1_value in (xi1_low, xi1_high):
        for xi2_value in (xi2_low, xi2_high):
            curves.append(kaon_lcda_xi(xi, xi1_value, xi2_value))
    curves = np.asarray(curves)
    return curves.min(axis=0), curves.max(axis=0)


def fmt_pm(value, plus, minus=None, digits=4):
    if minus is None or abs(plus - minus) < 5e-7:
        return rf"{value:.{digits}f}\pm{plus:.{digits}f}"
    return rf"{value:.{digits}f}^{{+{plus:.{digits}f}}}_{{-{minus:.{digits}f}}}"


def legend_label(study):
    xi1 = fmt_pm(study["xi1"], study["xi1_plus"], study["xi1_minus"], digits=4)
    xi2 = fmt_pm(study["xi2"], study["xi2_plus"], study["xi2_minus"], digits=4)
    return study["name"] + "\n" + rf"$\langle\xi\rangle={xi1}$, $\langle\xi^2\rangle={xi2}$"


def main():
    parser = argparse.ArgumentParser(
        description="Compare kaon LCDA curves reconstructed from Mellin moments."
    )
    parser.add_argument("--output", default="kaon_lcda_mellin_comparison.png")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    xi = np.linspace(-1.0, 1.0, 800)

    fig, ax = plt.subplots(figsize=(7.1, 5.1), dpi=160)

    for study in STUDIES:
        y = kaon_lcda_xi(xi, study["xi1"], study["xi2"])
        y_low, y_high = lcda_band_from_mellin_errors(xi, study)

        ax.fill_between(
            xi,
            y_low,
            y_high,
            color=study["color"],
            alpha=0.16,
            linewidth=0,
            zorder=study["zorder"] - 1,
        )
        ax.plot(
            xi,
            y,
            color=study["color"],
            linestyle=study["linestyle"],
            linewidth=study["linewidth"],
            label=legend_label(study),
            zorder=study["zorder"],
        )

    ax.set_xlabel(r"$\xi=2x-1$", fontsize=14)
    ax.set_ylabel(r"$\phi_K(\xi,\mu^2)$", fontsize=14)
    ax.set_title(r"Kaon LCDA from Mellin Moments ($\overline{\mathrm{MS}}$, $\mu=2$ GeV)")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.02, 0.82)
    ax.set_xticks(np.linspace(-1.0, 1.0, 5))
    ax.grid(True, alpha=0.22)
    ax.tick_params(labelsize=12)

    legend = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        fontsize=8.8,
        frameon=True,
        framealpha=0.94,
        borderpad=0.7,
        labelspacing=0.8,
    )
    legend.get_frame().set_edgecolor("#cccccc")

    ax.text(
        0.03,
        0.96,
        "Bands: quoted moment uncertainties propagated through the two-moment ansatz",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#333333",
    )

    fig.tight_layout()
    fig.savefig(args.output, bbox_inches="tight")
    if args.show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
