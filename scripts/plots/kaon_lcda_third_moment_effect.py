import argparse

import numpy as np
import matplotlib.pyplot as plt


# Bali/RQCD continuum-limit kaon LCDA first two moments, MSbar at mu = 2 GeV.
# arXiv:1903.08038v3 addendum: a1^K = 0.0525, a2^K = 0.106.
BALI_A1 = 0.0525
BALI_A2 = 0.106

# Set this to -1.0 if your xi = 2x - 1 convention uses the opposite quark ordering.
ODD_MOMENT_SIGN = 1.0


def c1_gegenbauer_3half(xi):
    return 3.0 * xi


def c2_gegenbauer_3half(xi):
    return 1.5 * (5.0 * xi**2 - 1.0)


def c3_gegenbauer_3half(xi):
    return 2.5 * (7.0 * xi**3 - 3.0 * xi)


def mellin_from_bali_a1_a2(a1=BALI_A1, a2=BALI_A2):
    xi1 = 3.0 * a1 / 5.0
    xi2 = (1.0 + (12.0 / 7.0) * a2) / 5.0
    return ODD_MOMENT_SIGN * xi1, xi2


def a3_from_mellin3(xi1, xi3):
    # <xi^3> = (3/7) <xi> + (4/21) a3
    return (21.0 / 4.0) * (xi3 - (3.0 / 7.0) * xi1)


def kaon_lcda_xi(xi, xi1, xi2, xi3=None):
    a1 = 5.0 * xi1 / 3.0
    a2 = (7.0 / 12.0) * (5.0 * xi2 - 1.0)
    a3 = 0.0 if xi3 is None else a3_from_mellin3(xi1, xi3)
    basis = (
        1.0
        + a1 * c1_gegenbauer_3half(xi)
        + a2 * c2_gegenbauer_3half(xi)
        + a3 * c3_gegenbauer_3half(xi)
    )
    return 0.75 * (1.0 - xi**2) * basis


def main():
    parser = argparse.ArgumentParser(
        description="Show an order-of-magnitude third Mellin moment effect on the kaon LCDA."
    )
    parser.add_argument("--output", default="kaon_lcda_third_moment_effect.png")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    xi1, xi2 = mellin_from_bali_a1_a2()
    # Only use illustrative values at the O(10^-2) level. These are not claimed
    # as final fit results; they are for visualizing the possible structure.
    xi3_candidates = [
        {
            "label": r"Bali baseline",
            "xi3": None,
            "color": "#555555",
            "linestyle": ":",
            "linewidth": 2.8,
        },
        {
            "label": r"small",
            "xi3": ODD_MOMENT_SIGN * 0.006,
            "color": "#56B4E9",
            "linestyle": "-.",
            "linewidth": 2.4,
        },
        {
            "label": r"middle",
            "xi3": ODD_MOMENT_SIGN * 0.018,
            "color": "#D55E00",
            "linestyle": "-",
            "linewidth": 2.6,
        },
        {
            "label": r"large",
            "xi3": ODD_MOMENT_SIGN * 0.030,
            "color": "#009E73",
            "linestyle": "--",
            "linewidth": 2.4,
        },
    ]

    xi = np.linspace(-1.0, 1.0, 900)
    bali_y = kaon_lcda_xi(xi, xi1, xi2)

    fig, (ax, ax_delta) = plt.subplots(
        2,
        1,
        figsize=(8.7, 5.9),
        dpi=160,
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.05], "hspace": 0.06},
    )

    for item in xi3_candidates:
        y = kaon_lcda_xi(xi, xi1, xi2, item["xi3"])
        if item["xi3"] is None:
            label = item["label"] + "\n" + r"$\langle\xi\rangle,\ \langle\xi^2\rangle$ only"
        else:
            label = item["label"] + "\n" + rf"$\langle\xi^3\rangle={item['xi3']:.3f}$"
        ax.plot(
            xi,
            y,
            color=item["color"],
            linestyle=item["linestyle"],
            linewidth=item["linewidth"],
            label=label,
        )
        ax_delta.plot(
            xi,
            y - bali_y,
            color=item["color"],
            linestyle=item["linestyle"],
            linewidth=item["linewidth"],
        )

    ax.set_ylabel(r"$\phi_K(\xi,\mu^2)$", fontsize=14)
    ax.set_title(
        rf"Bali fixed $\langle\xi\rangle={xi1:.4f}$, "
        rf"$\langle\xi^2\rangle={xi2:.4f}$; varying $\langle\xi^3\rangle$"
    )
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.02, 0.82)
    ax.grid(True, alpha=0.24)
    ax.tick_params(labelsize=11)

    ax_delta.axhline(0.0, color="#777777", linewidth=1.0)
    ax_delta.set_xlabel(r"$\xi=2x-1$", fontsize=14)
    ax_delta.set_ylabel(r"$\Delta\phi_K$", fontsize=13)
    ax_delta.set_ylim(-0.075, 0.075)
    ax_delta.grid(True, alpha=0.24)
    ax_delta.tick_params(labelsize=11)

    legend = ax.legend(
        loc="center left",
        bbox_to_anchor=(1.015, 0.5),
        fontsize=8.2,
        frameon=True,
        framealpha=0.94,
        labelspacing=0.7,
    )
    legend.get_frame().set_edgecolor("#cccccc")

    fig.savefig(args.output, bbox_inches="tight")
    if args.show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
