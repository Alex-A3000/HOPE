import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib import patheffects as pe


# RQCD continuum-limit result for the leading-twist kaon LCDA
# MSbar at mu = 2 GeV, arXiv:1903.08038v3 addendum:
#   a1^K = 0.0525(+0.0031/-0.0033)
#   a2^K = 0.106(+0.015/-0.016)
MU_GEV = 2.0
A1_K = 0.0525
A1_K_ERR_PLUS = 0.0031
A1_K_ERR_MINUS = 0.0033
A2_K = 0.106
A2_K_ERR_PLUS = 0.015
A2_K_ERR_MINUS = 0.016


def c1_gegenbauer_3half(xi):
    """C_1^{3/2}(xi)."""
    return 3.0 * xi


def c2_gegenbauer_3half(xi):
    """C_2^{3/2}(xi)."""
    return 1.5 * (5.0 * xi**2 - 1.0)


def moments_from_gegenbauer(a1, a2):
    """Convert Gegenbauer moments to xi moments."""
    xi1 = 3.0 * a1 / 5.0
    xi2 = (1.0 + (12.0 / 7.0) * a2) / 5.0
    return xi1, xi2


def gegenbauer_from_moments(xi1, xi2):
    """Convert xi moments to Gegenbauer moments."""
    a1 = 5.0 * xi1 / 3.0
    a2 = (7.0 / 12.0) * (5.0 * xi2 - 1.0)
    return a1, a2


def kaon_lcda_xi(xi, xi1, xi2):
    r"""
    Kaon LCDA in xi = 2x - 1:

        phi_K(xi, mu) = 3/4 (1 - xi^2)
                         [1 + a1 C_1^{3/2}(xi) + a2 C_2^{3/2}(xi)]

    normalized as integral_{-1}^{1} dxi phi_K(xi, mu) = 1.
    """
    a1, a2 = gegenbauer_from_moments(xi1, xi2)
    basis = 1.0 + a1 * c1_gegenbauer_3half(xi) + a2 * c2_gegenbauer_3half(xi)
    return 0.75 * (1.0 - xi**2) * basis


def add_fig_text_box(fig, xy, wh, text, fontsize, facecolor, edgecolor):
    box = FancyBboxPatch(
        xy,
        wh[0],
        wh[1],
        boxstyle="square,pad=0.004",
        transform=fig.transFigure,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
        zorder=5,
    )
    fig.patches.append(box)
    fig.text(
        xy[0] + 0.015,
        xy[1] + wh[1] / 2.0,
        text,
        fontsize=fontsize,
        va="center",
        ha="left",
        color="black",
        zorder=6,
    )


def main():
    parser = argparse.ArgumentParser(description="Plot the kaon LCDA from lattice-continuum moments.")
    parser.add_argument("--output", default="kaon_lcda_lattice_plot.png", help="output image file")
    parser.add_argument("--show", action="store_true", help="open an interactive matplotlib window")
    args = parser.parse_args()

    xi1_central, xi2_central = moments_from_gegenbauer(A1_K, A2_K)
    xi1_err_plus = 3.0 * A1_K_ERR_PLUS / 5.0
    xi1_err_minus = 3.0 * A1_K_ERR_MINUS / 5.0
    xi2_err_plus = (12.0 / 35.0) * A2_K_ERR_PLUS
    xi2_err_minus = (12.0 / 35.0) * A2_K_ERR_MINUS

    # Keep the central RQCD curve, plus two comparison curves that make the
    # kaon skewness easy to see in a presentation.
    moment_sets = [
        {
            "xi1": 0.0,
            "xi2": xi2_central,
            "label": rf"$\langle\xi\rangle=0$, $\langle\xi^2\rangle={xi2_central:.3f}$",
            "style": {"color": "#7f7f7f", "linestyle": ":", "linewidth": 2.1},
        },
        {
            "xi1": xi1_central,
            "xi2": xi2_central,
            "label": (
                rf"RQCD cont.: $\langle\xi\rangle={xi1_central:.4f}$, "
                rf"$\langle\xi^2\rangle={xi2_central:.4f}$"
            ),
            "style": {"color": "#0072B2", "linestyle": "-", "linewidth": 2.3},
        },
        {
            "xi1": 0.040,
            "xi2": xi2_central,
            "label": rf"$\langle\xi\rangle=0.040$, $\langle\xi^2\rangle={xi2_central:.3f}$",
            "style": {"color": "#009E73", "linestyle": "-.", "linewidth": 2.1},
        },
    ]

    xi = np.linspace(-1.0, 1.0, 600)

    orange = "#f47c20"
    peach = "#ffb48d"

    fig = plt.figure(figsize=(6.4, 6.6), facecolor="black")

    border = FancyBboxPatch(
        (0.015, 0.015),
        0.970,
        0.950,
        boxstyle="round,pad=0.018,rounding_size=0.18",
        transform=fig.transFigure,
        fill=False,
        edgecolor=orange,
        linewidth=2.2,
        zorder=1,
    )
    fig.patches.append(border)

    add_fig_text_box(
        fig,
        xy=(0.12, 0.925),
        wh=(0.24, 0.070),
        text="Kaon LCDA",
        fontsize=17,
        facecolor=peach,
        edgecolor=orange,
    )

    fig.text(
        0.66,
        0.825,
        r"$\phi_n(\mu^2)$",
        fontsize=20,
        color="#0096ff",
        fontweight="bold",
        ha="left",
        va="center",
    )
    fig.text(
        0.81,
        0.825,
        r"$C_n^{3/2}(\xi)$",
        fontsize=20,
        color="#78c850",
        fontweight="bold",
        ha="left",
        va="center",
    )

    banner = Rectangle(
        (0.105, 0.685),
        0.875,
        0.070,
        transform=fig.transFigure,
        facecolor=peach,
        edgecolor=orange,
        linewidth=1.5,
        zorder=4,
    )
    fig.patches.append(banner)
    fig.text(
        0.125,
        0.720,
        r"LCDA asymmetry is clearly visible when $\langle\xi\rangle>0$.",
        fontsize=16,
        color="black",
        va="center",
        zorder=5,
    )

    card = Rectangle(
        (0.035, 0.030),
        0.920,
        0.620,
        transform=fig.transFigure,
        facecolor="white",
        edgecolor="none",
        zorder=2,
    )
    fig.patches.append(card)

    ax = fig.add_axes([0.150, 0.125, 0.800, 0.510], facecolor="white", zorder=3)

    for item in moment_sets:
        y = kaon_lcda_xi(xi, item["xi1"], item["xi2"])
        ax.plot(xi, y, label=item["label"], **item["style"])

    ax.set_xlim(-1.10, 1.10)
    ax.set_ylim(-0.03, 0.78)
    ax.set_xlabel(r"$\xi$", fontsize=13)
    ax.set_ylabel(r"$\phi_K^{(2)}(\xi,\mu^2)$", fontsize=13)
    ax.set_xticks(np.linspace(-1.0, 1.0, 5))
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color("#5c5c5c")
        spine.set_linewidth(1.0)

    source_text = (
        rf"RQCD continuum, $\overline{{\rm MS}}$, $\mu={MU_GEV:.0f}$ GeV" "\n"
        rf"$a_1^K={A1_K:.4f}^{{+{A1_K_ERR_PLUS:.4f}}}_{{-{A1_K_ERR_MINUS:.4f}}}$, "
        rf"$a_2^K={A2_K:.3f}^{{+{A2_K_ERR_PLUS:.3f}}}_{{-{A2_K_ERR_MINUS:.3f}}}$" "\n"
        rf"$\langle\xi\rangle={xi1_central:.4f}^{{+{xi1_err_plus:.4f}}}_{{-{xi1_err_minus:.4f}}}$, "
        rf"$\langle\xi^2\rangle={xi2_central:.4f}^{{+{xi2_err_plus:.4f}}}_{{-{xi2_err_minus:.4f}}}$"
    )
    ann = ax.text(
        0.035,
        0.965,
        source_text,
        transform=ax.transAxes,
        fontsize=8.5,
        ha="left",
        va="top",
        color="black",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#bbbbbb", alpha=0.92),
    )
    ann.set_path_effects([pe.withSimplePatchShadow(offset=(1.2, -1.2), alpha=0.18)])

    leg = ax.legend(
        loc="lower center",
        fontsize=8.8,
        frameon=True,
        fancybox=True,
        framealpha=0.95,
        borderpad=0.5,
    )
    leg.get_frame().set_edgecolor("#dddddd")

    fig.savefig(args.output, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    if args.show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
