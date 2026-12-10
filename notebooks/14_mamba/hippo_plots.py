"""Matplotlib figures for the seminar on least squares and HiPPO.

The notebook supplies measure and transition. The plots leave all global
styles and the current Matplotlib backend intact. Use plt.show() as usual.
"""
from contextlib import contextmanager

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap


@contextmanager
def _style(theme):
    options = {
        "light": dict(bg="#ffffff", ink="#233449", muted="#5d7086",
                      grid="#d5dfea", plane="#eef3f9", blue="#3166b0",
                      green="#0d846f", red="#c44846", pale="#e5f4ef",
                      cold="#275eaa", warm="#b44b42", zero="#f2f5f9"),
        "dark": dict(bg="#1e1e1e", ink="#e8edf3", muted="#b0bccd",
                     grid="#46515e", plane="#283545", blue="#87b6ff",
                     green="#64cdb6", red="#fa9085", pale="#1a3c37",
                     cold="#2865af", warm="#ac493c", zero="#2b3441"),
    }
    if theme not in options:
        raise ValueError("theme must be 'light' or 'dark'")
    p = options[theme]
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10,
        "mathtext.fontset": "dejavusans", "text.usetex": False,
        "figure.facecolor": p["bg"], "savefig.facecolor": p["bg"],
        "axes.facecolor": p["bg"], "text.color": p["ink"],
        "axes.edgecolor": p["grid"], "axes.labelcolor": p["muted"],
        "xtick.color": p["muted"], "ytick.color": p["muted"],
        "figure.autolayout": False, "figure.constrained_layout.use": False
    }):
        yield p


def _arrow(ax, start, end, color, dashed=False):
    arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                            lw=1.9, linestyle=(0, (3, 2)) if dashed else "-",
                            shrinkA=0, shrinkB=0, color=color, zorder=3)
    ax.add_patch(arrow)


def plot_projection(*, theme="light"):
    """Show the same orthogonal decomposition in two inner product spaces.

    Arrows illustrate vectors in an abstract space. No time axis is used.
    """
    with _style(theme) as p:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=120)
        fig.subplots_adjust(left=.025, right=.975, bottom=.09, top=.83, wspace=.10)
        parts = [
            ("Векторы  ·  наименьшие квадраты", r"$b$", r"$M\widehat{x}$", r"$e=b-M\widehat{x}$",
             r"$\mathrm{col}(M)$", r"$M^{\mathrm{T}}e=0$"),
            ("Функции  ·  проекция истории", r"$u_t$", r"$\widehat{u}_t=\Phi_t z^\star$",
             r"$e_t=u_t-\widehat{u}_t$", r"$V_t=\mathrm{im}\,\Phi_t$",
             r"$\Phi_t^* e_t=0$"),
        ]
        for idx, (ax, labels) in enumerate(zip(axes, parts)):
            title, original, projected, error, space, normal = labels
            ax.set(xlim=(0, 10), ylim=(-.1, 6.2), aspect="equal")
            ax.axis("off")
            x = .053 + idx * .497
            fig.text(x, .93, title, fontsize=14, weight="bold", va="top")
            fig.text(x, .067, normal, fontsize=13, color=p["ink"], va="center")
            ax.add_patch(Polygon([(.28, .36), (7.76, .36), (9.42, 2.49),
                                  (1.94, 2.49)], closed=True,
                                 fc=p["plane"], ec=p["grid"], lw=1))
            O, P, U = (1.90, 1.52), (6.51, 1.52), (6.51, 5.38)
            _arrow(ax, O, U, p["blue"])
            _arrow(ax, O, P, p["green"])
            _arrow(ax, P, U, p["red"], True)
            ax.plot([6.19, 6.19, 6.51], [1.52, 1.84, 1.84],
                    lw=1.05, color=p["muted"])
            ax.scatter(*O, s=15, c=p["ink"], zorder=4)
            ax.text(1.73, 1.21, r"$0$", ha="right", fontsize=10)
            ax.text(3.62, 3.83, original, fontsize=15, color=p["blue"], ha="center")
            ax.text(4.29, 1.06, projected, fontsize=12.5, color=p["green"],
                    ha="center", va="center")
            ax.text(6.78, 3.40, error, fontsize=11.5, color=p["red"], va="center")
            ax.text(8.14, 2.03, space, ha="center", fontsize=10, color=p["muted"])
        fig.add_artist(plt.Line2D([.5, .5], [.08, .92], lw=.9,
                                  transform=fig.transFigure, color=p["grid"]))
    return fig, axes


def plot_memory_windows(measure, *, theme="light"):
    """Compare densities in physical time at t=2 and 3, with theta=1.

    For scaled LegS the age density is transformed back using |da/ds|=1/s.
    Integrals are unaffected by how the endpoints are defined.
    """
    with _style(theme) as p:
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 4.72), dpi=120)
        fig.subplots_adjust(left=.097, right=.967, bottom=.17, top=.78,
                            wspace=.21, hspace=.50)
        fig.text(.097, .953, "LegT  ·  окно сдвигается", weight="bold",
                 va="top", fontsize=13.2)
        fig.text(.572, .953, "LegS  ·  интервал растёт", weight="bold",
                 va="top", fontsize=13.2)
        fig.text(.097, .843, r"$t-1<s<t$    •    ширина окна равна 1",
                 color=p["muted"], fontsize=10)
        fig.text(.572, .843, r"$0<s<t$    •    учитываем всю историю",
                 color=p["muted"], fontsize=10)
        for row, t in enumerate([2., 3.]):
            fig.text(.014, .658 - row*.366, rf"$t={t:g}$", va="center",
                     fontsize=12, color=p["ink"])
            for col, method in enumerate(("legt", "legs")):
                ax = axes[row, col]
                lo = t - 1 if col == 0 else 0.
                inside = np.linspace(lo, t, 401)[1:-1]
                if col == 0:
                    w = np.asarray(measure(method)(t-inside))
                    color, label = p["green"], r"$1$"
                else:
                    a = np.log(t/inside)
                    w = np.asarray(measure(method)(a)) / inside
                    color, label = p["blue"], rf"$1/{t:g}$"
                pos = np.r_[lo, inside, t]
                heights = np.r_[w[0], w, w[-1]]
                mid = (lo + t)/2
                ax.set(xlim=(-.17, 3.40), ylim=(-.067, 1.34), xticks=[0, 1, 2, 3])
                ax.spines[:].set_visible(False)
                ax.set_yticks([])
                ax.set_ylabel(r"$\rho_t(s)$", fontsize=10, labelpad=4)
                ax.tick_params(axis="x", length=0, pad=3, labelsize=9)
                ax.axhline(0, color=p["grid"], lw=1)
                ax.fill_between(pos, 0, heights, color=color, alpha=.12)
                ax.vlines([lo, t], 0, [w[0], w[-1]], lw=1.15,
                          color=color, ls=(0, (3, 2)), alpha=.85)
                ax.plot(pos, heights, color=color, lw=2.2)
                ax.text(mid, w[len(w)//2]+.075, label, ha="center", va="bottom",
                        fontsize=11, color=color)
                if col == 0:
                    ax.scatter([lo, t], [w[0], w[-1]], s=19, ec=color, fc=p["bg"], zorder=4)
                    ax.scatter([lo, t], [0, 0], s=12, color=color, zorder=4)
                if row == 1:
                    ax.set_xlabel(r"Время поступления отсчёта $s$", labelpad=8)
    return fig, axes


def plot_transition(transition, N=4, *, theme="light"):
    """Display the actual two pairs (A, B) on a shared diverging scale."""
    if not isinstance(N, (int, np.integer)) or not 1 <= N <= 8:
        raise ValueError("Choose 1 to 8 rows for this annotated figure")
    matrices = [transition(m, N) for m in ("legt", "legs")]
    limit = max(float(np.max(np.abs(v))) for ab in matrices for v in ab)
    with _style(theme) as p:
        cmap = LinearSegmentedColormap.from_list(
            "transition_signed", [p["cold"], p["zero"], p["warm"]], N=257)
        fig = plt.figure(figsize=(11.2, 4.72), dpi=120)
        axes = np.empty((2, 2), dtype=object)
        # Separate the input column B from the N columns of A.
        for i, ((A, B), title) in enumerate(zip(matrices, [
                "LegT  ·  плотная матрица", "LegS  ·  нижнетреугольная матрица"])):
            x = .085 + .493*i
            fig.text(x-.027, .954, title, weight="bold", fontsize=13.2, va="top")
            gap, width = .033, .349/(N+1)
            height = .59
            for j, (vals, left, label) in enumerate(
                    [(A, x, r"$A$"), (B, x+N*width+gap, r"$B$")]):
                cols = vals.shape[1]
                ax = fig.add_axes([left, .186, width*cols, height])
                axes[i, j] = ax
                ax.imshow(vals, aspect="auto", interpolation="nearest", vmin=-limit,
                          vmax=limit, cmap=cmap, origin="upper")
                ax.set_title(label, fontsize=13, pad=9)
                ax.set_xticks(np.arange(cols) if j == 0 else [])
                ax.set_yticks(np.arange(N) if j == 0 else [])
                if j == 0:
                    ax.set_ylabel(r"$n$", rotation=0, labelpad=12, va="center", fontsize=11)
                    ax.text(1.055, -.04, r"$m$", fontsize=11, color=p["muted"],
                            ha="center", va="top", transform=ax.transAxes)
                ax.tick_params(length=0, pad=5, labelsize=9)
                ax.spines[:].set_visible(False)
                for n, m in np.ndindex(vals.shape):
                    val = float(vals[n, m])
                    # Keep exact zero and integral entries visually distinct.
                    s = "0" if val == 0 else (f"{val:.0f}" if np.isclose(val, round(val))
                                              else f"{val:.2f}".replace(".", ","))
                    s = s.replace("-", "−")
                    fg = "#ffffff" if abs(val) >= .69*limit or theme == "dark" else p["ink"]
                    if val == 0:
                        fg = p["muted"]
                    ax.text(m, n, s, ha="center", va="center", color=fg,
                            fontsize=min(11.5, 47/N), weight="regular" if val == 0 else "normal")
                    ax.add_patch(Rectangle((m-.5, n-.5), 1, 1, fill=False, ec=p["bg"], lw=1.6))
        fig.text(.058, .046, r"Строка $n$ соответствует производной $\dot z_n$.",
                 color=p["muted"], fontsize=9.5)
        fig.text(.55, .046, r"Столбец $m$ связан с $z_m$, столбец $B$ — со входом $u(t)$.",
                 color=p["muted"], fontsize=9.5)
    return fig, axes

