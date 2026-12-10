"""Matplotlib illustrations for the notebook's own basis and measure functions.

This module contains presentation code only. Numerical values are obtained
from the callbacks supplied by the notebook; no alternative basis is used.
"""

import numpy as np


def _as_numpy(values):
    """Accept a NumPy array or an ordinary PyTorch tensor."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def plot_legendre_basis(basis, measure, *, N=4, max_age_legs=4.0, theme="light"):
    """Compare LegT and the exponential-coordinate LegS functions, with c=0.

    Parameters
    ----------
    basis, measure : callable
        The functions defined in the seminar notebook. In particular, basis
        must accept (method, N, vals, c=0, truncate_measure=False).
    N : int
        Number of functions to draw; the seminar uses the first four.
    max_age_legs : float
        Visible portion of the LegS half-line. This is a viewport limit,
        not a finite memory window or a truncation of the numerical basis.
    theme : {"light", "dark"}
        Explicit figure palette, independent of the notebook UI theme.

    Returns
    -------
    fig, axes
        Ordinary Matplotlib Figure and a (2, 2) array of Axes. Columns are
        LegT/LegS; rows are basis values/weight density. Uses the current
        backend and leaves the global plotting style unchanged.

    Notes
    -----
    The upper panels deliberately request truncate_measure=False. The
    original LegT mask would set both endpoint rows to zero; the figure
    shows the polynomial endpoint values instead. The weight panels use
    the actual measure callback, including its endpoint convention.

    The x-axis is the argument a=vals. For the stationary SSM interpretation
    it is lag in chosen time units. Original scaled HiPPO-LegS instead uses
    a=log(t/s) to obtain the same formula from the ratio s/t. This plotting
    routine neither chooses a physical time map nor changes dynamics.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator

    if not isinstance(N, (int, np.integer)) or not 1 <= N <= 8:
        raise ValueError("N must be an integer from 1 to 8 for this illustration")
    max_age_legs = float(max_age_legs)
    if not np.isfinite(max_age_legs) or max_age_legs <= 0:
        raise ValueError("max_age_legs must be finite and positive")
    palettes = {
        "light": dict(bg="#ffffff", ink="#273448", muted="#66758a", grid="#dce3eb",
                      curves=["#748093", "#3166b0", "#178779", "#c98a2c",
                              "#9068aa", "#b76470", "#548b9c", "#8e9255"],
                      weight="#687d94"),
        "dark": dict(bg="#1e1e1e", ink="#e2e8f0", muted="#a6b0be", grid="#46515e",
                     curves=["#a7b0be", "#82acf1", "#6cc6b5", "#e5b467",
                             "#b99bd1", "#d793a0", "#8dc1ce", "#c4c58c"],
                     weight="#a6b8cf"),
    }
    if theme not in palettes:
        raise ValueError("theme must be 'light' or 'dark'")
    p = palettes[theme]
    style = {
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": p["ink"], "axes.labelcolor": p["muted"],
        "axes.edgecolor": p["grid"], "xtick.color": p["muted"],
        "ytick.color": p["muted"], "axes.linewidth": 0.8,
        "axes.titleweight": "bold", "axes.titlesize": 11,
        "figure.facecolor": p["bg"], "axes.facecolor": p["bg"],
        "savefig.facecolor": p["bg"], "mathtext.fontset": "dejavusans",
        "text.usetex": False,
    }
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(11.2, 6.4), dpi=120)
        axes = np.array([
            [fig.add_axes([0.075, 0.415, 0.395, 0.34]),
             fig.add_axes([0.575, 0.415, 0.395, 0.34])],
            [fig.add_axes([0.075, 0.135, 0.395, 0.13]),
             fig.add_axes([0.575, 0.135, 0.395, 0.13])],
        ])
        fig.text(0.075, 0.975, "Базис Лежандра", fontsize=17,
                 fontweight="bold", va="top")
        fig.text(0.075, 0.92, "Одни полиномы · разные координаты и веса · c = 0",
                 fontsize=10, color=p["muted"], va="top")
        handles = [Line2D([], [], color=p["curves"][n], linewidth=2,
                          label=rf"$n={n}$") for n in range(N)]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.975, 0.982),
                   ncol=min(N, 4), frameon=False, handlelength=1.6,
                   handletextpad=0.5, columnspacing=1.1, fontsize=9)

        specs = [
            ("legt", np.linspace(0, 1, 501), "LegT · фиксированное окно",
             r"$\phi_n^{\mathrm{T}}(a)=\sqrt{2n+1}\,P_n(1-2a)$",
             "Равномерный вес в окне", np.array([0, 0.25, 0.5, 0.75, 1])),
            ("legs", np.linspace(0, max_age_legs, 801), "LegS · экспоненциальная координата",
             r"$\phi_n^{\mathrm{S}}(a)=\sqrt{2n+1}\,P_n(2e^{-a}-1)$",
             "Экспоненциально убывающий вес", np.linspace(0, max_age_legs, 5)),
        ]
        y_bound = max(3.0, np.sqrt(2 * N - 1) * 1.12)
        for col, (method, a, title, formula, weight_title, ticks) in enumerate(specs):
            ax, weight_ax = axes[:, col]
            values = _as_numpy(basis(method, N, a, c=0.0, truncate_measure=False))
            if values.shape != (a.size, N):
                raise ValueError(f"basis returned {values.shape}, expected {(a.size, N)}")
            for n in range(N):
                ax.plot(a, values[:, n], color=p["curves"][n], linewidth=1.9,
                        solid_capstyle="round")
            ax.axhline(0, color=p["muted"], linewidth=0.7, alpha=0.45, zorder=0)
            ax.set_title(title, loc="left", pad=43)
            ax.text(0, 1.055, formula, transform=ax.transAxes,
                    fontsize=12, ha="left", va="bottom")
            ax.set_ylim(-y_bound, y_bound)
            ax.set_yticks([-2, 0, 2] if N <= 5 else [-4, -2, 0, 2, 4])
            ax.set_ylabel(r"$\phi_n(a)$", labelpad=9)
            ax.tick_params(labelbottom=False)

            weights = _as_numpy(measure(method)(a))
            weight_ax.fill_between(a, weights, 0, color=p["weight"], alpha=0.08)
            weight_ax.plot(a, weights, color=p["weight"], linewidth=1.5)
            weight_ax.set_title(weight_title, loc="left", pad=11, fontsize=10)
            weight_ax.set_ylim(-0.02, 1.12)
            weight_ax.set_yticks([0, 1])
            weight_ax.set_ylabel(r"$w(a)$", labelpad=9)
            weight_ax.set_xlabel(r"Аргумент basis: $a = \mathrm{vals}$", labelpad=10)
            if method == "legt":
                # The actual measure excludes the endpoints; display this
                # explicitly without altering the polynomial curves above.
                weight_ax.plot([0, 1], [1, 1], "o", markersize=4,
                               markerfacecolor=p["bg"], markeredgecolor=p["weight"],
                               markeredgewidth=1.2, clip_on=False, zorder=3)
                weight_ax.plot([0, 1], [0, 0], "o", markersize=3,
                               color=p["weight"], clip_on=False, zorder=3)
            for panel in [ax, weight_ax]:
                panel.set_xlim(0, float(a[-1]))
                panel.xaxis.set_major_locator(FixedLocator(ticks))
                panel.spines[["top", "right"]].set_visible(False)
                panel.tick_params(length=0, pad=6, labelsize=9)
                panel.grid(axis="y", color=p["grid"], linewidth=0.7, alpha=0.65)
                panel.set_axisbelow(True)

        fig.text(0.075, 0.035, "Вверху — значения функций; внизу — веса ошибки.",
                 fontsize=8.5, color=p["muted"])
        fig.text(0.97, 0.035, "Справа показан участок полуоси; область продолжается до ∞.",
                 fontsize=8.5, color=p["muted"], ha="right")

    return fig, axes
