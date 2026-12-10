"""Figures for the HiPPO discretization notebook.

Use plt.show() with the currently selected Matplotlib backend. No model is
fitted or run in this module. All reconstructed values come from the caller.
"""
from contextlib import contextmanager

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


@contextmanager
def _style(theme):
    palettes = {
        "light": dict(bg="#ffffff", ink="#233449", muted="#5d7086", grid="#d5dfea",
                      blue="#3166b0", green="#0d846f", sky="#eef4fd", mint="#e6f5ee",
                      faint="#f0f5fa", state="#344f6e"),
        "dark": dict(bg="#1e1e1e", ink="#e8edf3", muted="#b0bccd", grid="#46515e",
                     blue="#87b6ff", green="#64cdb6", sky="#243956", mint="#1a3c37",
                     faint="#283545", state="#cad7eb"),
    }
    if theme not in palettes:
        raise ValueError("theme must be 'light' or 'dark'")
    p = palettes[theme]
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans",
        "text.usetex": False, "figure.facecolor": p["bg"], "savefig.facecolor": p["bg"],
        "axes.facecolor": p["bg"], "text.color": p["ink"], "axes.labelcolor": p["muted"],
        "xtick.color": p["muted"], "ytick.color": p["muted"], "axes.grid": False,
        "figure.autolayout": False, "figure.constrained_layout.use": False
    }):
        yield p


def plot_state_step(*, theme="light"):
    """One discrete update with a one-step delay and an optional history read."""
    with _style(theme) as p:
        fig, ax = plt.subplots(figsize=(11.2, 3.03), dpi=120)
        fig.subplots_adjust(left=.005, right=.995, bottom=.01, top=.99)
        ax.set(xlim=(0, 16), ylim=(0, 4.28), aspect="equal")
        ax.axis("off")

        def label(x, y, s, color="ink", size=11, weight="normal"):
            ax.text(x, y, s, ha="center", va="center", fontsize=size, weight=weight,
                    color=p[color])

        def block(x, y, w, h, s, line, fill, size):
            ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
                         boxstyle="round,pad=0,rounding_size=.12",
                         lw=1.45, ec=p[line], fc=p[fill]))
            label(x, y, s, line, size)

        def arrow(x1, y1, x2, y2, color="state"):
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                         mutation_scale=13, color=p[color], lw=1.65, shrinkA=0, shrinkB=0))

        y, low, plus, branch = 2.78, .70, 5.57, 8.32
        for x, s in [(.85, "Вход"), (3.10, "Запись"), (branch, "Состояние"),
                     (11.30, "Чтение"), (14.66, "История")]:
            label(x, 3.93, s, "ink", 12, "bold")
        label(.85, y, r"$u_k$", "blue", 17)
        arrow(1.35, y, 2.25, y, "blue")
        block(3.10, y, 1.7, 1.06, r"$\overline{B}_k$", "blue", "sky", 17)
        arrow(3.95, y, plus-.36, y, "blue")
        ax.add_patch(Circle((plus, y), .36, color=p["ink"]))
        label(plus, y+.018, r"$+$", "bg", 18)
        arrow(plus+.36, y, 10.45, y)
        ax.add_patch(Circle((branch, y), .075, color=p["state"]))
        label(branch, y+.50, r"$z_k$", "state", 16)
        block(11.30, y, 1.70, 1.06, r"$E_k$", "green", "mint", 16)
        arrow(12.15, y, 13.57, y, "green")
        label(14.66, y, r"$\widehat{\mathbf{u}}_k$", "green", 17)

        # The lower branch carries the previous state back to the next sum.
        arrow(branch, y, branch, 1.79)
        block(branch, 1.39, 2.62, .80, "Задержка на шаг", "state", "faint", 10.2)
        ax.plot([branch, branch], [.99, low], color=p["state"], lw=1.65)
        arrow(branch, low, 6.38, low)
        label(7.32, low-.38, r"$z_{k-1}$", "state", 13)
        block(plus, low, 1.62, 1.02, r"$\overline{A}_k$", "state", "faint", 16)
        arrow(plus, low+.51, plus, y-.36)
    return fig, ax


def _number(x, digits=5):
    return f"{x:.{digits}g}".replace(".", ",").replace("-", "−")


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def plot_reconstruction(t, u, leg_s, leg_t, inside, *, theme="light"):
    """Compare final reconstructions on a shared, uniform physical grid.

    t, u, leg_s, leg_t are vectors of equal length in chronological order.
    The Boolean vector inside specifies LegT's valid samples on this grid.
    Masked LegT values are excluded from the drawing and both common scores.
    """
    t, u, s, v = map(_array, (t, u, leg_s, leg_t))
    m = np.asarray(inside, dtype=bool)
    if t.ndim != 1 or t.size < 2 or not all(a.shape == t.shape for a in (u, s, v, m)):
        raise ValueError("Ожидаются одномерные массивы одинаковой длины")
    if not all(np.isfinite(a).all() for a in (t, u, s, v[m])):
        raise ValueError("Проверьте значения в области сравнения")
    valid = np.flatnonzero(m)
    dt = t[1] - t[0]
    if dt <= 0 or not np.allclose(np.diff(t), dt):
        raise ValueError("Ожидается равномерная возрастающая сетка")
    if valid.size < 2 or not np.all(np.diff(valid) == 1):
        raise ValueError("У окна LegT должно быть не менее двух последовательных отсчётов")

    left, right = t[0] - dt, t[-1]
    lo, hi = max(left, t[valid[0]] - dt), min(right, t[valid[-1]] + dt)
    err_s, err_t = u[m] - s[m], u[m] - v[m]
    rmse_s, rmse_t = (np.sqrt(np.mean(e**2)) for e in (err_s, err_t))
    y = np.r_[u, s, v[m], 0.]
    pad = .11 * (np.ptp(y) or 1.)
    amplitude = (y.min() - pad, y.max() + pad)
    peak = max(np.abs(err_s).max(), np.abs(err_t).max())
    power = int(np.floor(np.log10(peak))) if peak > 0 else 0
    if -1 <= power <= 1:
        power = 0
    unit = 10.**power
    fmt = FuncFormatter(lambda x, pos: _number(0.0 if abs(x) < 1e-12 else x))

    with _style(theme) as p:
        fig = plt.figure(figsize=(11.2, 6.78), dpi=120)
        x0, x1 = .163, .967
        axes = [fig.add_axes([x0, bottom, x1-x0, .136])
                for bottom in [.794, .644, .494]]
        ax_err = fig.add_axes([x0, .085, x1-x0, .215])
        fig.text(.019, .976, "Восстановление по последнему состоянию",
                 fontsize=14, weight="bold", va="top")
        fig.text(x1, .97, "Общий участок выделен фоном", ha="right", va="top",
                 fontsize=10, color=p["muted"])
        xt = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(left, right)
        xt = xt[(xt >= left-1e-10) & (xt <= right+1e-10)]
        yt = MaxNLocator(nbins=3, steps=[1, 2, 5, 10]).tick_values(*amplitude)
        yt = yt[(yt > amplitude[0]+pad*.35) & (yt < amplitude[1]-pad*.35)]

        def clean(ax):
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=p["grid"], alpha=.75, lw=.75)
            ax.tick_params(axis="both", length=0, pad=6, labelsize=9.3)
            ax.xaxis.set_major_formatter(fmt)
            ax.yaxis.set_major_formatter(fmt)

        rows = [
            ("Вход", "WhiteSignal", "ink", u),
            ("LegS", "Вся история", "blue", s),
            ("LegT", "Окно 1 с", "green", np.where(m, v, np.nan)),
        ]
        for row, (ax, (name, note, color, series)) in enumerate(zip(axes, rows)):
            clean(ax)
            ax.set(xticks=xt, yticks=yt, xlim=(left, right), ylim=amplitude)
            ax.tick_params(labelbottom=row == 2)
            ax.axvspan(lo, hi, facecolor=p["mint"], lw=0, zorder=-2)
            ax.axvline(lo, lw=1, color=p["green"], alpha=.54, ls=(0, (3, 3)))
            ax.axhline(0, xmin=0 if row != 2 else (lo-left)/(right-left),
                       lw=.85, color=p["grid"])
            ax.plot(t, series, lw=1.85, color=p[color], solid_capstyle="round")
            center = ax.get_position().y0 + .068
            fig.text(.019, center+.017, name, color=p[color], weight="bold",
                     size=12, va="center")
            fig.text(.019, center-.019, note, color=p["muted"], fontsize=9.7, va="center")
        if (lo - left) / (right - left) > .30:
            axes[-1].text((lo+left)/2, .50, "Вне окна LegT", color=p["muted"],
                          ha="center", va="center", transform=axes[-1].get_xaxis_transform(),
                          fontsize=10.6, bbox=dict(fc=p["bg"], ec="none", pad=3))
        fig.text(.019, .467, "Время, с", color=p["muted"], fontsize=9.8, va="center")

        fig.add_artist(plt.Line2D([.019, x1], [.415, .415], transform=fig.transFigure,
                                  lw=.85, color=p["grid"]))
        fig.text(.019, .375, "Ошибка на общем участке", fontsize=13.2,
                 weight="bold", va="center")
        clean(ax_err)
        ax_err.grid(axis="y", color=p["grid"], alpha=.5, lw=.7)
        ax_err.axhline(0, color=p["muted"], alpha=.6, lw=.9)
        for e, rmse, color, name, ls in [
            (err_s, rmse_s, "blue", "LegS", "-"),
            (err_t, rmse_t, "green", "LegT", (0, (4.5, 2.2))),
        ]:
            ax_err.plot(t[m], e/unit, color=p[color], lw=1.65, ls=ls,
                        label=f"{name}   RMSE ≈ {_number(rmse, 3)}")
        bound = (peak/unit or 1.)*1.13
        ax_err.set(xlim=(lo, hi), ylim=(-bound, bound))
        ax_err.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax_err.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax_err.set_xlabel("Время, с", labelpad=7)
        ax_err.legend(frameon=False, ncol=2, loc="center right", fontsize=10.4,
                      columnspacing=1.8, handlelength=2.25, borderaxespad=0,
                      bbox_to_anchor=(x1, .375), bbox_transform=fig.transFigure)
        fig.text(.019, .214, r"$u-\widehat u$", color=p["ink"], fontsize=13, va="center")
        if power:
            fig.text(.019, .17, rf"$\times\,10^{{{power}}}$", fontsize=10.5,
                     color=p["muted"], va="center")
    return fig, (*axes, ax_err)
