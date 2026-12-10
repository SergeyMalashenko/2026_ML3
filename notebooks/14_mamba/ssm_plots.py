"""Matplotlib signal-flow diagrams and a synchronized HiPPO-LegT animation."""
from base64 import b64encode
from contextlib import contextmanager
from dataclasses import dataclass
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator


@contextmanager
def _diagram_style(theme):
    palettes = {
        "light": dict(bg="#ffffff", ink="#233449", muted="#5d7086", grid="#d5dfea",
                      blue="#3166b0", green="#0d846f", sky="#eef4fd", mint="#e6f5ee",
                      faint="#f0f5fa", state="#344f6e", memory="#9c530e", amber="#fff2d5"),
        "dark": dict(bg="#1e1e1e", ink="#e8edf3", muted="#b0bccd", grid="#46515e",
                     blue="#87b6ff", green="#64cdb6", sky="#243956", mint="#1a3c37",
                     faint="#283545", state="#cad7eb", memory="#ffcd83", amber="#4b351e"),
    }
    if theme not in palettes:
        raise ValueError("theme must be 'light' or 'dark'")
    p = palettes[theme]
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans",
        "text.usetex": False, "figure.facecolor": p["bg"], "savefig.facecolor": p["bg"],
        "axes.facecolor": p["bg"], "text.color": p["ink"], "axes.grid": False,
        "figure.autolayout": False, "figure.constrained_layout.use": False,
    }):
        yield p


def plot_ssm_memory(*, theme="light"):
    """Compare the roles of the integrator and the one-step delay.

    The discrete readout uses the updated state. Both diagrams include an
    optional D path branching directly from the input before B. The state
    update alone needs no D or C. The two panels specify their own readouts.
    """
    with _diagram_style(theme) as p:
        fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.95), dpi=120)
        fig.subplots_adjust(left=.012, right=.988, top=.998, bottom=.002, hspace=.07)

        for discrete, ax in enumerate(axes):
            ax.set(xlim=(0, 17), ylim=(0, 5.1), aspect="equal")
            ax.axis("off")

            def label(x, y, s, color="ink", size=11, align="center", bold=False):
                ax.text(x, y, s, ha=align, va="center", fontsize=size, color=p[color],
                        weight="bold" if bold else "normal", zorder=6)

            def block(x, y, w, h, s, line, fill, size=14):
                ax.add_patch(FancyBboxPatch(
                    (x - w/2, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=.11",
                    lw=1.4, ec=p[line], fc=p[fill], zorder=4))
                label(x, y, s, line, size)

            def link(points, color="state", dashed=False):
                tone = p[color]
                width = 1.4 if dashed else 1.65
                ls = (0, (3.5, 2.8)) if dashed else "-"
                if len(points) > 2:
                    ax.plot(*zip(*points[:-1]), lw=width, color=tone, ls=ls,
                            solid_joinstyle="round", zorder=2)
                ax.add_patch(FancyArrowPatch(
                    points[-2], points[-1], arrowstyle="-|>", mutation_scale=13,
                    shrinkA=0, shrinkB=0, lw=width, color=tone, ls=ls, zorder=3))

            def plus(x, y):
                ax.add_patch(Circle((x, y), radius, fc=p["ink"], ec="none", zorder=4))
                label(x, y+.015, r"$+$", "bg", 17)

            y, high, low = 2.10, 3.57, .65
            xb, add, z, xc, out = 3.04, 4.92, 10.03, 12.04, 14.35
            radius, tap = .33, 1.55

            if discrete:
                title = "Дискретное время"
                xeq = r"$z_k=\overline{A}_k z_{k-1}+\overline{B}_k u_k$"
                yeq = r"$y_k=C z_k+D u_k$"
                u, state, read = r"$u_k$", r"$z_k$", r"$y_k$"
                a, b = r"$\overline{A}_k$", r"$\overline{B}_k$"
            else:
                title = "Непрерывное время"
                xeq = r"$\dot z(t)=A(t)z(t)+B(t)u(t)$"
                yeq = r"$y(t)=Cz(t)+Du(t)$"
                u, state, read = r"$u(t)$", r"$z(t)$", r"$y(t)$"
                a, b = r"$A(t)$", r"$B(t)$"

            label(.18, 4.71, title, size=13.4, align="left", bold=True)
            label(8.38, 4.71, xeq, "state", 12.6)
            label(14.45, 4.71, yeq, "green", 12.6)

            # The direct path splits at u, before the input map.
            link([(tap, y), (tap, high), (7.55, high)], "muted", True)
            block(8.19, high, 1.28, .72, r"$D$", "muted", "bg", 13.2)
            link([(8.83, high), (out, high), (out, y+radius)], "muted", True)

            label(.59, y, u, "blue", 14.6)
            link([(1.12, y), (xb-.75, y)], "blue")
            ax.add_patch(Circle((tap, y), .069, fc=p["blue"], ec="none", zorder=5))
            block(xb, y, 1.50, .93, b, "blue", "sky")
            link([(xb+.75, y), (add-radius, y)], "blue")
            plus(add, y)

            if discrete:
                # z_k reaches C immediately. The delay belongs to the feedback branch.
                link([(add+radius, y), (xc-.74, y)])
                link([(z, y), (z, low), (9.58, low)])
                block(8.28, low, 2.6, .88, "Задержка на шаг", "memory", "amber", 10.4)
                link([(6.98, low), (add+.75, low)])
                label(6.32, low+.40, r"$z_{k-1}$", "state", 12.0)
                block(add, low, 1.50, .88, a, "state", "faint")
                link([(add, low+.44), (add, y-radius)])
            else:
                link([(add+radius, y), (6.86, y)])
                label(6.03, y+.44, r"$\dot z(t)$", "state", 12.5)
                block(8.06, y, 2.4, .93, "Интегратор", "memory", "amber", 11.2)
                link([(9.26, y), (xc-.74, y)])
                link([(z, y), (z, low), (8.10, low)])
                block(7.29, low, 1.62, .88, a, "state", "faint")
                link([(6.48, low), (add, low), (add, y-radius)])

            ax.add_patch(Circle((z, y), .073, fc=p["state"], ec="none", zorder=5))
            label(z, y+.44, state, "state", 14)
            block(xc, y, 1.48, .93, r"$C$", "green", "mint")
            link([(xc+.74, y), (out-radius, y)], "green")
            plus(out, y)
            link([(out+radius, y), (15.76, y)], "green")
            label(16.39, y, read, "green", 14.6)

        fig.add_artist(plt.Line2D([.02, .98], [.5, .5], transform=fig.transFigure,
                                  color=p["grid"], lw=.95))
    return fig, axes


@dataclass
class HippoTrace:
    """LegT states and the rows of the reconstruction matrix inside the window."""

    t: np.ndarray
    u: np.ndarray
    states: np.ndarray
    frames: np.ndarray
    ages: np.ndarray
    lags: np.ndarray
    E: np.ndarray
    output: np.ndarray | None
    C: np.ndarray | None
    dt: float
    T: float

    def reconstruction(self, i):
        """Indices and predictions in time order for 0 <= s <= t[i], 0 < t[i]-s < 1."""
        i = index(i)
        if not 0 <= i < self.t.size:
            raise IndexError("Индекс кадра выходит за границы сигнала")
        count = self.lags.searchsorted(i, side="right")
        indices = i - self.lags[:count][::-1]
        values = self.E[:count] @ self.states[i]
        return indices, values[::-1]


def prepare_hippo(model_class, whitesignal, T=5, dt=5e-4, N=64, freq=20.0,
                  interval=100, seed=2, device=None, *, plot_s4=False):
    """Run LegT once. Compute a reconstruction only for the frame being shown."""
    T, dt, interval = float(T), float(dt), float(interval)
    N = index(N)
    if N < 1 or not all(np.isfinite(x) and x > 0 for x in (T, dt, interval)):
        raise ValueError("N, T, dt и interval должны быть положительными")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preserve the original RNG order for WhiteSignal and the optional random C.
    # Restore the notebook's NumPy stream even when the generator raises.
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        samples = whitesignal(T, dt, freq=freq)
        C = np.random.random(N) if plot_s4 else None
    finally:
        np.random.set_state(rng_state)

    # Nengo starts at dt. The initial sample at t=0 is zero by construction.
    u = F.pad(torch.as_tensor(samples, dtype=torch.float32), (1, 0))
    t = dt * np.arange(len(u))
    u = u + torch.as_tensor(np.sin(1.5 * np.pi / T * t), dtype=u.dtype)
    L = len(t) - 1

    # The LegT class uses T only for the reconstruction grid. Rows at ages
    # >= 1 have zero weight. For short records include the initial sample.
    with torch.no_grad():
        model = model_class(N=N, dt=dt, T=min(1.0, (L + 1) * dt)).to(device)
        states = model(u.to(device)).detach().cpu().numpy()
        lags = np.flatnonzero(model.measure > 0)
        lags = lags[lags <= L]
        E = model.eval_matrix.detach().cpu().numpy()[lags].astype(states.dtype, copy=False)
    output = np.sum(states * C, axis=-1) if plot_s4 else None

    # Round each requested timestamp separately, including the final sample.
    stride = max(1.0, interval / (1000.0 * dt))
    ticks = np.arange(int(np.ceil(L / stride)))
    frames = np.unique(np.r_[np.rint(ticks * stride).astype(np.intp), 0, L])
    return HippoTrace(t=t, u=u.numpy(), states=states, frames=frames,
                      ages=lags * dt, lags=lags, E=E, output=output, C=C,
                      dt=dt, T=T)


class HippoAnimation(FuncAnimation):
    """A Matplotlib animation with a script-free inline preview by default."""

    def gif_bytes(self):
        """Render once with Matplotlib/Pillow. No FFmpeg is needed for Jupyter."""
        if getattr(self, "_gif", None) is None:
            with TemporaryDirectory() as work:
                path = Path(work) / "hippo.gif"
                self.save(path, writer=PillowWriter(fps=1000 / self.interval_ms),
                          dpi=self.render_dpi, savefig_kwargs={"facecolor": self.background})
                self._gif = path.read_bytes()
        return self._gif

    def _repr_mimebundle_(self, include=None, exclude=None):
        if self.notebook == "jshtml":
            return {"text/html": self.to_jshtml(fps=1000 / self.interval_ms)}
        return {"image/gif": b64encode(self.gif_bytes()).decode("ascii"),
                "text/plain": f"HiPPO-LegT · {len(self.trace.frames)} кадров · "
                              f"{self.trace.states.shape[-1]} коэффициентов"}


def animate_hippo(
    T=5, dt=5e-4, N=64, freq=20.0,
    interval=100,
    plot_hippo=False, hippo_offset=0.0, label_hippo=False,
    plot_measure=False, measure_offset=-3.0, label_measure=False,
    plot_coeff=None, coeff_offset=3.0,
    plot_s4=False, s4_offset=6.0,
    plot_hippo_type='line', plot_measure_type='line', plot_coeff_type='line',
    size=1.0,
    plot_legend=True, plot_xticks=True, plot_box=True,
    plot_vline=False,
    animate_u=False,
    seed=2,
    *, model_class=None, whitesignal=None, device=None, theme="light", notebook="gif",
):
    """Animate a single Nengo signal using the LegT recurrence.

    All original positional/keyword options are accepted. The original
    *_type arguments did not change the curves. The only style is 'line'.
    plot_s4 is the old name for a random, untrained linear readout C @ z.
    The measure has a separate axis. Its offset moves that axis' baseline,
    while the tick labels always show the actual density 0 and 1.
    Use notebook='jshtml' to request the Matplotlib slider instead of a GIF.
    """
    if model_class is None:
        from hippo_legt import HiPPO_LegT as model_class
    if whitesignal is None:
        from signal_demo import whitesignal
    if notebook not in ("gif", "jshtml"):
        raise ValueError("notebook должен быть 'gif' или 'jshtml'")
    if plot_coeff is None:
        plot_coeff = []
    if isinstance(plot_coeff, (int, np.integer)):
        plot_coeff = [plot_coeff]
    coeffs = [index(j) for j in plot_coeff]
    if any(j < 0 or j >= N for j in coeffs):
        raise ValueError("Номера коэффициентов должны лежать в диапазоне от 0 до N−1")
    data = prepare_hippo(model_class, whitesignal, T, dt, N, freq, interval,
                         seed, device, plot_s4=plot_s4)
    t, u, frames = data.t, data.u, data.frames
    end = float(t[-1])
    if end <= 0:
        raise ValueError("Нужно не менее двух точек")
    # Freeze the vertical limits across the movie, including the full
    # reconstructed range. Keep only the rows shown in these frames.
    curves = {}
    bounds = [(u.min(), u.max())]
    if plot_hippo:
        for k in frames:
            ids, y = data.reconstruction(k)
            y = y + hippo_offset
            curves[k] = ids, y
            if y.size:
                bounds.append((y.min(), y.max()))
    if coeffs:
        z = data.states[:, coeffs] + coeff_offset
        bounds.append((z.min(), z.max()))
    if plot_s4:
        out = data.output + s4_offset
        bounds.append((out.min(), out.max()))
    lo = min(p[0] for p in bounds)
    hi = max(p[1] for p in bounds)
    pad = .115 * (hi - lo or 1.)

    def decimal(x, pos=None):
        return f"{x:g}".replace(".", ",").replace("-", "−")

    with _diagram_style(theme) as p:
        fig = plt.figure(figsize=(12, 5.2 if plot_measure else 4.25), dpi=110)
        axes = [fig.add_axes([.085, .335 if plot_measure else .145, .885,
                              .45 if plot_measure else .607])]
        ax = axes[0]
        if plot_measure:
            weights = fig.add_axes([.085, .111, .885, .145], sharex=ax)
            axes.append(weights)
        fig.text(.034, .926, "LegT  ·  скользящее окно", weight="bold",
                 va="center", fontsize=15, color=p["ink"])
        fig.text(.37, .925, rf"$N={N}$", fontsize=12, va="center", color=p["muted"])
        status = fig.text(.968, .925, "", va="center", ha="right",
                          fontsize=12, weight="normal", color=p["state"])
        ax.set(ylim=(lo-pad, hi+pad), xlim=(0, end))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_ylabel("Амплитуда", labelpad=10, color=p["muted"], fontsize=10.6)
        for a in axes:
            for side, line in a.spines.items():
                line.set_visible(plot_box)
                line.set_color(p["grid"])
                line.set_linewidth(.85)
            a.tick_params(length=0, pad=7, colors=p["muted"], labelsize=9.5)
            a.xaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 2.5, 5, 10]))
            a.xaxis.set_major_formatter(FuncFormatter(decimal))
            a.yaxis.set_major_formatter(FuncFormatter(decimal))
            a.set_axisbelow(True)
            a.grid(axis="x", lw=.72, color=p["grid"], alpha=.74)
        ax.grid(axis="y", lw=.7, color=p["grid"], alpha=.52)
        if plot_measure:
            ax.tick_params(labelbottom=False)
        axes[-1].tick_params(labelbottom=plot_xticks)
        if plot_xticks:
            axes[-1].set_xlabel("Время, с", labelpad=6, color=p["muted"], fontsize=10.8)

        # A single horizontal coordinate is used for both panels.
        window = ax.axvspan(0, 0, facecolor=p["mint"], ec="none", zorder=-1) if plot_measure else None
        artists = [status]
        if window is not None:
            artists.append(window)
        ln_u, = ax.plot([], [], color=p["ink"], lw=1.22*size, label="Вход $u(s)$",
                         zorder=3, solid_joinstyle="round")
        artists.append(ln_u)
        if plot_hippo:
            ln_recon, = ax.plot([], [], lw=1.85*size, color=p["green"], zorder=4,
                                label="Восстановление LegT" if label_hippo else None)
            artists.append(ln_recon)
        if plot_measure:
            weights.set_ylim(measure_offset-.16, measure_offset+1.16)
            weights.set_yticks([measure_offset, measure_offset+1], ["0", "1"])
            weights.set_ylabel("Вес", labelpad=10, fontsize=10.6, color=p["muted"])
            weights.yaxis.set_label_coords(-.058, .5)
            ax.yaxis.set_label_coords(-.058, .5)
            bar = Rectangle((0, measure_offset), 0, 1, facecolor=p["mint"], ec="none")
            weights.add_patch(bar)
            weight_line, = weights.plot([], [], color=p["green"], lw=1.75*size,
                                        label="Вес в окне" if label_measure else None)
            artists.extend([weight_line, bar])
        coeff_lines = []
        for j, n in enumerate(coeffs):
            hue = (p["blue"], p["memory"], p["green"], p["muted"])[j % 4]
            line, = ax.plot([], [], lw=1.25*size, color=hue, label=rf"$z_{{{n}}}$")
            coeff_lines.append(line)
            artists.append(line)
        if plot_s4:
            ln_read, = ax.plot([], [], color=p["memory"], lw=1.3*size,
                               label="Случайное чтение $Cz_k$")
            artists.append(ln_read)
        rulers = []
        if plot_vline:
            for a in axes:
                r = a.axvline(0, lw=1.25, color=p["blue"], zorder=5)
                rulers.append(r)
                artists.append(r)
            now, = ax.plot([], [], "o", color=p["blue"], ms=5.6, mec=p["bg"],
                           mew=1.2, zorder=6, clip_on=False)
            artists.append(now)
        if plot_legend:
            handles, labels = ax.get_legend_handles_labels()
            if plot_measure and label_measure:
                handles.append(Patch(facecolor=p["mint"], edgecolor=p["green"], linewidth=.95))
                labels.append("Окно памяти")
            if plot_vline:
                handles.append(Line2D([], [], color=p["blue"], marker="o", ms=4.1, lw=1.15))
                labels.append("Текущий момент")
            fig.legend(handles, labels, frameon=False, loc="center left",
                       bbox_to_anchor=(.077, .84 if plot_measure else .821),
                       ncol=min(len(handles), 7), fontsize=10.3 if len(handles) <= 5 else 9,
                       handlelength=2.05, labelcolor=p["ink"], columnspacing=1.72)
        decimals = next((j for j in range(1, 8) if np.allclose(
            np.round(t[frames], j), t[frames], atol=1e-10, rtol=1e-10)), 8)

        def update(i):
            i = index(i)
            right = t[i]
            left = max(0., right - 1.)
            last = i + 1
            text_time = f"{right:.{decimals}f}".replace(".", ",")
            step = f"{i:,}".replace(",", " ")
            status.set_text(f"t = {text_time} с       k = {step}")
            stop = last if animate_u else len(t)
            ln_u.set_data(t[:stop], u[:stop])
            if plot_hippo:
                ids, pred = curves[i] if i in curves else data.reconstruction(i)
                ln_recon.set_data(t[ids], pred if i in curves else pred + hippo_offset)
            if plot_measure:
                window.set_x(left)
                window.set_width(right-left)
                bar.set_x(left)
                bar.set_width(right-left)
                # The polynomials are evaluated at the sample nodes. This
                # polyline depicts the underlying rectangular density on the
                # recorded part of the interval. Endpoint values are masked.
                y0 = measure_offset
                if i == 0:
                    weight_line.set_data([0, end], [y0, y0])
                else:
                    weight_line.set_data([0, left, left, right, right, end],
                                         [y0, y0, y0+1, y0+1, y0, y0])
            for j, line in enumerate(coeff_lines):
                line.set_data(t[:last], z[:last, j])
            if plot_s4:
                ln_read.set_data(t[:last], out[:last])
            if plot_vline:
                for ruler in rulers:
                    ruler.set_xdata([right, right])
                now.set_data([right], [u[i]])
            return tuple(artists)

        # The timestamp belongs to the figure, not to an individual axes.
        # Redraw both panels together so they also work with non-blitting backends.
        ani = HippoAnimation(fig, update, frames=frames, init_func=lambda: update(0),
                             interval=interval, blit=False, cache_frame_data=False)
        ani.trace = data
        ani.notebook = notebook
        ani.interval_ms = interval
        ani.render_dpi = fig.dpi
        ani.background = p["bg"]
        ani.figure = fig
        ani.draw_frame = update
        plt.close(fig)
    return ani
