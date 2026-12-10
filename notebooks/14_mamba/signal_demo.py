"""WhiteSignal seminar example: generation and ordinary Matplotlib figures.

Use plot_signal_spectrum(y_s, dt=dt, cutoff=freq), then plt.show().
The figure uses the existing Matplotlib backend and does not change rcParams.
"""

import operator

import nengo
import numpy as np


def whitesignal(period, dt, freq, rms=0.5, batch_shape=(), *, seed=None):
    """Generate the existing band-limited Nengo signal as float32.

    Return shape: ``(*batch_shape, round(period / dt))``. Samples correspond
    to ``dt * np.arange(1, n_steps + 1)``, as in ``Nengo Process.run``.

    ``seed=None`` preserves Nengo's use of the NumPy global RNG. An integer
    seed uses a local RNG, including independent draws for batch members,
    without resetting the NumPy global RNG. ``rms`` is the generator's
    statistical RMS scale, not a bound on signal values.
    """
    period, dt, freq, rms = map(float, (period, dt, freq, rms))
    if not all(np.isfinite(v) and v > 0 for v in (period, dt, freq, rms)):
        raise ValueError("period, dt, freq and rms must be finite and positive")
    if freq < 1.0 / period:
        raise ValueError(f"freq must be at least 1 / period = {1.0 / period:g} Hz")
    if freq > 0.5 / dt:
        raise ValueError(f"freq exceeds the Nyquist frequency {0.5 / dt:g} Hz")

    try:
        batch_shape = tuple(operator.index(d) for d in batch_shape)
    except TypeError as exc:
        raise TypeError("batch_shape must be a sequence of integer dimensions") from exc
    if any(d < 0 for d in batch_shape):
        raise ValueError("batch_shape dimensions must be nonnegative")

    # Match Process.run rather than mixing ceil() allocation with round() output.
    n_steps = int(np.round(period / dt))
    if n_steps < 1:
        raise ValueError("period and dt must produce at least one sample")
    process = nengo.processes.WhiteSignal(period=period, high=freq, rms=rms)
    rng = np.random if seed is None else np.random.RandomState(seed)

    def draw():
        # Nengo returns (n_steps, 1); remove the channel axis in BOTH branches.
        values = process.run_steps(n_steps, dt=dt, rng=rng)
        return values[:, 0].astype(np.float32)

    if not batch_shape:
        return draw()
    result = np.empty(batch_shape + (n_steps,), dtype=np.float32)
    for idx in np.ndindex(batch_shape):
        result[idx] = draw()
    return result


def one_sided_amplitude(signal, dt):
    """Return rFFT frequencies (Hz) and normalized one-sided amplitudes.

    Uses all samples with no extra window, smoothing, padding or detrending.
    DC and, for even length, the Nyquist bin are not doubled. The result is
    an amplitude spectrum, not a power spectral density.
    """
    values = np.asarray(signal)
    if np.iscomplexobj(values):
        raise ValueError("signal must be real-valued")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("signal must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("signal must contain only finite values")
    dt = float(dt)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    n = values.size
    frequencies = np.fft.rfftfreq(n, d=dt)
    amplitude = np.abs(np.fft.rfft(values)) / n
    if n % 2 == 0:
        amplitude[1:-1] *= 2.0
    else:
        amplitude[1:] *= 2.0
    return frequencies, amplitude


def plot_signal_spectrum(
    signal,
    dt,
    cutoff=None,
    *,
    start_time=None,
    spectrum_max=None,
    theme="light",
):
    """Plot the original samples and their one-sided amplitude spectrum.

    This is an ordinary Matplotlib figure. It uses the notebook's current
    backend; no HTML/JS renderer or global plotting style is installed.

    Parameters
    ----------
    signal : one-dimensional real array
        The already generated samples. They are never resampled or filtered.
    dt : float
        Sampling interval, in seconds.
    cutoff : float or None
        Known generator cutoff, in Hz. This is an annotation, not a filter.
    start_time : float or None
        Time of the first sample. None means dt, matching Nengo Process.run.
        For a different signal sampled from t=0, pass start_time=0.
    spectrum_max : float or None
        Right edge of the main spectrum. Default: twice the cutoff, capped
        at Nyquist. A small full-range overview is added when zoomed in.
    theme : {"light", "dark"}
        Explicit figure palette, independent of the notebook UI theme.

    Returns
    -------
    fig, axes
        Matplotlib Figure and the two main Axes. Optional overview is a
        child axis of axes[1]. Call plt.show() as in the original notebook.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    values = np.asarray(signal)
    freqs, amplitude = one_sided_amplitude(values, dt)
    values = values.astype(np.float64, copy=False)
    dt = float(dt)
    start_time = dt if start_time is None else float(start_time)
    if not np.isfinite(start_time):
        raise ValueError("start_time must be finite")
    times = start_time + dt * np.arange(values.size)
    nyquist = 0.5 / dt
    if cutoff is not None:
        cutoff = float(cutoff)
        if not np.isfinite(cutoff) or not 0 < cutoff <= nyquist:
            raise ValueError("cutoff must be positive and no greater than Nyquist")
    if spectrum_max is None:
        spectrum_max = nyquist if cutoff is None else min(2 * cutoff, nyquist)
    spectrum_max = float(spectrum_max)
    if not np.isfinite(spectrum_max) or not 0 < spectrum_max <= nyquist:
        raise ValueError("spectrum_max must be positive and no greater than Nyquist")
    palettes = {
        "light": dict(bg="#ffffff", ink="#273448", muted="#66758a",
                      grid="#dce3eb", signal="#3166b0", spectrum="#178779"),
        "dark": dict(bg="#1e1e1e", ink="#e2e8f0", muted="#a6b0be",
                     grid="#46515e", signal="#82acf1", spectrum="#6cc6b5"),
    }
    if theme not in palettes:
        raise ValueError("theme must be 'light' or 'dark'")
    p = palettes[theme]
    local_style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": p["ink"],
        "axes.labelcolor": p["muted"],
        "axes.edgecolor": p["grid"],
        "xtick.color": p["muted"],
        "ytick.color": p["muted"],
        "axes.linewidth": 0.8,
        "axes.titleweight": "semibold",
        "axes.titlesize": 11,
        "figure.facecolor": p["bg"],
        "axes.facecolor": p["bg"],
        "savefig.facecolor": p["bg"],
        "mathtext.fontset": "dejavusans",
        "text.usetex": False,
    }
    with mpl.rc_context(local_style):
        fig = plt.figure(figsize=(10.8, 6.1), dpi=120)
        ax_time = fig.add_axes([0.085, 0.555, 0.88, 0.255])
        ax_freq = fig.add_axes([0.085, 0.105, 0.88, 0.285])
        axes = (ax_time, ax_freq)
        fig.text(0.085, 0.968, "Синтетический сигнал", fontsize=17,
                 fontweight="semibold", va="top")
        cutoff_label = "" if cutoff is None else f"   ·   полоса до {cutoff:g} Гц"
        fig.text(0.085, 0.912,
                 f"WhiteSignal   ·   {values.size} отсчётов   ·   шаг {dt * 1000:g} мс"
                 + cutoff_label, fontsize=10, color=p["muted"], va="top")

        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=p["grid"], linewidth=0.7, alpha=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=7, labelsize=9)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))

        ax_time.set_title("01   Сигнал во времени", loc="left", pad=15)
        ax_time.axhline(0, color=p["muted"], linewidth=0.8, alpha=0.45)
        ax_time.fill_between(times, values, 0, color=p["signal"], alpha=0.035)
        ax_time.plot(times, values, color=p["signal"], linewidth=1.8,
                     solid_capstyle="round")
        ax_time.set_xlim(min(0.0, start_time), times[-1])
        ax_time.margins(y=0.16)
        ax_time.set_ylabel("Амплитуда", labelpad=12)
        ax_time.set_xlabel("Время, с", labelpad=10)
        ax_time.xaxis.set_major_locator(MaxNLocator(nbins=5))

        ax_freq.set_title("02   Односторонний амплитудный спектр", loc="left", pad=15)
        top = float(np.max(amplitude))
        top = 1.0 if top == 0 else top * 1.23
        ax_freq.set_xlim(0, spectrum_max)
        ax_freq.set_ylim(0, top)
        ax_freq.set_ylabel("Амплитуда", labelpad=12)
        ax_freq.set_xlabel("Частота, Гц", labelpad=10)
        ax_freq.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
        if cutoff is not None:
            ax_freq.axvspan(0, cutoff, color=p["spectrum"], alpha=0.05, zorder=0)
            ax_freq.axvline(cutoff, color=p["spectrum"], linewidth=1.0,
                           linestyle=(0, (4, 3)), alpha=0.7)
            if cutoff <= spectrum_max:
                ax_freq.annotate(f"{cutoff:g} Гц — граница полосы", xy=(cutoff, top),
                                 xytext=(-7, -7), textcoords="offset points",
                                 ha="right", va="top", fontsize=8,
                                 color=p["spectrum"])
        # Show DFT bins as discrete components; no interpolation of the spectrum.
        ax_freq.vlines(freqs, 0, amplitude, color=p["spectrum"], linewidth=1.6)
        ax_freq.plot(freqs, amplitude, "o", color=p["spectrum"],
                     markersize=3.0, markeredgewidth=0)
        if spectrum_max < nyquist:
            overview = ax_freq.inset_axes([0.67, 0.48, 0.31, 0.42])
            overview.set_facecolor(p["bg"])
            overview.plot(freqs, amplitude, color=p["spectrum"], linewidth=0.9)
            overview.set_xlim(0, nyquist)
            overview.set_ylim(0, top)
            overview.set_xticks([0, nyquist])
            overview.set_yticks([])
            overview.tick_params(axis="x", labelsize=7, length=0, pad=3)
            overview.spines[["top", "right", "left"]].set_visible(False)
            overview.spines["bottom"].set_color(p["grid"])
            overview.set_title(f"Полный диапазон · 0–{nyquist:g} Гц",
                               fontsize=8, fontweight="normal", color=p["muted"], pad=5)

    return fig, axes
