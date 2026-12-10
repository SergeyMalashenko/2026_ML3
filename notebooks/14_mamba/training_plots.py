"""Matplotlib figures for the trainable diagonal SSM, delay task and Mamba.

Data and models are supplied by the notebook. Nothing trains on import.
"""
from contextlib import contextmanager

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import FuncFormatter, MaxNLocator, LogLocator, NullLocator
import numpy as np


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


def plot_delay_task(x, y, delay=50, *, k=150, kernel=9, theme="light"):
    """Plot one input and its delayed target, with the causal CNN's visible indices."""
    def as_vector(a):
        if hasattr(a, "detach"):
            a = a.detach().cpu().numpy()
        return np.asarray(a, dtype=float)

    x, y = as_vector(x), as_vector(y)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Нужны две одномерные последовательности одинаковой длины")
    if not all(isinstance(v, (int, np.integer)) for v in (k, kernel, delay)):
        raise ValueError("k, kernel и delay должны быть целыми числами")
    if not 0 <= delay <= k < len(x) or kernel < 1:
        raise ValueError("Нужны 0 ≤ delay ≤ k < L и kernel ≥ 1")
    if not (np.allclose(y[:delay], 0) and np.allclose(y[delay:], x[:len(x)-delay])):
        raise ValueError("Целевая последовательность должна быть копией входа с заданной задержкой")

    source, start = k - delay, max(0, k - kernel + 1)
    L = len(x)
    with _diagram_style(theme) as p:
        fig, axes = plt.subplots(2, 1, figsize=(11.2, 5.5), dpi=120, sharex=True)
        fig.subplots_adjust(left=.155, right=.973, top=.784, bottom=.14, hspace=.51)
        top, bot = axes
        fig.text(.024, .941, "Копирование с задержкой", fontsize=14.2,
                 color=p["ink"], va="center", weight="bold")
        fig.text(.973, .941, rf"$y_{{{k}}}=x_{{{source}}}$", color=p["ink"], ha="right",
                 va="center", fontsize=14.7)
        fig.add_artist(Line2D([.024, .973], [.889, .889], lw=.8, color=p["grid"],
                              transform=fig.transFigure))
        peak = max(np.max(np.abs(x)), np.max(np.abs(y))) or 1.
        scale = 10. ** np.floor(np.log10(peak))
        tick = scale * next(v for v in (1, 2, 5, 10) if v * scale >= peak)
        lim = max(1.19 * peak, 1.09 * tick)
        pos = np.arange(L)
        for ax, vals, color, title, symbol in [
            (top, x, p["blue"], "Вход", r"$x_i$"),
            (bot, y, p["green"], "Цель", r"$y_i$"),
        ]:
            ax.set(xlim=(-.5, L-.5), ylim=(-lim, lim), yticks=[-tick, 0, tick])
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors=p["muted"], pad=7, labelsize=9.8)
            ax.grid(axis="x", lw=.72, color=p["grid"], alpha=.83)
            ax.axhline(0, lw=.9, color=p["grid"])
            ax.plot(pos, vals, lw=1.65, color=color, solid_capstyle="round", zorder=3)
            center = ax.get_position().y0 + .5 * ax.get_position().height
            fig.text(.024, center+.023, title, va="center", color=color,
                     fontsize=12.5, weight="bold")
            fig.text(.024, center-.027, symbol, va="center", fontsize=12, color=color)
        ticks = np.unique(np.r_[np.arange(0, L, max(int(L / 5 / 10) * 10, 1)), L-1])
        if len(ticks) > 2 and np.diff(ticks)[-1] < .045*L:
            ticks = np.delete(ticks, -2)
        bot.set_xticks(ticks)
        bot.set_xlabel(r"Номер отсчёта $i$", labelpad=9, color=p["muted"], fontsize=10.7)
        top.axvspan(start-.5, k+.5, facecolor=p["amber"], lw=0, zorder=0)
        for j in (start-.5, k+.5):
            top.axvline(j, ls=(0, (3, 3)), lw=.92, color=p["memory"], alpha=.83)
        top.plot([start-.5, k+.5], [1.015, 1.015], lw=2.5, color=p["memory"],
                 transform=top.get_xaxis_transform(), clip_on=False, solid_capstyle="butt")
        legend_x = (start+k)/2
        if abs(source - legend_x) < .14*L:
            legend_x = source + (.15 if source < .77*L else -.15)*L
        legend_x = np.clip(legend_x, .086*L, .914*L)
        top.text(legend_x, 1.135, f"Окно CNN   {start}–{k}",
                 color=p["memory"], ha="center", va="center", fontsize=10.3,
                 transform=top.get_xaxis_transform())
        if delay:
            bot.axvspan(-.5, delay-.5, facecolor=p["faint"], zorder=0)
            bot.axvline(delay-.5, lw=.87, color=p["muted"], ls=(0, (3, 3)), alpha=.78)
            if delay/L >= .13:
                bot.text((delay-1)/2, .74, rf"$y_0=\cdots=y_{{{delay-1}}}=0$",
                         transform=bot.get_xaxis_transform(), color=p["muted"],
                         ha="center", va="center", fontsize=10.3)

        for ax, i, val, color in ((top, source, x[source], p["blue"]),
                                  (bot, k, y[k], p["green"])):
            ax.scatter([i], [val], s=65, facecolor=color, edgecolor=p["bg"],
                       linewidth=1.65, zorder=7)
        top.text(source, 1.135, rf"$x_{{{source}}}$", ha="center", va="center",
                 transform=top.get_xaxis_transform(), color=p["blue"], fontsize=12.8)
        top.plot([source, source], [x[source], lim], color=p["blue"], alpha=.7,
                 lw=1, ls=(0, (3, 3)))
        bot.plot([k, k], [-lim, y[k]], color=p["green"], alpha=.7, lw=1, ls=(0, (3, 3)))
        bot.text(k, .09, rf"$y_{{{k}}}$", ha="center", va="center",
                 transform=bot.get_xaxis_transform(), color=p["green"], fontsize=12,
                 bbox=dict(fc=p["bg"], edgecolor="none", pad=1.7))
        to_fig = fig.transFigure.inverted()
        x1, y1 = to_fig.transform(top.transData.transform((source, x[source])))
        x2, y2 = to_fig.transform(bot.transData.transform((k, y[k])))
        middle = .5 * (top.get_position().y0 + bot.get_position().y1) - .014
        path = PlotPath([(x1, y1-.011), (x1, middle), (x2, middle), (x2, y2+.015)])
        fig.add_artist(FancyArrowPatch(path=path, transform=fig.transFigure,
                       color=p["state"], linewidth=1.55, arrowstyle="-|>", mutation_scale=13))
        noun = "шагов"
        if delay % 100 not in (11, 12, 13, 14):
            if delay % 10 == 1:
                noun = "шаг"
            elif delay % 10 in (2, 3, 4):
                noun = "шага"
        fig.text(.5*(x1+x2), middle+.016, f"{delay} {noun}", ha="center", va="bottom",
                 fontsize=10.4, color=p["state"], bbox=dict(fc=p["bg"], ec="none", pad=1))
    return fig, axes


def _vec(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def _tick(x, pos=None):
    return f"{x:g}".replace("-", "−").replace(".", ",")


def _tidy(ax, p):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(True, color=p["grid"], lw=.72, alpha=.74)
    ax.tick_params(length=0, pad=6, colors=p["muted"], labelsize=9.5)
    ax.xaxis.set_major_formatter(FuncFormatter(_tick))
    ax.yaxis.set_major_formatter(FuncFormatter(_tick))


def _keys(p):
    return (("S4", "Диагональная SSM", p["blue"]),
            ("LSTM", "LSTM", p["green"]), ("CNN", "CNN", p["memory"]))


def plot_training(results, *, reference=None, theme="light"):
    """Both loss curves, on identical logarithmic scales and with final markers."""
    with _diagram_style(theme) as p:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.44), dpi=120, sharey=True)
        fig.subplots_adjust(left=.088, right=.974, bottom=.16, top=.727, wspace=.14)
        entries=_keys(p)
        n=len(results["S4"]["train"])
        epochs=np.arange(1,n+1)
        for ax, field, title in zip(axes, ("train","val"), ("Обучение", "Валидация")):
            _tidy(ax,p)
            ax.set_title(title,loc="left", pad=12, weight="bold", size=12.4)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.,2.,5.)))
            ax.yaxis.set_major_formatter(FuncFormatter(_tick))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(sorted(set([1,*range(5,n+1,5),n])))
            ax.set_xlim(.65,n+.45)
            ax.set_xlabel("Эпоха", color=p["muted"], labelpad=8)
            if reference is not None and field=="val":
                ax.axhline(reference,ls=(0,(3.5,3)),color=p["muted"],lw=1.25,alpha=.9)
            for key,name,color in entries:
                y=_vec(results[key][field])
                ax.plot(epochs,y,color=color,lw=2.15,label=name)
                ax.scatter(n,y[-1],s=28,edgecolor=p["bg"],lw=.8,color=color,zorder=4)
        axes[0].set_ylabel("MSE",labelpad=9,color=p["muted"])
        handles,labels=axes[0].get_legend_handles_labels()
        if reference is not None:
            handles.append(Line2D([],[],color=p["muted"],lw=1.3,ls=(0,(3.5,3))))
            labels.append("Нулевой выход на валидации")
        fig.legend(handles, labels,loc="center",bbox_to_anchor=(.519,.946), ncol=4,
                   frameon=False,labelcolor=p["ink"],fontsize=10.8,handlelength=2.2)
        fig.canvas.draw()
    return fig,axes


def plot_example(models, idx=0, *, dataset, delay=50, theme="light"):
    """One validation example, with a common target and shared amplitude scale."""
    import torch
    x,y=dataset[idx]
    predictions={}
    for name,model in models.items():
        mode=model.training
        model.eval()
        try:
            with torch.no_grad():
                signal=x[None].to(next(model.parameters()).device)
                predictions[name]=_vec(model(signal)[0])
        finally:
            model.train(mode)
    return plot_predictions(x,y,predictions,idx=idx,delay=delay,theme=theme)


def plot_predictions(x,y,predictions,*,idx=0,delay=50,theme="light"):
    """Compare all three trained models with the same validation target."""
    with _diagram_style(theme) as p:
        x,y=map(_vec,(x,y))
        length=len(x)
        t=np.arange(length)
        data=[x,*[_vec(predictions[key]) for key,_,_ in _keys(p)]]
        limit=1.16*max(np.max(np.abs(line)) for line in [y,*data])
        fig,axes=plt.subplots(4,1,figsize=(11.2,6.45),dpi=120,sharex=True)
        fig.subplots_adjust(left=.181,right=.974,top=.853,bottom=.117,hspace=.16)
        fig.text(.018,.965,"Восстановление с задержкой",fontsize=14,
                 weight="bold",va="top")
        fig.text(.975,.957,f"Валидация  ·  пример {idx+1}  ·  задержка {delay}",
                 fontsize=10.4,color=p["muted"],va="top",ha="right")
        for j,(ax,line) in enumerate(zip(axes,data)):
            _tidy(ax,p)
            ax.set_xlim(0,length-1)
            ax.set_ylim(-limit,limit)
            ax.set_yticks([-1,0,1] if limit>=1.07 else [-.5,0,.5])
            ax.set_xticks([*range(0,length-12,50),length-1])
            ax.grid(axis="y",visible=False)
            ax.axhline(0,color=p["grid"],lw=.88,zorder=1)
            ax.axvline(delay,ls=(0,(3,3)),color=p["muted"],lw=.9)
            center=ax.get_position().y0+ax.get_position().height/2
            if j==0:
                color=p["state"]
                title="Вход"
                note=r"$x_k$"
                ax.plot(t,x,color=color,lw=1.4,zorder=3)
            else:
                _,title,color=_keys(p)[j-1]
                if j==1:title="SSM"
                note=f"MSE  {np.mean((y-line)**2):.5f}".replace(".",",")
                ax.axvspan(-.5,delay-.5,fc=p["faint"],zorder=-1)
                ax.plot(t,y,color=p["muted"],lw=1.12,alpha=.85,zorder=2)
                ax.plot(t,line,color=color,lw=1.68,zorder=3)
            fig.text(.018,center+.018,title,weight="bold",fontsize=12.2,va="center",color=color)
            fig.text(.018,center-.021,note,fontsize=9.2,color=p["muted"],va="center")
        axes[-1].set_xlabel(r"Номер отсчёта $k$",color=p["muted"],labelpad=8)
        fig.text(.018,.9,"Серая линия — цель. Цветные линии — выходы моделей.",
                 color=p["muted"],fontsize=10.4,va="center")
    return fig,axes


def plot_impulse(h_initial,h_final,delay=50,*,theme="light"):
    """Ideal delayed impulse and learned values over all lags, plus a close-up."""
    h0,h=map(_vec,(h_initial,h_final))
    j=np.arange(len(h))
    peak=int(h.argmax())
    with _diagram_style(theme) as p:
        fig=plt.figure(figsize=(11.2,4.60),dpi=120)
        ax=fig.add_axes([.085,.172,.387,.575])
        zoom=fig.add_axes([.584,.172,.386,.575])
        axes=(ax,zoom)
        for a in axes:
            _tidy(a,p)
            a.axhline(0,color=p["muted"],lw=.9,alpha=.72)
            a.set_xlabel(r"Задержка $j$, шаги",labelpad=8,color=p["muted"])
        fig.text(.018,.966,"Какой сдвиг выучила SSM?",va="top",fontsize=14,weight="bold")
        fig.text(.975,.955,rf"Максимум после обучения   $K_{{{peak}}}$ ≈ "+_tick(round(h[peak],4)),
                 color=p["blue"],va="top",ha="right",fontsize=11.2)
        ax.set_title("Точный сдвиг и результат обучения",loc="left",weight="bold",pad=13,fontsize=11.35)
        zoom.set_title("Коэффициенты вблизи задержки",loc="left",weight="bold",pad=13,fontsize=11.35)
        ax.set_ylabel(r"Вес $K_j$",color=p["muted"],labelpad=8)
        ax.set(xlim=(0,len(h)-1),ylim=(-.10,1.17))
        ax.set_xticks([*range(0,len(h)-12,50),len(h)-1])
        ax.set_yticks([0,.25,.5,.75,1])
        ax.vlines(delay,0,1,lw=2,color=p["green"],zorder=3)
        ax.plot([delay],[1],marker="o",color=p["green"],ms=6.5,zorder=3)
        ax.plot(j,h,lw=1.85,color=p["blue"])
        ax.legend(handles=[Line2D([],[],color=p["green"],marker="o",ms=5,label="Точный сдвиг"),
                           Line2D([],[],color=p["blue"],label="После обучения")],
                  loc="upper right",frameon=False,fontsize=9.8,labelcolor=p["ink"])
        zoom.set_xlim(max(0,delay-30),min(len(h)-1,delay+30))
        zoom.set_ylim(min(h.min(),h0.min())-.013,max(h.max(),h0.max())*1.52)
        zoom.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
        zoom.axvline(delay,color=p["green"],ls=(0,(3.5,2.5)),lw=1.1)
        zoom.plot(j,h0,lw=1.6,ls=(0,(4,2)),color=p["muted"],label="До обучения")
        zoom.plot(j,h,lw=2.0,color=p["blue"],label="После обучения")
        zoom.plot(peak,h[peak],marker="o",ms=6.5,color=p["blue"],mec=p["bg"])
        zoom.legend(loc="upper center",ncol=2,frameon=False,fontsize=9.6,
                    labelcolor=p["ink"],columnspacing=1.15,handlelength=1.85)
    return fig,axes


def plot_selective_ssm(*, theme="light"):
    """Input-dependent coefficients and one step of the selective SSM core.

    The upper panel computes B, C, and the positive time step from the
    current input features. The lower panel uses per-channel notation
    before any additional output gate or projection in a Mamba block.
    """
    with _diagram_style(theme) as p:
        fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.10), dpi=120,
                                  gridspec_kw={"height_ratios": [3.5, 5.3]})
        fig.subplots_adjust(left=.012, right=.988, top=.998, bottom=.002, hspace=.09)
        top, step = axes
        for ax, height in ((top, 3.5), (step, 5.3)):
            ax.set(xlim=(0, 17), ylim=(0, height), aspect="equal")
            ax.axis("off")

        def label(ax, x, y, value, color="ink", size=11, align="center", bold=False):
            ax.text(x, y, value, ha=align, va="center", fontsize=size,
                    color=p[color], weight="bold" if bold else "normal", zorder=6)

        def box(ax, center, width, height, color, fill, value=None, size=14):
            x, y = center
            ax.add_patch(FancyBboxPatch(
                (x-width/2, y-height/2), width, height,
                boxstyle="round,pad=0,rounding_size=.11", lw=1.4,
                ec=p[color], fc=p[fill], zorder=4))
            if value is not None:
                label(ax, x, y, value, color, size)

        def link(ax, points, color="state", dashed=False):
            style = (0, (3.5, 2.8)) if dashed else "-"
            lw = 1.4 if dashed else 1.65
            if len(points) > 2:
                ax.plot(*zip(*points[:-1]), lw=lw, color=p[color], ls=style,
                        solid_joinstyle="round", zorder=2)
            ax.add_patch(FancyArrowPatch(
                points[-2], points[-1], arrowstyle="-|>", mutation_scale=13,
                shrinkA=0, shrinkB=0, lw=lw, color=p[color], ls=style, zorder=3))

        # Only the input map B and the step size enter the discretization.
        # C passes directly to the readout in the lower panel.
        label(top, .18, 3.11, "Выбор коэффициентов", size=13.4, align="left", bold=True)
        label(top, 16.80, 3.11, r"Общие для всех позиций  ·  $A$, $D$ и веса проекций",
              "muted", 10.9, "right")
        y = 1.45
        label(top, .69, y, r"$\mathbf{v}_k$", "blue", 15.5)
        link(top, [(1.15, y), (2.16, y)], "blue")
        box(top, (5.41, y), 6.50, 2.03, "blue", "sky")
        label(top, 5.41, y+.62, "Проекции входа", "blue", 11.4, bold=True)
        label(top, 5.41, y+.02, r"$B_k=s_B(\mathbf{v}_k),\qquad C_k=s_C(\mathbf{v}_k)$", "state", 12.5)
        label(top, 5.41, y-.59, r"$\Delta_k=\mathrm{softplus}\!\left(s_\Delta(\mathbf{v}_k)\right)$",
              "state", 12.5)
        link(top, [(8.66, y), (10.80, y)])
        label(top, 9.73, y+.35, r"$B_k,\ \Delta_k$", "state", 11.8)
        box(top, (13.70, y), 5.80, 2.03, "state", "faint")
        label(top, 13.70, y+.62, "Дискретизация в scan", "state", 11.4, bold=True)
        label(top, 13.70, y+.02, r"$\overline{A}_k=\exp(\Delta_k A)$", "state", 12.5)
        label(top, 13.70, y-.59, r"$\overline{B}_k=\Delta_k B_k$", "state", 12.5)
        fig.add_artist(plt.Line2D([.02, .98], [.602, .602], transform=fig.transFigure,
                                  color=p["grid"], lw=.95))

        label(step, .18, 4.79, "Обновление и чтение", size=13.4, align="left", bold=True)
        label(step, 8.38, 4.79, r"$h_k=\overline{A}_k h_{k-1}+\overline{B}_k v_k$",
              "state", 12.6)
        label(step, 14.45, 4.79, r"$y_k=C_k h_k + D v_k$", "green", 12.6)
        y, high, low, radius = 2.10, 3.57, .65, .33
        tap, write, add, state, read, out = 1.55, 3.04, 4.92, 10.03, 12.04, 14.35
        for x in (add, out):
            step.add_patch(Circle((x, y), radius, fc=p["ink"], ec="none", zorder=4))
            label(step, x, y+.015, r"$+$", "bg", 17)
        for x, hue in ((tap, "blue"), (state, "state")):
            step.add_patch(Circle((x, y), .072, fc=p[hue], ec="none", zorder=5))

        # The optional feedthrough comes from the same input as the write branch.
        link(step, [(tap, y), (tap, high), (7.55, high)], "muted", True)
        box(step, (8.19, high), 1.28, .72, "muted", "bg", r"$D$", 13.2)
        link(step, [(8.83, high), (out, high), (out, y+radius)], "muted", True)

        label(step, .59, y, r"$v_k$", "blue", 14.6)
        link(step, [(1.12, y), (write-.75, y)], "blue")
        box(step, (write, y), 1.50, .93, "blue", "sky", r"$\overline{B}_k$")
        link(step, [(write+.75, y), (add-radius, y)], "blue")
        link(step, [(add+radius, y), (read-.74, y)])
        label(step, state, y+.44, r"$h_k$", "state", 14)
        box(step, (read, y), 1.48, .93, "green", "mint", r"$C_k$")
        link(step, [(read+.74, y), (out-radius, y)], "green")
        link(step, [(out+radius, y), (15.76, y)], "green")
        label(step, 16.39, y, r"$y_k$", "green", 14.6)

        # Only the feedback branch passes through the one-step delay.
        link(step, [(state, y), (state, low), (9.58, low)])
        box(step, (8.28, low), 2.60, .88, "memory", "amber", "Задержка на шаг", 10.4)
        link(step, [(6.98, low), (add+.75, low)])
        label(step, 6.32, low+.40, r"$h_{k-1}$", "state", 12)
        box(step, (add, low), 1.50, .88, "state", "faint", r"$\overline{A}_k$")
        link(step, [(add, low+.44), (add, y-radius)])
    return fig, axes
