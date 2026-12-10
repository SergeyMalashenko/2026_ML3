"""Matplotlib illustrations for the pinned MambaVision-B-21K seminar."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, MaxNLocator, FuncFormatter
from training_plots import _diagram_style
from vision_runtime import get_bear, channel_trace


def _label(fig,x,y,text,color,size=11.4,align="left",bold=False):
    return fig.text(x, y, text, ha=align, va='center', fontsize=size,
                    color=color, weight='semibold' if bold else 'normal')


def _rule(fig, y, p):
    fig.add_artist(Line2D([.013,.987],[y,y],lw=.85,color=p["grid"],transform=fig.transFigure))


def plot_stages(example, *, theme="light"):
    """Input and measured pre-stage RMS maps, scaled independently for legibility."""
    with _diagram_style(theme) as p:
        fig=plt.figure(figsize=(11.2,4.55),dpi=120)
        _label(fig,.012,.94,"Как меняется изображение в MambaVision-B-21K",p["ink"],14,bold=True)
        _label(fig,.986,.937,"Входы четырёх этапов",p["muted"],11.0,"right")
        _rule(fig,.875,p)
        axes=[]
        cmap=LinearSegmentedColormap.from_list("rms",[p['faint'],"#99c8d6","#397e99","#163857"] if theme=="light" else [p['bg'],"#35647a", "#6dbbb9","#e9fff4"])
        centers=np.linspace(.098,.902,5)
        parts=(("Вход","224 × 224 × 3","Две свёртки","с шагом 2"),
               ("Этап 1","56 × 56 × 128","3 ConvBlock",""),
               ("Этап 2","28 × 28 × 256","3 ConvBlock",""),
               ("Этап 3","14 × 14 × 512","5 Mixer","5 Attention"),
               ("Этап 4","7 × 7 × 1024","3 Mixer","2 Attention"))
        for i, (cx, (title, dims, primary, secondary)) in enumerate(zip(centers,parts)):
            width=.139
            ax=fig.add_axes([cx-width/2,.555-(width*11.2/4.55)/2,width,width*11.2/4.55])
            axes.append(ax)
            ax.axis('off')
            if i==0:
                ax.imshow(example["image"])
            else:
                _,ch,h,w=example['shapes'][i-1]
                rms=example["energy"+str(i)].reshape(h,w)
                low, high=np.percentile(rms,[2,98])
                ax.imshow(rms,vmin=low,vmax=high,cmap=cmap,interpolation='nearest')
            _label(fig,cx,.80,title,p['ink'],12.2,"center",True)
            _label(fig,cx,.314,dims,p["state"],10.9,"center",True)
            _label(fig,cx,.235 if secondary else .196,primary,p["green" if i>2 else "blue" if i else "muted"],11.1,"center",i>0)
            if secondary:
                _label(fig,cx,.167,secondary,p["memory" if i>2 else "muted"],11.1,"center",i>2)
            if i:
                fig.add_artist(FancyArrowPatch((centers[i-1]+.077,.555),(cx-.077,.555),
                                      arrowstyle='-|>',mutation_scale=13,lw=1.4,transform=fig.transFigure,
                                      color=p['muted'],shrinkA=0,shrinkB=0))
        _rule(fig,.100,p)
        _label(fig,.012,.042,"Размеры карт до уменьшения разрешения",p['muted'],10.2)
        _label(fig,.986,.042,"После этапа 4     нормализация   →   среднее по 49 позициям   →   1 000 классов",
               p['state'],10.2,"right")
    return fig,axes


def plot_classification(example, *, theme="light"):
    """Show the source, the actual transformed input and the five highest scores."""
    translations={294:"Бурый медведь",295:"Барибал",278:"Vulpes macrotis",388:"Большая панда",297:"Медведь-губач"}
    with _diagram_style(theme) as p:
        fig=plt.figure(figsize=(11.2,3.72),dpi=120)
        _label(fig,.012,.938,"Какой класс выбрала модель?",p["ink"],14,bold=True)
        _label(fig,.986,.932,"MambaVision-B-21K    ·    "+str(example["backend"]),p["muted"],10.8,"right")
        _rule(fig,.86,p)
        axes=[]
        img=get_bear()
        for x,w,title,content in ((.012,.305,"Исходное фото",img),(.346,.218,"Вход модели",example["image"])):
            a=fig.add_axes([x,.099,w,.655])
            axes.append(a)
            a.imshow(content)
            a.axis("off")
            _label(fig,x,.784,title,p["ink"],11.5,bold=True)
            if x<.2:
                cx,cy=img.width/2,img.height/2
                side=img.height*224/240
                a.add_patch(Rectangle((cx-side/2,cy-side/2),side,side,fill=False,ec="#ffffff",lw=1.45,ls=(0,(4,2))))
        _label(fig,.012,.046,"640 × 457",p["muted"],10.5)
        _label(fig,.346,.046,"224 × 224",p["muted"],10.5)
        logits=example["logits"].astype("float64")
        prob=np.exp(logits-logits.max())
        prob=100*prob/prob.sum()
        _label(fig,.598,.785,"Класс",p["ink"],11.5,bold=True)
        _label(fig,.979,.785,"Softmax",p["ink"],11.5,"right",True)
        for i,idx in enumerate(np.argsort(-prob)[:5]):
            y=.659-.125*i
            if not i:
                fig.add_artist(Rectangle((.590,y-.058),.397,.116,fc=p["mint"],ec="none",transform=fig.transFigure,zorder=0))
            hue=p["green"] if not i else p["ink"]
            name=translations.get(int(idx),str(example["names"][idx]).split(",")[0])
            _label(fig,.6,y,str(idx),p["muted"],10.2)
            _label(fig,.644,y,name,hue,11.2,bold=not i)
            _label(fig,.98,y,f"{prob[idx]:.2f} %".replace(".",","),hue,11.3,"right",not i)
        _label(fig,.598,.046,"Пять наибольших значений из 1 000",p["muted"],10.3)
    return fig,axes


def plot_scan(example, *, stage=3, channel=3, k=120, theme="light"):
    """Compare one recurrent channel with the actual scan output before concat."""
    trace=channel_trace(example, stage, channel)
    L=len(trace["x"])
    side=int(np.sqrt(L))
    if not 0<=k<L:
        raise ValueError(f"Для этапа {stage} номер k должен быть от 0 до {L-1}.")
    r,c=divmod(k,side)
    with _diagram_style(theme) as p:
        fig=plt.figure(figsize=(11.2,5.37),dpi=120)
        _label(fig,.012,.954,"Что хранится после одного шага scan",p["ink"],14,bold=True)
        _label(fig,.986,.95,f"Этап {stage}    ·    первый Mixer    ·    канал {channel}",p["muted"],11,"right")
        _rule(fig,.894,p)
        _label(fig,.018,.824,rf"Позиция $({r}, {c})$   →   $k={k}$",p['ink'],12,bold=True)
        a=fig.add_axes([.018,.216,.27,.564])
        a.imshow(example["image"],extent=(-.5,side-.5,side-.5,-.5))
        for v in np.arange(.5,side-1,1.):
            a.axhline(v,lw=.54,color='white',alpha=.64)
            a.axvline(v,lw=.54,color='white',alpha=.64)
        a.add_patch(Rectangle((-.5,-.5),side,r,facecolor="#132e51",alpha=.22,lw=0))
        a.add_patch(Rectangle((-.5,r-.5),c,1,facecolor="#132e51",alpha=.22,lw=0))
        a.add_patch(Rectangle((c-.5,r-.5),1,1,facecolor='#ffdc66',edgecolor="#26354c",lw=1.4))
        a.axis('off')
        _label(fig,.018,.147,rf"$k={side}\cdot {r}+{c}={k}$",p["state"],12.0)
        _label(fig,.018,.077,"Сетка позиций на входном фото",p['muted'],10.0)
        _label(fig,.354,.824,r"Состояние $h_k$ по всем позициям",p["ink"],11.8,bold=True)
        _label(fig,.985,.822,"минус",p['blue'],10.4,"right")
        _label(fig,.917,.822,"плюс",p['memory'],10.4,"right")
        h=trace["state"].T
        lim=max(float(np.max(np.abs(h))),1e-10)
        palette=LinearSegmentedColormap.from_list("signed",[p['blue'],p["faint"],p['memory']])
        b=fig.add_axes([.354,.511,.627,.265])
        b.imshow(h,aspect="auto",interpolation="nearest",cmap=palette,vmin=-lim,vmax=lim)
        b.set_yticks([0,1,2,3,4,5,6,7],labels=[str(n) for n in range(8)])
        b.set_xticks([])
        b.tick_params(length=0,labelsize=9,colors=p["muted"])
        b.spines[:].set_visible(False)
        b.axvline(k,c=p['ink'],lw=1.05)
        lower=fig.add_axes([.354,.112,.627,.274])
        lower.spines[:].set_visible(False)
        lower.grid(True,lw=.72,color=p["grid"])
        lower.tick_params(length=0,pad=4,labelsize=9.6,colors=p["muted"])
        lower.set_xlim(-.5,L-.5)
        lower.set_xticks([0,40,80,120,160,195] if L==196 else [0,8,16,24,32,40,48])
        lower.yaxis.set_major_locator(MaxNLocator(4))
        lower.yaxis.set_major_formatter(FuncFormatter(lambda v,i: f"{v:g}".replace(".",",").replace("-","−")))
        lower.axvline(k,color=p["state"],lw=1.05)
        for name,legend,hue,style,width in [('actual',r"Выход $y_k$","state","-",1.8),
                         ('read',r"Чтение $C_k h_k$","green","--",1.55),('skip',r"Прямой путь $D x_k$","memory","-",1.16)]:
            lower.plot(trace[name],label=legend,color=p[hue],lw=width,ls=style)
        lower.scatter([k],[trace['actual'][k]],s=34,c=p['state'],edgecolor=p['bg'],zorder=8)
        lower.legend(loc="lower left",bbox_to_anchor=(-.012,1.01),ncol=3,fontsize=10.2,
                     columnspacing=1.55,frameon=False,borderaxespad=0,labelcolor=p['ink'])
        _label(fig,.667,.025,r"Позиция токена $k$",p['muted'],10.4,'center')
    return fig,(a,b,lower)



def plot_mixer(*, theme="light"):
    """Draw a MambaVision block at inference and expand its two-branch mixer."""
    with _diagram_style(theme) as p:
        fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.08), dpi=120,
                                  gridspec_kw={"height_ratios": [2.86, 6.15]})
        fig.subplots_adjust(left=.012, right=.988, top=.998, bottom=.002, hspace=.05)
        block, mix = axes
        for ax, height in zip(axes, (2.86, 6.15)):
            ax.set(xlim=(0, 17.2), ylim=(0, height), aspect="equal")
            ax.axis("off")

        def text(ax, x, y, label, color="ink", size=11.4, bold=False, align="center"):
            ax.text(x, y, label, ha=align, va="center", color=p[color], size=size,
                    weight="bold" if bold else "normal", zorder=6)

        def box(ax, x, y, w, h, label, color="state", fill="faint", size=11.7,
                sub=None, subsize=10.3, bold=False):
            ax.add_patch(FancyBboxPatch(
                (x - w/2, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=.10",
                lw=1.38, ec=p[color], fc=p[fill], zorder=4))
            text(ax, x, y + (.20 if sub else 0), label, color, size, bold)
            if sub:
                text(ax, x, y - .215, sub, color, subsize)

        def arrow(ax, path, color="state", lw=1.55):
            if len(path) > 2:
                ax.plot(*zip(*path[:-1]), color=p[color], lw=lw,
                        solid_joinstyle="round", zorder=2)
            ax.add_patch(FancyArrowPatch(
                path[-2], path[-1], arrowstyle="-|>", mutation_scale=12.5,
                lw=lw, color=p[color], shrinkA=0, shrinkB=0, zorder=3))

        def dot(ax, x, y, color="state"):
            ax.add_patch(Circle((x, y), .065, color=p[color], zorder=5))

        # DropPath is the identity at inference.
        text(block, .16, 2.47, "Блок MambaVision", size=13.5, bold=True, align="left")
        text(block, 17.02, 2.47, r"Режим eval()   ·   $g_1$ и $g_2$ — масштабы ветвей",
             "muted", 10.8, align="right")
        y = .81
        text(block, .35, y, r"$X$", "state", 14.1)
        text(block, 16.83, y, r"$Y$", "state", 14.1)
        for i, x0 in enumerate((0., 7.78), 1):
            tap, norm, fn, gain, add = [x0 + v for v in (.97, 2.28, 4.74, 6.80, 8.09)]
            dot(block, tap, y)
            arrow(block, [(tap, y), (tap, 1.73), (add, 1.73), (add, y+.29)], "muted", 1.3)
            box(block, norm, y, 1.72, .89, f"norm{i}")
            if i == 1:
                box(block, fn, y, 2.02, .89, "Mixer", "blue", "sky", bold=True)
            else:
                box(block, fn, y, 2.02, .89, "MLP")
            box(block, gain, y, 1.07, .89, rf"$\times\,g_{i}$", size=12.0)
            block.add_patch(Circle((add, y), .29, fc=p["ink"], ec="none", zorder=4))
            text(block, add, y+.013, r"$+$", "bg", 16.5)
            for left, right in [(x0+.60, norm-.86), (norm+.86, fn-1.01),
                                (fn+1.01, gain-.535), (gain+.535, add-.29)]:
                arrow(block, [(left, y), (right, y)])
        arrow(block, [(16.16, y), (16.56, y)])
        block.plot([.16, 17.02], [.045, .045], lw=1.0, color=p["grid"])

        text(mix, .16, 5.78, "MambaVisionMixer", "blue", 13.5, True, "left")
        text(mix, 17.02, 5.78, "Этап 3   ·   512 каналов   ·   некаузальные поканальные свёртки",
             "muted", 10.8, align="right")
        xrow, zrow = 2.70, .82
        mid = (xrow + zrow)/2
        box(mix, 1.22, mid, 2.08, 1.16, "in_proj", sub="256 + 256")
        box(mix, 13.96, mid, 2.04, 1.16, "concat", sub="по каналам")
        box(mix, 16.26, mid, 1.61, .89, "out_proj", size=11.2)
        arrow(mix, [(14.98, mid), (15.455, mid)])
        for row, name, color, fill in [(xrow, "x", "blue", "sky"),
                                       (zrow, "z", "memory", "amber")]:
            yy = mid + (.22 if row == xrow else -.22)
            arrow(mix, [(2.26, yy), (2.74, yy), (2.74, row), (3.38, row)], color)
            text(mix, 3.04, row+.27, "$" + name + "$", color, 12.4)
            box(mix, 4.58, row, 2.40, 1.14, f"conv1d_{name}", color, fill, sub="SiLU")
            start = 12.03 if row == xrow else 5.78
            arrow(mix, [(start, row), (12.47, row), (12.47, yy), (12.94, yy)], color)

        # x is both the scan input and the source of B, C and the positive step.
        arrow(mix, [(5.78, xrow), (8.55, xrow)], "blue")
        dot(mix, 6.22, xrow, "blue")
        text(mix, 7.40, xrow+.27, "Вход SSM", "blue", 10.5)
        arrow(mix, [(6.22, xrow), (6.22, 4.69), (6.75, 4.69)], "blue")
        box(mix, 7.65, 4.69, 1.80, .88, "x_proj", "blue", "sky")
        arrow(mix, [(8.55, 4.69), (9.87, 4.69)], "blue")
        text(mix, 9.2, 4.98, r"$\tau_k$", "blue", 11.7)
        box(mix, 10.95, 4.69, 2.16, 1.15, "dt_proj", "blue", "sky", sub="softplus")
        arrow(mix, [(7.65, 4.25), (7.65, 3.74), (9.16, 3.74), (9.16, 3.27)], "blue")
        text(mix, 8.52, 4.02, r"$B_k,\ C_k$", "blue", 11.8)
        arrow(mix, [(10.95, 4.115), (10.95, 3.27)], "blue")
        text(mix, 11.43, 3.68, r"$\Delta_k$", "blue", 12.2)
        box(mix, 10.29, xrow, 3.48, 1.14, "Selective scan", "green", "mint", 11.9,
            sub=r"Общие $A$ и $D$", subsize=10.5, bold=True)
        text(mix, 9.00, zrow+.31, "Локальные признаки", "memory", 10.9)
    return fig, axes



# NVIDIA's 11 reported checkpoints in the order of the supplied table.
# The short model name is the suffix of the MambaVision model name.
FAMILY = tuple(
    dict(name=name, top1=top1, top5=top5, params_m=params, gflops=ops,
         resolution=side, pretraining="ImageNet-" + pretrain)
    for name, top1, top5, params, ops, side, pretrain in (
        ("L3-512-21K", 88.1, 98.6, 739.6, 489.1, 512, "21K"),
        ("L3-256-21K", 87.3, 98.3, 739.6, 122.3, 256, "21K"),
        ("L2-512-21K", 87.3, 98.4, 241.5, 196.3, 512, "21K"),
        ("L-21K",      86.1, 97.9, 227.9,  34.9, 224, "21K"),
        ("L2",         85.3, 97.2, 241.5,  37.5, 224, "1K"),
        ("L",          85.0, 97.1, 227.9,  34.9, 224, "1K"),
        ("B-21K",      84.9, 97.5,  97.7,  15.0, 224, "21K"),
        ("B",          84.2, 96.9,  97.7,  15.0, 224, "1K"),
        ("S",          83.3, 96.5,  50.1,   7.5, 224, "1K"),
        ("T2",         82.7, 96.3,  35.1,   5.1, 224, "1K"),
        ("T",          82.3, 96.2,  31.8,   4.4, 224, "1K"),
    )
)


def plot_family(*, theme="light"):
    """Show NVIDIA's reported accuracy vs. compute, highlighting the demo model."""
    labels = {
        "T": (10, -2), "T2": (10, 1), "S": (10, 0),
        "B": (11, -2), "B-21K": (-15, 1), "L": (7, -11), "L2": (11, 2),
        "L-21K": (-11, 0), "L3-256-21K": (-11, 0),
        "L2-512-21K": (11, 0), "L3-512-21K": (-11, 0),
    }
    with _diagram_style(theme) as p:
        fig, ax = plt.subplots(figsize=(11.2, 5.52), dpi=120)
        fig.subplots_adjust(left=.083, right=.982, top=.839, bottom=.151)
        fig.text(.012, .954, "MambaVision на ImageNet-1K", va="center",
                 fontsize=14, color=p["ink"], weight="bold")
        fig.text(.516, .954, "Предобучение", fontsize=10.6,
                 va="center", ha="right", color=p["muted"])
        keys = {"ImageNet-1K": ("o", "blue"), "ImageNet-21K": ("D", "green")}
        for x, (name, (marker, hue)) in zip((.542, .709), keys.items()):
            fig.add_artist(Line2D([x], [.954], marker=marker, ms=7, lw=0,
                                  color=p[hue], transform=fig.transFigure))
            fig.text(x+.014, .954, name, fontsize=10.6, color=p[hue], va="center")
        fig.text(.988, .954, "Данные NVIDIA", fontsize=10.2, ha="right",
                 va="center", color=p["muted"])
        fig.add_artist(Line2D([.012, .988], [.894, .894], color=p["grid"],
                              lw=.85, transform=fig.transFigure))
        ax.set_xscale("log")
        ticks = [5, 10, 20, 50, 100, 200, 500]
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(range(82, 89))
        ax.set_xlim(3.96, 585)
        ax.set_ylim(81.85, 88.45)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(True, color=p["grid"], lw=.76, alpha=.76)
        ax.tick_params(length=0, colors=p["muted"], pad=7, labelsize=10)
        ax.set_xlabel("GFLOPs на одно изображение  ·  логарифмическая шкала",
                      color=p["muted"], fontsize=11, labelpad=11)
        ax.set_ylabel("Top-1, %", fontsize=11, color=p["muted"], labelpad=10)
        records = {row["name"]: row for row in FAMILY}
        for name, row in records.items():
            x, y = row["gflops"], row["top1"]
            marker, hue = keys[row["pretraining"]]
            if name == "B-21K":
                ax.scatter(x, y, s=354, marker="o", fc=p["mint"],
                           ec=p["green"], lw=1.4, zorder=3)
            ax.scatter(x, y, s=84, marker=marker, fc=p[hue],
                       lw=1.1, ec=p["bg"], zorder=4)
            dx, dy = labels[name]
            ax.annotate(name, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else "left", va="center",
                        color=p[hue], fontsize=10.8,
                        weight="bold" if name == "B-21K" else "normal")
        # Position the comparison within the empty lower-right plot area.
        table = ax.inset_axes([.472, .047, .524, .358])
        table.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
        table.spines[:].set_visible(False)
        table.set_facecolor(p["bg"])
        table.axhspan(.345, .665, color=p["mint"], lw=0)
        table.axhline(.018, color=p["grid"], lw=.85)
        cols = (.026, .551, .756, .969)
        for n, (x, name) in enumerate(zip(cols, ("Модель", "Вход", "GFLOPs", "Top-1"))):
            table.text(x, .83, name, color=p["muted"], fontsize=10.1,
                       va="center", ha="left" if n == 0 else "right")
        for y, key in ((.506, "B-21K"), (.186, "L3-512-21K")):
            row = records[key]
            side = row["resolution"]
            demo = key == "B-21K"
            values = (key + ("  ·  пример" if demo else ""), f"{side}×{side}",
                      f"{row['gflops']:.1f}".replace(".", ","),
                      f"{row['top1']:.1f} %".replace(".", ","))
            for n, (x, value) in enumerate(zip(cols, values)):
                table.text(x, y, value, va="center", ha="left" if n == 0 else "right",
                           fontsize=10.4, color=p["green"] if demo else p["ink"],
                           weight="bold" if demo else "normal")
    return fig, (ax, table)


def published_results():
    """Keep NVIDIA's full table and original throughput plot in two disclosures."""
    import base64
    import csv
    from html import escape
    from pathlib import Path
    from IPython.display import HTML
    root = Path(__file__).resolve().parent
    rows = []
    with (root / "checkpoints.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if row[0] == "model":
                continue
            name = row[0].removeprefix("MambaVision-")
            values = [name] + [v.replace(".", ",") for v in row[1:5]] + [row[5].replace("x", "×"), row[6]]
            cells = [escape(value) for value in values]
            cells.extend(f'<a href="{escape(link, quote=True)}">{label}</a>' for link, label in zip(row[7:], ["HF", "веса"]))
            if name == "B-21K":
                cells = [f"<b>{v}</b>" for v in cells]
            rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    headers = ["Модель", "Top-1, %", "Top-5, %", "Млн парам.", "GFLOPs", "Вход", "Предобучение", "HF", "Веса"]
    head = "".join(f"<th>{v}</th>" for v in headers)
    raw = (root / "materials" / "original-throughput.png").read_bytes()
    payload = base64.b64encode(raw).decode("ascii")
    return HTML(
        "<details><summary><b>Все 11 моделей, метрики и ссылки на веса</b></summary>"
        '<div class="table" style="overflow-x:auto"><table><thead><tr>' + head +
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></details>"
        "<details><summary><b>Точность и пропускная способность в статье, рисунок 1</b></summary>"
        '<img width="640" style="max-width:100%" alt="ImageNet-1K, A100 и пакет 128" src="data:image/png;base64,'
        + payload + '"></details>'
    )
