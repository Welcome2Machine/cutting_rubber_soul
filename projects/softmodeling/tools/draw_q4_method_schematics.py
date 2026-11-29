"""Draw the figures in intact_q4_methods.md and optionally build a local Markdown preview."""

import argparse
import os
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Arc, Polygon
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from prototype.quadrilateral import CORNERS, GAUSS, _transition_patch
from prototype.tip_contact import _capsule_intervals, _merge_intervals


INK, GREY = "#203547", "#5B6D78"
TEAL, RUST = "#007369", "#AA482B"
BODY, METAL, BAND = "#DAEFEA", "#DAE2E9", "#F8DC9A"


def style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next((f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP",
                               "Source Han Sans SC", "Microsoft YaHei", "SimHei",
                               "Droid Sans Fallback") if f in available), None)
    if family is None:
        raise RuntimeError("A Chinese font is required for the figure labels")
    plt.rcParams.update({"font.family": family, "font.size": 12, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                         "axes.edgecolor": GREY, "axes.spines.top": False,
                         "axes.spines.right": False, "mathtext.fontset": "dejavusans",
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def panels(titles):
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.55))
    fig.subplots_adjust(left=.035, right=.97, bottom=.14, top=.83, wspace=.22)
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=12)
    return fig, axes


def canvas(ax, xlim, ylim, *, equal=True):
    ax.set(xlim=xlim, ylim=ylim)
    if equal:
        ax.set_aspect("equal")
    ax.set_axis_off()


def line(ax, points, color=INK, **kw):
    x, y = np.asarray(points).T
    return ax.plot(x, y, color=color, **kw)


def arrow(ax, start, end, color=INK, **kw):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.9,
                                mutation_scale=13, shrinkA=0, shrinkB=0, **kw))


def label(ax, xy, text, color=INK, **kw):
    ax.text(*xy, text, color=color, ha=kw.pop("ha", "center"),
            va=kw.pop("va", "center"), **kw)


def loading():
    fig, (ax, proj) = panels(("试样、刀具与约束", "竖直行程在初始表面上的分解"))
    angle = np.deg2rad(33)
    tangent = np.array([np.cos(angle), -np.sin(angle)])
    normal = np.array([np.sin(angle), np.cos(angle)])
    origin = np.zeros(2)
    right, bottom = 6*tangent, -normal
    contact = 1.4*tangent  # 7/30 along the surface. Drawing unit: specimen height.
    canvas(ax, (-1.32, 5.32), (-4.36, 1.74))
    ax.add_patch(Polygon([origin, right, right+bottom, bottom], fc=BODY, ec=TEAL, lw=1.65))
    for f in np.linspace(.03, .97, 29):
        p = bottom+f*right
        line(ax, [p, p-.20*normal-.12*tangent], GREY, lw=1)
    for end, name, offset in [((.75, 0), "$x$", (.08, 0)), ((0, .75), "$z$", (0, .18))]:
        start = np.array([-.94, -2.23])
        head = start+end
        arrow(ax, start, head)
        label(ax, head+offset, name)
    r = .16  # Enlarge the nose for readability, retaining the surface tangent and pole.
    half = np.deg2rad(13.31685/2)
    center = contact+r*normal
    arc = np.unique(np.r_[np.linspace(-np.pi+half, -half, 65), -np.pi/2-angle, -np.pi/2])
    nose = center+r*np.column_stack((np.cos(arc), np.sin(arc)))
    blade_height = 1.70
    blade = np.vstack((nose[0]+[-blade_height*np.tan(half), blade_height], nose,
                       nose[-1]+[blade_height*np.tan(half), blade_height]))
    ax.add_patch(Polygon(blade, fc=METAL, ec=INK, lw=1.7))
    arrow(ax, (2.32, 1.0), (2.32, .03), RUST)
    label(ax, (2.50, .55), "$d$", RUST, ha="left", fontsize=15)
    ax.plot(*contact, "o", color=TEAL, ms=5, zorder=5)
    ax.annotate("$S_0$", xy=contact, xytext=(.10, .70),
                arrowprops=dict(arrowstyle="-", color=TEAL), color=TEAL)
    anchor = right-1.75*tangent
    line(ax, [anchor, anchor+[1.05, 0]], GREY, ls="--", lw=1)
    ax.add_patch(Arc(anchor, 1.45, 1.45, theta1=-33, theta2=0, color=INK))
    label(ax, anchor+[1.05, -.29], r"$\theta$")
    label(ax, right*.51+bottom*1.66, "固定基座", rotation=-33)

    canvas(proj, (-1.55, 2.25), (-1.67, 1.37))
    p = np.array([0., .78])
    end = p+[0., -1.95]
    foot = p+1.95*np.sin(angle)*tangent
    line(proj, [p-.52*tangent, p+2.25*tangent], GREY, ls="--", lw=1.1)
    arrow(proj, p, end, INK)
    arrow(proj, p, foot, TEAL)
    arrow(proj, foot, end, RUST)
    line(proj, [foot-.12*tangent, foot-.12*tangent-.12*normal, foot-.12*normal], GREY, lw=1)
    label(proj, (-.18, -.19), "$d$", ha="right", fontsize=16)
    label(proj, (.82, .76), r"$d\,\sin\theta$", TEAL, fontsize=15)
    label(proj, (1.12, -.67), r"$d\,\cos\theta$", RUST, fontsize=15)
    label(proj, (1.32, .21), "沿面下坡", TEAL, fontsize=10, ha="left")
    label(proj, (1.12, -.98), "压入表面", RUST, fontsize=10)
    return fig


def spring(ax, x0, x1, y):
    x = np.linspace(x0+.14, x1-.14, 13)
    z = np.array([0.]+[.16*(-1)**i for i in range(11)]+[0.])
    line(ax, np.c_[np.r_[x0, x, x1], y+np.r_[0., z, 0.]], TEAL, lw=2.2)


def material():
    fig, (ax, curve) = panels(("剪切响应的两条支路", "恒定小剪切应变下的理论松弛"))
    canvas(ax, (-.15, 6.25), (-1.69, 1.73), equal=False)
    for x in (.55, 5.55):
        line(ax, [(x, -.65), (x, .65)], lw=2)
    line(ax, [(0., 0.), (.55, 0.)], lw=2)
    line(ax, [(5.55, 0.), (6.12, 0.)], lw=2)
    for a, b, y in [(.55, 1.44, .65), (4.6, 5.55, .65), (.55, .92, -.65),
                     (2.78, 3.15, -.65), (4.05, 5.55, -.65)]:
        line(ax, [(a, y), (b, y)], lw=1.7)
    spring(ax, 1.44, 4.6, .65)
    spring(ax, .92, 2.78, -.65)
    line(ax, [(4.30, -.42), (3.15, -.42), (3.15, -.88), (4.30, -.88)], RUST, lw=2)
    line(ax, [(4.05, -.83), (4.05, -.47)], RUST, lw=2)
    label(ax, (3.02, 1.18), r"平衡弹簧  $G_\infty$")
    label(ax, (1.78, -1.20), r"弹簧  $G_v$")
    label(ax, (4.00, -1.20), r"黏性元件  $\tau$")
    t = np.linspace(0., 5.1, 220)
    ge, gv, tau = .1064, .9424, 1.7
    value = ge+gv/np.e
    curve.plot(t, ge+gv*np.exp(-t/tau), color=TEAL, lw=2.7)
    curve.axhline(ge, color=GREY, ls="--", lw=1.1)
    curve.vlines(tau, 0., value, colors=RUST, linestyles="dotted", lw=1.4)
    curve.plot([0., tau], [ge+gv, value], "o", ms=5, color=TEAL, clip_on=False)
    curve.annotate(r"$G_\infty+G_v$", (.04, ge+gv), (.42, 1.04), fontsize=11)
    curve.text(4.12, ge-.012, r"$G_\infty$", color=GREY, va="top")
    curve.text(tau+.13, value+.03, r"$t=\tau$", color=RUST)
    curve.set(xlim=(0., 5.1), ylim=(0., 1.13), xlabel="时间  $t$ (s)",
              ylabel="剪切模量  $G$ (MPa)", xticks=[0, 1.7, 3.4, 5.1], yticks=[0., .5, 1.])
    fig.subplots_adjust(bottom=.19, wspace=.35)
    return fig


def mesh():
    fig, (ax, cell) = panels(("三条细边和一条粗边的共节点过渡", "一个 Q4 单元的自然坐标"))
    canvas(ax, (-.4, 9.35), (-.91, 4.12))
    for i in range(4):
        line(ax, [(i, 0), (i, 3)], GREY, lw=1.1)
        line(ax, [(0, i), (3, i)], GREY, lw=1.1)
    corners = np.array([[3., 3.], [3., 0.], [6., 0.], [6., 3.]])
    for quad in _transition_patch(*corners):
        ax.add_patch(Polygon(quad, fc=BODY, ec=TEAL, lw=1.5))
    ax.add_patch(Polygon([[6, 0], [9, 0], [9, 3], [6, 3]], fc="none", ec=GREY, lw=1.2))
    ax.scatter([3]*4, range(4), s=24, c=INK, zorder=4)
    for x, s in [(1.5, "刀下细格"), (4.5, "过渡格"), (7.5, "外侧粗格")]:
        label(ax, (x, 3.52), s, fontsize=11)
    for left, right, dimension in [(1, 2, "$h$"), (6, 9, "$3h$")]:
        line(ax, [(left, -.22), (right, -.22)], GREY, lw=.85)
        for x in (left, right):
            line(ax, [(x, -.31), (x, -.13)], GREY, lw=.85)
        label(ax, ((left+right)/2, -.62), dimension)
    canvas(cell, (-1.67, 2.15), (-1.38, 1.38))
    cell.add_patch(Polygon(CORNERS, ec=INK, fc="#F4F8F8", lw=1.4))
    for a, b in [((-1.12, 0), (1.31, 0)), ((0, -1.10), (0, 1.22))]:
        arrow(cell, a, b, GREY, linestyle=":", alpha=.8)
    label(cell, (1.40, -.05), r"$\xi$")
    label(cell, (.13, 1.20), r"$\eta$")
    cell.scatter(*CORNERS.T, s=46, marker="s", facecolors="white", edgecolors=INK, lw=1.6, zorder=4)
    cell.scatter(*GAUSS.T, s=41, color=RUST, zorder=4)
    label(cell, (1.16, .84), "角点", ha="left", fontsize=11)
    cell.annotate("高斯点", xy=GAUSS[1], xytext=(1.16, -.84), color=RUST, fontsize=11,
                  arrowprops=dict(arrowstyle="-", color=RUST))
    return fig


def material_address():
    fig, (ax, ref) = panels(("当前构形中的刀鼻与材料表面", "映回初始表面后的材料地址"))
    canvas(ax, (-.97, .97), (-.46, .65))
    angles = np.linspace(-np.pi*5/6, -np.pi/6, 65)
    arc = np.c_[np.cos(angles), 1+np.sin(angles)]
    gap = .072
    outer = np.array([0., 1.])+(1+gap)*(arc-[0., 1.])
    ax.add_patch(Polygon(np.vstack((arc, outer[::-1])), fc=BAND, ec="none"))
    ax.add_patch(Polygon(np.vstack((arc, [arc[-1, 0], .76], [arc[0, 0], .76])),
                         fc=METAL, ec="none"))
    line(ax, arc, lw=1.8)
    x = np.linspace(-.84, .84, 33)
    separation = .25-.222*np.exp(-((x+.36)/.16)**2)-.22*np.exp(-((x-.40)/.15)**2)
    surface = np.c_[x, 1-np.sqrt(1-x*x)-separation]
    reference_s = .23+1.07*x+.17*x*x  # Illustrative material parametrization.
    line(ax, surface, GREY, lw=1.6)
    pieces, intervals = [], []
    for i, (a, b) in enumerate(zip(surface, surface[1:])):
        portions = _merge_intervals(part for c, d in zip(arc, arc[1:])
                                    for part in _capsule_intervals(a, b, c, d, gap))
        for lo, hi in portions:
            s = reference_s[i]+np.array([lo, hi])*(reference_s[i+1]-reference_s[i])
            pieces.append((s.mean(), a+np.array([lo, hi])[:, None]*(b-a)))
            intervals.append(tuple(s))
    branches = _merge_intervals(intervals, tolerance=1e-12)
    if len(branches) != 2:
        raise ValueError("The schematic requires two disjoint observed intervals")
    edge = np.diff(surface, axis=0)
    beta = np.clip(-np.sum(surface[:-1]*edge, axis=1)/np.sum(edge*edge, axis=1), 0., 1.)
    pole_gap = np.min(np.linalg.norm(surface[:-1]+beta[:, None]*edge, axis=1))
    if pole_gap < gap:
        raise ValueError("The pole in this example must lie outside the observation band")
    for s, segment in pieces:
        line(ax, segment, TEAL if s < branches[0][1] else RUST, lw=4, solid_capstyle="round")
    label(ax, (0, .36), "刀鼻", fontsize=12)
    ax.plot(0, 0, marker="v", ms=5, color=INK)
    ax.annotate("最低点", (0, 0), (.04, .16), ha="left", fontsize=10,
                arrowprops=dict(arrowstyle="-", color=INK))
    label(ax, (-.36, -.13), "Ⅰ", TEAL, fontweight="bold")
    label(ax, (.40, -.13), "Ⅱ", RUST, fontweight="bold")
    label(ax, (0., -.37), "变形后的材料表面", GREY, fontsize=11)

    canvas(ref, (-.46, 1.03), (-.43, .67), equal=False)
    y = .19
    arrow(ref, (-.43, y), (.99, y), GREY)
    line(ref, [(0, y-.07), (0, y+.07)], lw=1.1)
    label(ref, (0, y-.16), "$0$", fontsize=12)
    label(ref, (0, y-.32), "初始下刀地址", fontsize=10)
    for (lo, hi), color, name in zip(branches, (TEAL, RUST), ("Ⅰ", "Ⅱ")):
        line(ref, [(lo, y), (hi, y)], color, lw=5, solid_capstyle="butt")
        for s in (lo, hi):
            line(ref, [(s, y-.04), (s, y+.04)], color, lw=2)
        label(ref, ((lo+hi)/2, y+.16), name, color, fontweight="bold")
    label(ref, (.96, y-.14), "$S-S_0$", ha="right")
    label(ref, (.28, .59), "按各自材料边的参数映回", fontsize=11)
    return fig


def write_offline_markdown(destination, figures):
    source = PROJECT/"docs"/"intact_q4_methods.md"
    if destination.resolve() == source.resolve():
        raise ValueError("Choose a separate file for the locally linked preview")

    def local_reference(link):
        image = figures/link["file"]
        if not image.is_file():
            raise FileNotFoundError(image)
        local = Path(os.path.relpath(image, destination.parent)).as_posix()
        return f'{link["label"]} <{local}>'

    pattern = r'^(?P<label>\[q4-[a-z]+\]:) https://\S+/(?P<file>q4-method-[a-z]+\.png)$'
    preview, count = re.subn(pattern, local_reference, source.read_text(encoding="utf-8"),
                             flags=re.MULTILINE)
    if count != 4:
        raise ValueError(f"Expected four figure references, found {count}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(preview, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the four PNG illustrations")
    parser.add_argument("--offline-markdown", type=Path,
                        help="Write a preview of the canonical document using local images")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    for name, draw in [("loading", loading), ("material", material), ("mesh", mesh),
                       ("address", material_address)]:
        fig = draw()
        fig.savefig(args.output/f"q4-method-{name}.png", dpi=170)
        plt.close(fig)
    if args.offline_markdown:
        write_offline_markdown(args.offline_markdown, args.output)


if __name__ == "__main__":
    main()
