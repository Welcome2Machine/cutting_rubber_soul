"""Render audited Fy and signed material-address observations from stage 2 CSVs.

Run as a module from projects/softmodeling. Both the source closeout ZIP and
the plot-data ZIP contain the required input tables and checksums.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

BANDS = ('primary', 'narrow', 'wide')
BAND_NAMES = {'primary': '主带', 'narrow': '窄带', 'wide': '宽带'}
GAPS = {'primary': .0005, 'narrow': .000125, 'wide': .00125}
GROUP_NAMES = {'symmetry': '对中与网格对称性', 'ratio': '松弛支模量比例',
               'centered_rheology': '居中镜像材料对照', 'wet57': '细网格对照',
               'ogden': '平衡支 Ogden 指数', 'radius': '圆鼻半径与网格',
               'stage1_reference': '阶段 1 参考'}
MODES = {'DRY': '干态', 'LUB': '润滑'}
INK, MUTED, GRID = '#172c3b', '#415764', '#dbe4e8'
BLUE, ORANGE, TEAL, RED, GREY = '#236291', '#b95513', '#087762', '#b03148', '#edf0f1'
RADIUS_COLORS = {20: BLUE, 10: ORANGE, 5: TEAL}
FIG_SIZE = (11.7, 8.27)
STEM = 'intact-stage2-Fy-SA'


@dataclass(frozen=True)
class Observation:
    status: str
    unique: float | None
    candidates: tuple
    intervals: tuple


def observation(pole_status, pole, candidates, nose_status, intervals):
    candidates = tuple(float(v) for v in candidates)
    intervals = tuple((float(lo), float(hi)) for lo, hi in intervals)
    expected_pole = ('no_tip_contact' if not candidates else
                     'unique' if len(candidates) == 1 else 'ambiguous')
    expected_nose = ('no_nose_contact' if not intervals else
                     'connected' if len(intervals) == 1 else 'disconnected')
    if (pole_status != expected_pole or nose_status != expected_nose or
            (pole is not None) != (expected_pole == 'unique') or
            (pole is not None and pole != candidates[0]) or
            not all(math.isfinite(v) for v in candidates) or
            any(not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi) for lo, hi in intervals) or
            any(left[1] >= right[0] for left, right in zip(intervals, intervals[1:]))):
        raise ValueError('Inconsistent pole candidate or material-interval observation')
    return Observation(pole_status, pole, candidates, intervals)


@dataclass
class Curve:
    meta: dict
    depth: list = field(default_factory=list)
    fy: list = field(default_factory=list)
    bands: dict = field(default_factory=lambda: {b: [] for b in BANDS})

    @property
    def name(self):
        return self.meta['case_id']

    @property
    def target(self):
        return float(self.meta['target_mm'])

    @property
    def complete(self):
        return abs(self.depth[-1] - self.target) < 1e-10


def rows(archive, name):
    with archive.open(name) as raw, io.TextIOWrapper(raw, encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def load_curves(archive):
    checked=set()
    for line in archive.read('SHA256SUMS.txt').decode().splitlines():
        digest, name = line.split('  ', 1)
        if name in checked or hashlib.sha256(archive.read(name)).hexdigest() != digest:
            raise ValueError('Source checksum mismatch for ' + name)
        checked.add(name)
    if not {'sources.json','case_summary.csv','accepted_forces.csv','sa_observations.csv'} <= checked:
        raise ValueError('Missing authenticated figure inputs')
    curves = {}
    for meta in rows(archive, 'case_summary.csv'):
        cid = meta['case_id']
        if cid in curves or meta['audit'] != 'completed' or meta['export'] != 'completed':
            raise ValueError('Duplicate case or incomplete audit/export for ' + cid)
        curves[cid] = Curve(meta)
    for row in rows(archive, 'accepted_forces.csv'):
        c = curves[row['case_id']]
        d, fy = float(row['depth_mm']), float(row['Fy_N'])
        if not math.isfinite(d) or not math.isfinite(fy) or (c.depth and d <= c.depth[-1]):
            raise ValueError('Invalid force or non-increasing depth in ' + c.name)
        c.depth.append(d)
        c.fy.append(fy)
    for row in rows(archive, 'sa_observations.csv'):
        c = curves[row['case_id']]
        band = row['band']
        seq = c.bands[band]
        if (float(row['gap_mm']) != GAPS[band] or len(seq) >= len(c.depth) or
                float(row['depth_mm']) != c.depth[len(seq)]):
            raise ValueError('SA does not match the force depth or observation band in ' + c.name)
        pole = float(row['pole_offset_mm']) if row['pole_offset_mm'] else None
        seq.append(observation(row['pole_status'], pole, json.loads(row['pole_candidates_mm']),
                               row['nose_status'], json.loads(row['nose_offset_intervals_mm'])))
    for c in curves.values():
        if (not c.depth or c.depth[0] != 0 or len(c.depth) != int(c.meta['audited']) or
                not math.isclose(c.depth[-1], float(c.meta['audited_mm']), abs_tol=1e-11, rel_tol=0) or
                c.depth[-1] > c.target + 1e-10 or c.complete != (c.meta['solve'] == 'completed') or
                any(len(seq) != len(c.depth) for seq in c.bands.values())):
            raise ValueError('Incomplete or mismatched table coverage for ' + c.name)
    return curves


def matched_groups(curves):
    groups = defaultdict(list)
    for c in curves.values():
        m = c.meta
        key = (m['source'] != 'stage2', int(m['angle_deg']), float(m['drop_s_mm']),
               m['mirror_mesh'] == 'True', float(m['Gv_over_Ginf']), float(m['alpha_eq']),
               -float(m['radius_um']), -float(m['surface_um']), c.target)
        groups[key].append(c)
    ordered = []
    for _, pair in sorted(groups.items()):
        if len(set(c.meta['condition'] for c in pair)) != len(pair):
            raise ValueError('Repeated friction condition in a matched group')
        ordered.append(sorted(pair, key=lambda c: c.meta['condition']))
    return ordered


def limits(values, minimum_span=None, include_zero=True):
    vals = list(values)
    if include_zero:
        vals.append(0.)
    lo, hi = min(vals), max(vals)
    span = max(hi-lo, minimum_span or 0.)
    if not span:
        span = 1.
    extra = max(.07*span, (span-(hi-lo))/2)
    return lo-extra, hi+extra


def sa_coordinates(depths, observations):
    """One vertical segment per component per state. Never join successive addresses."""
    segments, unique, ambiguous = [], [], []
    for d, obs in zip(depths, observations, strict=True):
        segments.extend([((d, 1000*lo), (d, 1000*hi)) for lo, hi in obs.intervals])
        if obs.unique is not None:
            unique.append((d, 1000*obs.unique))
        elif obs.candidates:
            ambiguous.extend((d, 1000*v) for v in obs.candidates)
    return segments, unique, ambiguous


def plot_sa(ax, c, band, interval_color=TEAL, point_color=INK, width=1.5, size=6):
    segments, unique, ambiguous = sa_coordinates(c.depth, c.bands[band])
    if segments:
        ax.add_collection(LineCollection(segments, colors=interval_color, linewidths=width,
                                         alpha=.74, capstyle='round', zorder=2))
    if unique:
        x, y = zip(*unique)
        ax.scatter(x, y, marker='o', c=point_color, s=size, linewidths=0, zorder=3)
    if ambiguous:
        x, y = zip(*ambiguous)
        ax.scatter(x, y, marker='x', c=RED, s=13, linewidths=.7, zorder=4)


def sa_extent(cases, band):
    vals = [v*1000 for c in cases for obs in c.bands[band]
            for v in (*obs.candidates, *(x for interval in obs.intervals for x in interval))]
    return limits(vals, minimum_span=2.) if vals else (-1., 1.)


def frame(ax, xmax, ylim, *, xlabel=False):
    ax.set_facecolor('white')
    ax.grid(axis='y', color=GRID, linewidth=.55, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_color('#9caeb6')
    ax.tick_params(colors=MUTED, length=3, width=.65, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
    ax.set_xlim(-.014*xmax, xmax*1.013)
    ax.set_ylim(*ylim)
    if xlabel:
        ax.set_xlabel('刀具竖直压入位移 d（mm）', color=INK, fontsize=10)
    else:
        ax.tick_params(labelbottom=False)


def unreached(ax, c):
    if not c.complete:
        ax.axvspan(c.depth[-1], c.target, facecolor=GREY, linewidth=0, zorder=0)
        ax.axvline(c.depth[-1], color='#778b94', linestyle=':', linewidth=.7, zorder=1)


def force_line(ax, c, color, style='-', *, xmax=None, factor=1.):
    d, y = np.asarray(c.depth), factor*np.asarray(c.fy)
    within = d <= (xmax + 1e-10 if xmax is not None else np.inf)
    ax.plot(d[within], y[within], color=color, linestyle=style, linewidth=1.45, zorder=2)
    if within[-1]:
        ax.plot(d[-1], y[-1], marker='o' if c.complete else 'x', ms=4.4, mec=color,
                mfc='white', mew=.95, linestyle='none', zorder=4)


def head(fig, title, sub):
    fig.set_facecolor('white')
    fig.text(.071, .959, title, fontsize=20, weight='bold', color=INK, va='top')
    fig.text(.071, .899, sub, fontsize=10.5, color=MUTED, va='top')


def footer(fig, text, page):
    fig.text(.071, .027, text, color=MUTED, fontsize=8.3, va='bottom')
    fig.text(.956, .027, str(page), color=MUTED, fontsize=9, va='bottom', ha='right')


def radius_curve(curves, condition, r):
    return curves[f'S2_A33_{condition}_V1_R{r}_H125']


def front(curves):
    fig, axes = plt.subplots(2, 2, figsize=FIG_SIZE)
    fig.subplots_adjust(left=.087, right=.955, top=.775, bottom=.17, hspace=.35, wspace=.18)
    head(fig, '33° 三种圆鼻半径下的水平反力与滑移',
         '同一表面网格 h = 1.25 µm　｜　Gv/G∞ = 1　｜　平衡支 α = 2　｜　下压速度 200 µm/s')
    colors = [Line2D([], [], color=col, lw=2.4, label=f'R = {r} µm') for r,col in RADIUS_COLORS.items()]
    fig.legend(handles=colors, ncol=3, frameon=False, loc='upper left',
               bbox_to_anchor=(.063,.866), handlelength=2, columnspacing=2, fontsize=10)
    selected = [radius_curve(curves, mode, r) for mode in MODES for r in RADIUS_COLORS]
    force_lim = limits(v for c in selected for v in c.fy)
    addr_lim = sa_extent(selected,'primary')
    for col,(mode,title) in enumerate(MODES.items()):
        upper, lower = axes[:,col]
        frame(upper,.7,force_lim)
        frame(lower,.7,addr_lim,xlabel=True)
        upper.set_title(title+('　μ = 0.35' if mode=='DRY' else '　μ = 0.10'),
                        loc='left', fontsize=13, weight='bold', color=INK)
        for r,color in RADIUS_COLORS.items():
            c=radius_curve(curves,mode,r)
            force_line(upper,c,color)
            point_color = to_hex([channel * .62 for channel in to_rgb(color)])
            plot_sa(lower, c, 'primary', interval_color=color, point_color=point_color, width=2.5, size=6)
        lower.set_title('主观测带　0.5 µm',loc='left',fontsize=11,color=MUTED)
    axes[0,0].set_ylabel('整刀水平反力 Fy（N）')
    axes[1,0].set_ylabel('有符号材料地址变化 SA（µm）')
    fig.text(.087,.079,'SA = S − S0。每条竖段表示该深度一个圆鼻材料地址区间，深色圆点表示唯一刀尖极点地址。',fontsize=9.6,color=INK)
    nodata = all(not obs.candidates and not obs.intervals for mode in MODES
                 for obs in radius_curve(curves,mode,20).bands['primary'])
    if nodata:
        footer(fig,'两个 R20 工况在主带内均未检出地址。Fy 取全部受审节点，SA 仅标出带内的实际观测。',1)
    else:
        footer(fig,'Fy 取全部受审节点，SA 仅标出带内的实际观测。',1)
    return fig


def force_overview(curves):
    fig, axes = plt.subplots(2,2,figsize=FIG_SIZE)
    fig.subplots_adjust(left=.085,right=.957,top=.785,bottom=.175,hspace=.64,wspace=.21)
    head(fig,'0°、33°、57° 的整刀水平反力',
         'Fy 为橡胶作用于刀具的实验室水平分量，正向与求解器 x 轴一致。各窗保留实际零点反力与真实加载子步。')
    status_handles=[Line2D([],[],color=INK,label='干态',lw=1.4),
                    Line2D([],[],color=INK,ls='--',label='润滑',lw=1.4),
                    Line2D([],[],color=INK,ls='none',marker='o',mfc='white',ms=4,label='达到本案目标'),
                    Line2D([],[],color=INK,ls='none',marker='x',ms=5,label='数值停止')]
    fig.legend(handles=status_handles,loc='upper left',bbox_to_anchor=(.063,.865),
               ncol=4,frameon=False,fontsize=9.4,handlelength=2.3,columnspacing=1.8)
    panels = [
        ('0° · 对中与网格',1.5,[('原地址 7 mm',BLUE,'A0_{}_1500'),('居中普通',ORANGE,'S2_C15_REG_{}'),('居中镜像',TEAL,'S2_C15_MIR_{}')]),
        ('33° · R20，h = 5 µm',.9,[('参考比 8.857',BLUE,'A33_{}_1500'),('模量比 1',ORANGE,'S2_A33_{}_V1')]),
        ('57° · R20，h = 2.5 µm',.40,[('参考润滑',BLUE,'A57_LUB_H2_1500'),('模量比 1',ORANGE,'S2_A57_{}_V1_H25')]),
        ('57° 干态 · R20，h = 5 µm',.9,[('比 0',BLUE,'S2_A57_DRY_V0'),('比 0.5',ORANGE,'S2_A57_DRY_V05'),
                                      ('比 1',TEAL,'S2_A57_DRY_V1'),('比 2','#85579a','S2_A57_DRY_V2')])]
    for j,(ax,(title,xmax,groups)) in enumerate(zip(axes.flat,panels)):
        handles=[]; values=[]
        for label,color,pattern in groups:
            names=[pattern.format(mode) for mode in MODES] if '{}' in pattern else [pattern]
            for name in names:
                c=curves[name]
                force_line(ax,c,color,'-' if c.meta['condition']=='DRY' else '--',xmax=xmax)
                values.extend(y for d,y in zip(c.depth,c.fy) if d<=xmax+1e-10)
            handles.append(Line2D([],[],color=color,lw=2,label=label))
        frame(ax,xmax,limits(values),xlabel=True)
        ax.set_ylabel('Fy（N）')
        ax.set_title(title,loc='left',fontsize=12,weight='bold',color=INK)
        ax.legend(handles=handles,loc='upper left' if j!=0 else 'lower left',framealpha=.92,
                  facecolor='white',edgecolor='none',fontsize=8,ncol=2,handlelength=1.5)
    footer(fig,'33° 与右下 57° 图显示 0–0.90 mm。左下 57° 显示三个受审前缀。各组完整范围和两种观测量见逐案图。',2)
    return fig


def geometry_text(m):
    return ('居中镜像' if m['mirror_mesh']=='True' else
            '居中普通' if float(m['drop_s_mm'])==15 else '原地址普通网格')


def number(value):
    return f'{float(value):.4g}'


def contents(groups):
    fig=plt.figure(figsize=FIG_SIZE)
    head(fig,'图册索引','按相同角度、材料、半径、网格和下刀地址配对。单独运行的条件单列。')
    middle=(len(groups)+1)//2
    for column,part in enumerate((groups[:middle],groups[middle:])):
        x=.07+column*.47
        fig.text(x,.823,'页',color=MUTED,fontsize=9)
        fig.text(x+.034,.823,'条件',color=MUTED,fontsize=9)
        fig.text(x+.438,.823,'干 / 润滑已审深度（mm）',ha='right',color=MUTED,fontsize=8.7)
        for j,pair in enumerate(part):
            m=pair[0].meta
            role='参考 ' if m['source']=='stage1_release' else ''
            where=geometry_text(m) if int(m['angle_deg'])==0 else 'R'+number(m['radius_um'])+' / h'+number(m['surface_um'])
            exp=' · α4' if float(m['alpha_eq'])==4 else ''
            label=f"{role}{m['angle_deg']}°  {where} · 比 {number(m['Gv_over_Ginf'])}{exp}"
            ends={c.meta['condition']:f'{c.depth[-1]:.4f}'.rstrip('0').rstrip('.') for c in pair}
            y=.779-j*.044
            fig.text(x,y,str(4+column*middle+j),fontsize=9.3,color=TEAL)
            fig.text(x+.034,y,label,fontsize=9.1,color=INK)
            fig.text(x+.438,y,ends.get('DRY','—')+' / '+ends.get('LUB','—'),fontsize=8.9,ha='right',color=MUTED)
    footer(fig,'R 与 h 的单位为 µm。模量比为 Gv/G∞。索引深度取显示精度，逐案页与 CSV 给出实际受审终点。',3)
    return fig


def case_page(pair, page):
    meta=pair[0].meta
    fig,axes=plt.subplots(4,len(pair),squeeze=False,figsize=FIG_SIZE,
                          gridspec_kw={'height_ratios':[1.25,1.15,.90,.90]})
    fig.subplots_adjust(left=.09,right=.95,top=.766,bottom=.145,hspace=.48,wspace=.19)
    origin='阶段 2' if meta['source']=='stage2' else '阶段 1 参考'
    head(fig,f"{meta['angle_deg']}°　{GROUP_NAMES[meta['group']]}",
         f"{origin}　｜　{geometry_text(meta)}　S0 = {number(meta['drop_s_mm'])} mm　｜　Gv/G∞ = {number(meta['Gv_over_Ginf'])}　α∞ = {number(meta['alpha_eq'])}　｜　R = {number(meta['radius_um'])} µm　h = {number(meta['surface_um'])} µm")
    max_force=max(abs(v) for c in pair for v in c.fy)
    factor=1e6 if 0<max_force<1e-4 else 1
    fy_limits=limits((factor*y for c in pair for y in c.fy))
    band_limits={b:sa_extent(pair,b) for b in BANDS}
    for col,c in enumerate(pair):
        x=axes[0,col].get_position().x0
        cond=MODES[c.meta['condition']];mu='0.35' if c.meta['condition']=='DRY' else '0.10'
        fig.text(x,.831,f'{cond}　μ = {mu}　·　{c.name}',va='bottom',fontsize=10.4,color=INK,weight='bold')
        state='达到目标' if c.complete else '数值停止'
        fig.text(x,.804,f'已审 {len(c.depth)} 态　{c.depth[-1]:.8g} / {c.target:g} mm　{state}',fontsize=9.3,color=MUTED)
        ax=axes[0,col]
        frame(ax,c.target,fy_limits)
        unreached(ax,c)
        force_line(ax,c,BLUE if c.meta['condition']=='DRY' else ORANGE,factor=factor)
        ax.set_ylabel('Fy（µN）' if factor!=1 else 'Fy（N）')
        for i,band in enumerate(BANDS,start=1):
            ax=axes[i,col];samples=c.bands[band]
            frame(ax,c.target,band_limits[band],xlabel=i==len(BANDS))
            unreached(ax,c)
            plot_sa(ax,c,band)
            unique=sum(o.status=='unique' for o in samples)
            ambiguous=sum(o.status=='ambiguous' for o in samples)
            nonempty=sum(bool(o.intervals) for o in samples)
            multiple=sum(len(o.intervals)>1 for o in samples)
            ax.set_title(f'{BAND_NAMES[band]} {GAPS[band]*1000:g} µm',loc='left',color=TEAL if i==1 else MUTED,fontsize=9.5,pad=3)
            ax.set_title(f'极点唯一 / 并列 {unique} / {ambiguous}　圆鼻非空 / 多支 {nonempty} / {multiple}',
                         loc='right',color=MUTED,fontsize=7.4,pad=3)
            ax.set_ylabel('SA（µm）',fontsize=9.5)
            if not (unique or ambiguous or nonempty):
                ax.grid(False)
                ax.text(c.depth[-1]/2,.0,'带内无地址',ha='center',va='center',color=MUTED,fontsize=8.4,
                        bbox=dict(facecolor='white',edgecolor='none',pad=1))
                if band_limits[band]==(-1.,1.):ax.set_yticks([])
    icons=[Line2D([],[],marker='|',color=TEAL,ls='none',ms=10,mew=2,label='圆鼻区间（逐深度）'),
           Line2D([],[],marker='o',color=INK,ls='none',ms=3.4,label='唯一极点'),
           Line2D([],[],marker='x',color=RED,ls='none',ms=4.6,label='并列极点的全部候选')]
    fig.legend(handles=icons,loc='lower left',bbox_to_anchor=(.081,.056),ncol=3,frameon=False,
               fontsize=8.5,handlelength=1,columnspacing=1.6)
    footer(fig,'SA = S − S0，沿原材料表面有符号计量。受审深度若无标记，表示带内未检出。灰底超出已审深度。',page)
    return fig


def table_bytes(fieldnames, items):
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=fieldnames,lineterminator='\n',extrasaction='ignore')
    writer.writeheader()
    writer.writerows(items)
    return f.getvalue().encode('utf-8')


def export_data(source, curves, groups, out, cutoff, source_sha):
    fields=['case_id','group','source','angle_deg','condition','Gv_over_Ginf','alpha_eq','radius_um','surface_um',
            'drop_s_mm','mirror_mesh','target_mm','solve','audit','export','audited','audited_mm','atlas_page']
    metadata=[dict(c.meta,atlas_page=p) for p,pair in enumerate(groups,4) for c in pair]
    files={'case_summary.csv':table_bytes(fields,metadata),
           'accepted_forces.csv':table_bytes(['case_id','depth_mm','Fy_N'],rows(source,'accepted_forces.csv')),
           'sa_observations.csv':source.read('sa_observations.csv')}
    new=[c for c in curves.values() if c.meta['source']=='stage2']
    n=sum(len(c.depth) for c in new)
    readme=f"""# Fy 与独立 SA 随刀具压入位移的变化

数据源为 {cutoff} 的阶段 2 自动收尾。{len(new)} 个新工况共 {n:,} 个独审态，另含阶段 1 的 6 条受审参考轨迹。来源归档 SHA-256 为 {source_sha}。

- accepted_forces.csv 中 depth_mm 为刀具竖直压入位移，Fy_N 为橡胶作用于整刀的有符号实验室水平力（求解器 reaction_x_n）。保留每个受审步及原始零点反力。
- sa_observations.csv 每个深度有 narrow / primary / wide 三行，观测带间隙依次为 0.125 / 0.5 / 1.25 µm。SA = S − S0，S 是当前接触位置在未变形试样表面的材料地址，S0 是初始下刀地址。表内地址单位为 mm，图中以 µm 显示。
- pole_offset_mm 只在唯一极点地址时有效。pole_candidates_mm 保留所有带内候选。nose_offset_intervals_mm 保存圆鼻足迹的全部闭区间。空数组表示带内未检出。观测带是几何位置的判定约定。
- case_summary.csv 列出工况、单案目标、审查与导出状态、已审深度和图册页码。灰底为未达到的深度。SA 按离散观测画点和独立竖段，不跨深度连接。Fy 以相邻受审节点作折线。
- 图册首页为 33° 同网格半径对照，第二页为角度与材料对照，第三页为索引，其余页覆盖全部工况和参考轨迹。
"""
    files['README.md']=readme.encode()
    files['sources.json']=(json.dumps(dict(snapshot_utc=cutoff,plotted_source_sha256=source_sha),indent=2)+'\n').encode()
    files['SHA256SUMS.txt']=''.join(f'{hashlib.sha256(buf).hexdigest()}  {name}\n' for name,buf in sorted(files.items())).encode()
    with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=7) as archive:
        for name,buf in sorted(files.items()):archive.writestr(name,buf)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--sha256',required=True,help='Expected checksum of the archived numerical release or plot data')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    digest=hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if digest!=args.sha256:raise ValueError('Input ZIP checksum mismatch')
    available={font.name for font in font_manager.fontManager.ttflist}
    family=next((name for name in ['Droid Sans Fallback','Microsoft YaHei','SimHei','Noto Sans CJK SC','Noto Sans CJK JP','PingFang SC']
                 if name in available),None)
    if not family:raise ValueError('A Chinese font is needed to render the axis labels')
    plt.rcParams.update({'font.family':['DejaVu Sans',family],'pdf.fonttype':42,'axes.unicode_minus':True,
                         'axes.labelcolor':INK,'text.color':INK,'path.simplify':False})
    dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    with ZipFile(args.archive) as source:
        curves=load_curves(source)
        groups=matched_groups(curves)
        provenance=json.loads(source.read('sources.json'))
        date=provenance['snapshot_utc'][:10].replace('-','')
        pdf_path=dest/f'{STEM}-vs-depth-{date}.pdf'
        tmp=pdf_path.with_suffix('.pdf.tmp')
        with PdfPages(tmp,metadata={'Title':'二维橡胶斜向压入 · Fy 与 SA 随压入位移的变化',
                                    'Subject':'Audited force and independent material-address observations'}) as pdf:
            fig=front(curves)
            fig.savefig(dest/f'{STEM}-overview-{date}.png',dpi=160)
            pdf.savefig(fig);plt.close(fig)
            for fig in (force_overview(curves),contents(groups)):
                pdf.savefig(fig);plt.close(fig)
            for page,pair in enumerate(groups,4):
                fig=case_page(pair,page)
                pdf.savefig(fig);plt.close(fig)
        tmp.replace(pdf_path)
        dataset=dest/f'{STEM}-plot-data-{date}.zip'
        if args.archive.resolve()!=dataset.resolve():
            export_data(source,curves,groups,dataset,provenance['snapshot_utc'],provenance.get('plotted_source_sha256',digest))
        print(f'{len(curves)} cases; {sum(len(c.depth) for c in curves.values())} audited force states; {3+len(groups)} PDF pages')


if __name__=='__main__':
    main()
