"""Build the Chinese force–contact–local-field atlas and its portable evidence archive."""
import argparse
import csv
import hashlib
import json
import math
import textwrap
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from tools.summarize_intact_drivers import groups, read_csv

BASE = 'intact-stage2-contact-drivers-20261211'
NAVY, BLUE, ORANGE, TEAL, RED, MUTED = '#182f40','#205b93','#b04d18','#008274','#ab344a','#415968'
PALETTE = [BLUE,ORANGE,TEAL,'#854ba1']
SHEET = (11.7,8.27)
EVENT_PAIRS = [('S2_A33_DRY_V1','S2_A33_LUB_V1'),('A33_DRY_1500','A33_LUB_1500')]
CORE_GROUPS = [
    ('33°　模量比 1，R20，h5',*EVENT_PAIRS[0]),('33°　参考比 8.857，R20，h5',*EVENT_PAIRS[1]),
    *[(f'33°　模量比 1，R{r}，h1.25',f'S2_A33_DRY_V1_R{r}_H125',f'S2_A33_LUB_V1_R{r}_H125') for r in (20,10,5)],
    ('57°　干态，R20，h5','S2_A57_DRY_V05','S2_A57_DRY_V1','S2_A57_DRY_V2','A57_DRY_1500')]


def num(value, places=3):
    return '—' if value is None or value=='' else f'{float(value):.{places}f}'


def vec(rows,key,scale=1.):
    return np.array([float(r[key])*scale if r[key] not in ('',None) else np.nan for r in rows])


def read_data(root):
    summary=root/'summary'
    meta={r['case_id']:r for r in read_csv(summary/'case_manifest.csv')}
    data=dict(meta=meta, contact={}, work={}, peaks={}, regions={}, profiles={}, friction={}, nodes=defaultdict(list))
    for name in meta:
        folder=root/'cases'/name
        data['contact'][name]=read_csv(folder/'contact.csv')
        if not (folder/'work.csv').exists():
            continue
        for key,file in [('work','work.csv'),('peaks','peaks.csv'),('regions','regions.csv'),
                         ('profiles','surface.csv.gz'),('friction','friction.csv')]:
            data[key][name]=read_csv(folder/file)
        if len(data['friction'][name])!=len(data['work'][name]):
            raise ValueError('Incomplete native tangential replay '+name)
        for a,b in zip(data['friction'][name],data['work'][name],strict=True):
            if a['checkpoint_sha256']!=b['checkpoint_sha256']:
                raise ValueError('Tangent and material replay have different histories')
    for row in read_csv(summary/'field_nodes.csv'):
        data['nodes'][row['case_id']].append(row)
    data['slopes']={r['case_id']:r for r in read_csv(summary/'force_slopes.csv')}
    data['paired']=defaultdict(list)
    for r in read_csv(summary/'paired_forces.csv.gz'):
        data['paired'][r['dry_case'],r['wet_case']].append(r)
    for key,file in [('cover','footprint_coverage.csv'),('effects','curvature_effects.csv'),('events','event_comparison.csv')]:
        data[key]=read_csv(summary/file)
    return data


def frame(title,sub):
    fig=plt.figure(figsize=SHEET,facecolor='white')
    fig.text(.06,.951,title,fontsize=17,weight='bold',color=NAVY,va='top')
    fig.text(.06,.900,sub,fontsize=9.4,color=MUTED,va='top')
    return fig


def chartgrid(title,sub,rows,cols):
    fig=frame(title,sub)
    axes=fig.subplots(rows,cols,squeeze=False)
    fig.subplots_adjust(left=.087,right=.958,bottom=.112,top=.795,wspace=.34,hspace=.56)
    return fig,axes


def axes_style(ax,title,yunit,xlabel='压入位移 d（mm）'):
    ax.set_title(title,loc='left',fontsize=10.2,color=NAVY)
    ax.set_xlabel(xlabel,fontsize=8.4)
    ax.set_ylabel(yunit,fontsize=8.4)
    ax.grid(axis='y',lw=.45,color='#cdd9e1')
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8,length=3)


def table_at(fig,box,headers,rows,widths=None,fontsize=8.1):
    ax=fig.add_axes(box)
    ax.axis('off')
    t=ax.table(cellText=rows,colLabels=headers,colWidths=widths,cellLoc='left',colLoc='left',bbox=[0,0,1,1])
    t.auto_set_font_size(False)
    t.set_fontsize(fontsize)
    for (i,j),c in t.get_celld().items():
        c.set_edgecolor('white')
        c.set_linewidth(.6)
        c.set_facecolor('#dbe8ee' if i==0 else 'white' if i%2 else '#eff4f5')
        c.set_text_props(color=NAVY,weight='bold' if i==0 else 'normal')
        c.PAD=.04


class Atlas:
    def __init__(self,pdf):
        self.pdf=pdf
        self.pages=[]

    def save(self,fig,label,note=''):
        self.pages.append(label)
        fig.text(.06,.028,note,ha='left',fontsize=8.0,color=MUTED)
        fig.text(.955,.028,str(len(self.pages)),ha='right',fontsize=8.5,color=MUTED)
        self.pdf.savefig(fig,dpi=135)
        plt.close(fig)

    def tables(self,title,sub,headers,records,widths=None,note='',size=8.2,per=16):
        for start in range(0,len(records),per):
            part=records[start:start+per]
            title2=title+('　'+str(start//per+1)+' / '+str(math.ceil(len(records)/per)) if len(records)>per else '')
            fig=frame(title2,sub)
            height=min(.735,.047*(len(part)+1))
            table_at(fig,[.055,.833-height,.89,height],headers,part,widths,size)
            self.save(fig,title2,note)


def range_text(values,places=2,factor=1.):
    v=np.asarray([float(x)*factor for x in values],dtype=float)
    return '—' if not len(v) else num(v.min(),places)+'–'+num(v.max(),places)


def observation_stats(d):
    scope=[r for r in d['cover'] if d['meta'][r['case_id']]['source']=='stage2']
    return {k:sum(int(r[k]) for r in scope) for k in ('states','force_center_states','direct_unique_pole_states',
                'multiple_pole_states','wide_unique_pole_states','multiple_nodal_components')}


def outcome_text(d):
    metrics=[('surface_all_lambda_s','表层最大 λs'),('surface_all_sigma1_MPa','表层最大 σ1'),
             ('pole_projection_2R_W_mean_MPa','随极点 2R 平均 W'),('pole_projection_5R_W_mean_MPa','随极点 5R 平均 W')]
    findings=[]
    for dry,wet in EVENT_PAIRS:
        label='1' if dry.startswith('S2') else '8.857'
        rows=[r for r in d['events'] if r['dry_case']==dry]
        results=[name+' '+range_text((r['signed_relative_wet_minus_dry'] for r in rows if r['quantity']==k),1,100)+'%' for k,name in metrics]
        findings.append('Gv/G∞ = '+label+'，'+'，'.join(results)+'。')
    return findings


def curvature_plot(d):
    fig,axes=chartgrid('模量比与两段割线的凹凸性','每个点均有实际的 0、0.25、0.70 mm 受审态。横轴为离散试验档位。虚线 rₖ = 1 表示两窗割线相等。',2,2)
    specs=[(0,7,False,'0° 原下刀地址'),(0,15,True,'0° 居中镜像'),(33,7,False,'33°'),(57,7,False,'57°')]
    ratios=[0,.5,1,2,.9424/.1064]
    for ax,(angle,drop,mirror,title) in zip(axes.flat,specs):
        for mode,color in [('DRY',BLUE),('LUB',ORANGE)]:
            yy=[]
            for ratio in ratios:
                items=[r for r in d['slopes'].values() if int(r['angle_deg'])==angle and float(r['drop_s_mm'])==drop
                    and r['mirror_mesh']==str(mirror) and r['condition']==mode and float(r['radius_um'])==20
                    and float(r['surface_um'])==5 and float(r['alpha_eq'])==2 and np.isclose(float(r['Gv_over_Ginf']),ratio)]
                yy.append(float(items[0]['rk']) if items and items[0]['rk'] else np.nan)
            if np.isfinite(yy).any():
                ax.plot(range(5),yy,'o-' if mode=='DRY' else 's--',color=color,lw=1.4,ms=4,label='干态' if mode=='DRY' else '润滑')
        ax.axhline(1,color='#687a87',lw=.8,ls=':')
        ax.set_xticks(range(5),['0','0.5','1','2','8.857'])
        axes_style(ax,title,'rₖ','Gv/G∞')
        ax.legend(frameon=False,fontsize=8)
    return fig


def ogden_plot(d):
    fig,axes=chartgrid('Ogden 平衡支指数和割线变化','R20、h5、Gv/G∞ = 1。各列的唯一改动是 α∞ 从 2 改为 4，Maxwell 支指数仍为 2。',2,3)
    for col,(name,label) in enumerate([('S2_A33_DRY_V1','33° 干态'),('S2_A33_LUB_V1','33° 润滑'),('S2_A57_DRY_V1','57° 干态')]):
        for j,case in enumerate((name,name+'_OG4')):
            curves=d['contact'][case]
            ratio=d['slopes'][case]['rk']
            ax=axes[0,col]
            ax.plot(vec(curves,'depth_mm'),vec(curves,'Fz_N'),color=PALETTE[j],ls='-' if j==0 else '--',label='α∞ = '+str((2,4)[j]))
            ax.plot(float(curves[-1]['depth_mm']),float(curves[-1]['Fz_N']),marker='o' if d['meta'][case]['solve']=='completed' else 'x',color=PALETTE[j],mfc='white',ms=4)
            if ratio:
                axes[1,col].bar(j,float(ratio),color=PALETTE[j],width=.48)
                axes[1,col].text(j,float(ratio)+.035,num(ratio,4),ha='center',fontsize=8)
            else:
                axes[1,col].text(j,.45,'未到 0.70 mm',ha='center',fontsize=8,color=MUTED)
        axes_style(axes[0,col],label,'Fz（N）')
        axes[0,col].legend(frameon=False,fontsize=8)
        axes_style(axes[1,col],'两窗割线比','rk','平衡支 α∞')
        axes[1,col].set(xticks=[0,1],xticklabels=['2','4'],xlim=(-.55,1.55),ylim=(0,1.85))
        axes[1,col].axhline(1,color=MUTED,ls=':',lw=.8)
    return fig


def desc(m):
    return f"{m['angle_deg']}°　R{float(m['radius_um']):g}　h{float(m['surface_um']):g} µm　Gv/G∞ = {float(m['Gv_over_Ginf']):.4g}　α∞ = {float(m['alpha_eq']):g}　S0 = {float(m['drop_s_mm']):g} mm"+('　镜像网格' if m['mirror_mesh']=='True' else '')


def case_plot(a,d,g):
    ids=list(g.values())
    m=d['meta'][ids[0]]
    fig,axes=chartgrid('整刀竖直力、干湿差与受力足迹',desc(m),2,3)
    ax=axes[0,0]
    for mode,color in [('DRY',BLUE),('LUB',ORANGE)]:
        if mode not in g:
            continue
        records=d['contact'][g[mode]]
        x,y=vec(records,'depth_mm'),vec(records,'Fz_N')
        ax.plot(x,y,color=color,ls='-' if mode=='DRY' else '--',label='干态' if mode=='DRY' else '润滑')
        ax.plot(x[-1],y[-1],'o' if d['meta'][g[mode]]['solve']=='completed' else 'x',ms=4,color=color,mfc='white')
    axes_style(ax,'整刀力','Fz（N）')
    ax.legend(frameon=False,fontsize=8)
    pairs=d['paired'].get((g.get('DRY'),g.get('LUB')),[])
    for ax,key in zip(axes[0,1:],('delta_Fz_N','delta_Fy_N')):
        if pairs:
            ax.plot(vec(pairs,'depth_mm'),vec(pairs,key),color=TEAL)
            ax.axhline(0,color=MUTED,ls=':',lw=.7)
        else:
            ax.text(.5,.5,'无同配置干湿配对',transform=ax.transAxes,ha='center',color=MUTED,fontsize=9)
        axes_style(ax,'干态减润滑',('ΔFz' if 'Fz' in key else 'ΔFy')+'（N）')
    for col,mode in enumerate(('DRY','LUB')):
        ax=axes[1,col]
        axes_style(ax,('干态' if mode=='DRY' else '润滑')+'圆鼻材料地址','SA（µm）')
        if mode not in g:
            ax.text(.5,.5,'无此轨迹',transform=ax.transAxes,ha='center',color=MUTED)
            continue
        rows=d['contact'][g[mode]]
        x=vec(rows,'depth_mm')
        intervals=[((z,lo*1000),(z,hi*1000)) for z,r in zip(x,rows) for lo,hi in json.loads(r['wide_nose_intervals_mm'])]
        if intervals:
            ax.add_collection(LineCollection(intervals,colors='#91adae',linewidths=1,rasterized=True))
        ax.plot(x,vec(rows,'SA_contact_mm',1000),color=BLUE,lw=1.0)
        ax.scatter(x,vec(rows,'wide_pole_mm',1000),color=ORANGE,s=2.5,rasterized=True)
        amb=[(z,v*1000) for z,r in zip(x,rows) if len(cs:=json.loads(r['wide_candidates_mm']))>1 for v in cs]
        pol=[(z,v*1000) for z,r in zip(x,rows) for v in json.loads(r['pole_contact_candidates_mm'])]
        if amb: ax.scatter(*zip(*amb),marker='x',c=ORANGE,s=6,lw=.5,rasterized=True)
        if pol: ax.scatter(*zip(*pol),color=NAVY,s=3,rasterized=True)
        ax.autoscale_view()
        ax=axes[1,2]
        color=BLUE if mode=='DRY' else ORANGE
        ax.plot(x,vec(rows,'nose_width_mm',1000),color=color,lw=1.1)
        width=[sum(hi-lo for lo,hi in json.loads(r['wide_nose_intervals_mm']))*1000 for r in rows]
        ax.plot(x,width,color=color,ls='--',lw=.9)
    axes_style(axes[1,2],'圆鼻足迹的参考宽度','宽度（µm）')
    fig.text(.075,.837,'　 /　'.join(ids),fontsize=9,color=MUTED)
    a.save(fig,'足迹　'+' / '.join(ids),'蓝线为载荷中心，深色点为直接受载极点，橙点或叉为宽带极点候选，灰竖段为宽带圆鼻区间。右图实线为受载节点宽，虚线为 1.25 µm 几何区间总宽。')


def field_group_label(d,ids,name):
    if len(ids)>2:
        return '比 '+num(d['meta'][name]['Gv_over_Ginf'],3).rstrip('0').rstrip('.')
    return '干态' if d['meta'][name]['condition']=='DRY' else '润滑'


def surface_plot(a,d,title,ids,event=False):
    depths=[.25,.5,.7] if not event else [.72,.7675]
    fig,axes=chartgrid('表层拉伸、主应力与压力　'+title,
        '横轴为原上表面材料地址。每段取变形后表面边与其唯一相邻 P1 单元，显示下刀点附近 ±0.45 mm。CSV 覆盖整条 30 mm 上表面。',3,len(depths))
    for col,anchor in enumerate(depths):
        for j,name in enumerate(ids):
            mode=d['meta'][name]['condition']
            if event and ((col==0) != (mode=='LUB')):
                continue
            wanted=[anchor,round(anchor+.0025,8)] if event else [anchor]
            for k,depth in enumerate(wanted):
                rr=[r for r in d['profiles'][name] if abs(float(r['depth_mm'])-depth)<1e-9
                    and float(r['S_b_minus_S0_mm'])>=-.45 and float(r['S_a_minus_S0_mm'])<=.45]
                if not rr: continue
                x=np.column_stack((vec(rr,'S_a_minus_S0_mm'),vec(rr,'S_b_minus_S0_mm'))).ravel()
                label=('d = '+num(depth,4)) if event else field_group_label(d,ids,name)
                for i,(key,unit) in enumerate([('lambda_s','λs'),('sigma1_MPa','σ1（MPa）'),('p_MPa','p（MPa）')]):
                    ax=axes[i,col]
                    ax.plot(x,np.repeat(vec(rr,key),2),color=PALETTE[j],ls='--' if (k if event else j%2) else '-',lw=1.0,label=label)
                    ax.set_xlim(-.45,.45)
        for i,unit in enumerate(('λs','σ1（MPa）','p（MPa）')):
            axes_style(axes[i,col],(f'd = {anchor:g} mm' if not event else ('润滑起裂两侧' if col==0 else '干态起裂两侧')) if i==0 else '',
                       unit,'S − S0（mm）')
        axes[0,col].legend(frameon=False,fontsize=7)
    a.save(fig,('事件表层　' if event else '表层剖面　')+title,'σ1 取三维 Cauchy 应力的最大主值，p = −tr(σ)/3，压缩为正。局部峰的平顶来自 P1 单元内常场。')


def energy_plot(a,d,title,ids):
    fig,axes=chartgrid('能量分配、局部密度和摩擦相对速度　'+title,
        '宏观能量自净空准备起累计。局部密度用参考体积平均，实线取随极点投影的半圆，细虚线取固定初始下刀材料邻域。',3,3)
    keys=[('W_ext_Nmm','外功 Wext','N·mm'),('U_el_Nmm','储能 Uel','N·mm'),('D_vis_Nmm','粘弹耗散 Dvis','N·mm'),
          ('W_fric_Nmm','全域摩擦耗散 Wfric','N·mm'),('2_mean','2R 平均 W','MPa'),('5_mean','5R 平均 W','MPa'),
          ('2_max','2R 最大 W','MPa'),('5_max','5R 最大 W','MPa'),('speed','圆鼻法向载荷加权 |vt|','mm/s')]
    for j,name in enumerate(ids):
        color=PALETTE[j]
        label=field_group_label(d,ids,name)
        for ax,(key,title2,unit) in zip(axes.flat,keys):
            if key=='speed':
                rr=d['friction'][name]
                ax.plot(vec(rr,'depth_mm'),vec(rr,'nose_fn_weighted_abs_vt_mm_s'),color=color,lw=1.,label=label)
            elif key[0] in '25':
                m,kind=key.split('_')
                for center in ('fixed','pole_projection'):
                    rr=[r for r in d['regions'][name] if r['center']==center and r['multiple_R']==m]
                    for branch in sorted({r['projection_branch'] for r in rr}):
                        ss=[r for r in rr if r['projection_branch']==branch]
                        ax.plot(vec(ss,'depth_mm'),vec(ss,'W_'+kind+'_MPa'),color=color,ls='--' if center=='fixed' else '-',
                                lw=.65 if center=='fixed' else 1.15)
            else:
                rr=d['work'][name]
                ax.plot(vec(rr,'depth_mm'),vec(rr,key),color=color,lw=1.1,label=label)
            axes_style(ax,title2,unit)
    axes[0,0].legend(frameon=False,fontsize=7)
    a.save(fig,'能量　'+title,'Wfric 包含原生试样内部／自接触项，CSV 另列整刀贡献。速度使用原生切向基和真实 Δt。平滑速度 0.0004 mm/s。')


def sval(row,key):
    intervals=json.loads(row[key])
    if not intervals:
        return '—'
    if len(intervals)>1:
        return str(len(intervals))+' 段'
    lo,hi=intervals[0]
    return f'{1000*lo:.1f}…{1000*hi:.1f}'


def key_pages(a,d,name):
    rows=sorted(d['nodes'][name],key=lambda r:float(r['depth_mm']))
    fig=frame('关键深度的局部场　'+name,desc(d['meta'][name])+'　｜　S 峰区单位为 µm，均相对初始下刀地址。')
    r1=[];r2=[];r3=[];r4=[]
    for r in rows:
        z=num(r['depth_mm'],4)
        r1.append([z,num(r['surface_all_lambda_s']),sval(r,'surface_all_lambda_s_S_mm'),num(r['surface_all_sigma1_MPa']),
            sval(r,'surface_all_sigma1_MPa_S_mm'),num(r['surface_all_p_MPa']),sval(r,'surface_all_p_MPa_S_mm')])
        seq=[z]
        for k in ('lambda_s','sigma1_MPa','p_MPa'):
            lv,rv=[float(r['surface_'+side+'_'+k]) for side in ('left','right')]
            seq.extend([num(lv)+' / '+num(rv),num((rv-lv)/(abs(rv)+abs(lv))) if abs(rv)+abs(lv) else '—'])
        r2.append(seq)
        r3.append([z,*[num(r[k],5) for k in ('dW_ext_Nmm','W_ext_Nmm','W_fric_Nmm','W_fric_tool_Nmm','U_el_Nmm','D_vis_Nmm','barrier_Nmm','work_defect_Nmm')]])
        r4.append([z,num(float(r['pole_projection_2R_center_S_minus_S0_mm'])*1000,1),
                   *[num(r[f'{center}_{m}R_{kind}_MPa'],4) for center in ('pole_projection','fixed') for m in (2,5) for kind in ('W_mean','W_max')]])
    def box(yy): return [.055,yy,.89,.295]
    table_at(fig,box(.50),['d (mm)','λs,max','Sλ 峰区','σ1,max (MPa)','Sσ 峰区','pmax (MPa)','Sp 峰区'],r1,fontsize=8.5)
    fig.text(.06,.449,'按当前刀轴左右两侧分割表面边。A = (右峰 − 左峰) / (|右峰| + |左峰|)。',color=MUTED,fontsize=9)
    table_at(fig,box(.115),['d (mm)','λs 左 / 右','Aλ','σ1 左 / 右 (MPa)','Aσ','p 左 / 右 (MPa)','Ap'],r2,fontsize=8.3)
    a.save(fig,'局部峰　'+name,'峰位给出整段材料地址。若并列多段，完整候选见逐态表。两侧共享刀轴上的极限点。')
    fig=frame('关键深度的功与能量　'+name,'上表为原生功与能量，单位 N·mm。下表为参考体积密度，单位 MPa。随极点投影和初始固定材料邻域同时列出。')
    table_at(fig,box(.50),['d (mm)','ΔWext','Wext','Wfric','Wfric刀','Uel','Dvis','屏障能','功缺口'],r3,fontsize=8.3)
    fig.text(.06,.45,'Sc 为刀尖极点在变形表面的最近材料投影，单位 µm。R 取本案实际圆鼻半径。',color=MUTED,fontsize=9)
    table_at(fig,box(.115),['d (mm)','Sc−S0','投影2R均','投影2R峰','投影5R均','投影5R峰','固定2R均','固定2R峰','固定5R均','固定5R峰'],r4,fontsize=8.1)
    a.save(fig,'局部能量　'+name,'功缺口 = Wext − Uel − Wfric − Dvis − 屏障能。CSV 还给出平衡支、松弛支储能及峰值单元编号。')


def unique_nodes(d,name):
    return {round(float(row['depth_mm']),10):row for row in d['nodes'][name]}


def event_tables(d):
    out=[]
    for dry,wet in EVENT_PAIRS:
        for name,request in ((dry,'dry_event'),(wet,'lub_event')):
            speed={r['index']:r for r in d['friction'][name]}
            for r in d['nodes'][name]:
                if r['request']!=request: continue
                f=speed[r['index']]
                out.append([num(d['meta'][name]['Gv_over_Ginf'],3),('干' if name==dry else '润滑'),num(r['depth_mm'],4),
                    num(r['Fz_N']),num(r['surface_all_lambda_s']),num(r['surface_all_sigma1_MPa']),
                    num(r['pole_projection_2R_W_mean_MPa']),num(r['pole_projection_5R_W_mean_MPa']),
                    num(float(f['nose_fn_weighted_abs_vt_mm_s'])*1000,2),num(float(f['nose_fn_fraction_above_epsilon'])*100,1)])
    return out


def mesh_rows(d):
    rows=[]
    for mode in ('DRY','LUB'):
        coarse='S2_A33_'+mode+'_V1'
        fine=coarse+'_R20_H125'
        a,b=unique_nodes(d,coarse),unique_nodes(d,fine)
        for depth in (.25,.5,.7):
            for key in ('Fz_N','Fy_N','surface_all_lambda_s','surface_all_sigma1_MPa','surface_all_p_MPa',
                        'pole_projection_2R_W_mean_MPa','pole_projection_5R_W_mean_MPa'):
                x,y=float(a[depth][key]),float(b[depth][key])
                rows.append(dict(condition=mode,coarse_case=coarse,fine_case=fine,depth_mm=depth,quantity=key,
                    h5_value=x,h125_value=y,fine_minus_coarse=y-x,coarse_checkpoint_sha256=a[depth]['checkpoint_sha256'],
                    fine_checkpoint_sha256=b[depth]['checkpoint_sha256']))
    return rows


def ratio_table(d):
    angles=[(0,7,False),(0,15,True),(33,7,False),(57,7,False)]
    records=[]
    for ratio in (0,.5,1,2,.9424/.1064):
        row=[num(ratio,3).rstrip('0').rstrip('.') or '0']
        for angle,drop,mirror in angles:
            cells=[]
            for mode in ('DRY','LUB'):
                matched=[r for r in d['slopes'].values() if int(r['angle_deg'])==angle and float(r['drop_s_mm'])==drop
                         and r['mirror_mesh']==str(mirror) and r['condition']==mode and float(r['radius_um'])==20
                         and float(r['surface_um'])==5 and float(r['alpha_eq'])==2 and np.isclose(float(r['Gv_over_Ginf']),ratio)]
                cells.append(num(matched[0]['rk'],4) if matched else '—')
            row.append(' / '.join(cells))
        records.append(row)
    return records


def mdtable(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def methods():
    return [
        ('力及割线','Fz、Fy 为橡胶对整刀的竖直与水平反力。k1 = [Fz(0.25) − Fz(0)] / 0.25，k2 = [Fz(0.70) − Fz(0.25)] / 0.45，单位 N/mm。实际零深度准备反力保留。rk = k2/k1，超过 1 表示后窗较陡，低于 1 表示后窗较缓。干湿差取干减湿，仅比较完全相同的几何、表层网格、材料、下刀地址及共同接受深度。'),
        ('正载荷接触足迹','逐个回放当前端点的 IPC EV/VV 屏障项。令 n 从试样指向刀具，fn 为刀具端负势能梯度沿 n 的投影。全部有符号项重组整刀法向反力，fn > 0 的刀具–上表面项用于定义承载足迹。单元边接触地址按真实投影的形函数分配。圆鼻载荷中心 SA_contact = Σfn(Si − S0)/Σfn，整刀另列。该中心可以位于两个受载区之间。真正落在几何极点的作用项另存所有材料地址，唯一时才给标量。'),
        ('宽度和几何对照','每个有正贡献的上表面节点占其左右相邻边各半段的参考长度，合并相接覆盖段后求总宽。CSV 同时给出加载见证点最外跨度、各连通段、分段载荷与中心。单节点也有网格相关的分摊宽度，不能据此确定连续压力的零点。独立 1.25 µm 带保留所有极点候选及圆鼻区间。全部 SA 均在未变形材料坐标中有符号计量。'),
        ('表面应力和侧别','P1 上表面边的 λs = 当前边长 / 参考边长。σ1 为三维 Cauchy 张量的最大特征值，另存面内最大主应力与平面应变产生的面外正应力。p = −tr(σ)/3，压缩为正。使用边内相邻唯一单元的场，保留整段峰位和全部并列区间。左右按变形后实验室刀轴分割，每个跨轴单元边在刀轴处分段。A = (右峰 − 左峰)/(|右峰|+|左峰|)。'),
        ('刀尖邻域及能量','取几何极点到变形上表面的所有最近投影，将其映回原材料表面。以这些地址为中心在参考试样内取 2R、5R 半圆，另取固定初始下刀地址为对照。逐单元求三角形与圆盘的面积交，面积和核对 πr²/2。W 为单位参考体积的平衡支、Maxwell 支及体积储能之和。均值按真实相交参考面积加权，最大值取有正相交面积的单元。圆心是场采样位置，极点接触资格另列。'),
        ('功与摩擦','Wext 从净空起按实际竖直增量与端点力梯形积分。Wfric 为原生摩擦梯度对真实相对增量做功的累积，另列仅刀具贡献。Dvis 用原模型后向 Euler 端点耗散率乘真实 Δt。保留屏障能和能量缺口。|vt| 从原生摩擦切向基和已接受两端的相对运动重建，载荷取正法向项。超过 0.4 µm/s 为达到摩擦平滑速度分界，不能单独解释为宏观起滑或断裂。'),
        ('审查和统计','每个状态绑定 case_id、检查点 SHA-256、接受记录 SHA-256、结果及审查 SHA-256。原自由力整体 L2 准备门为 10⁻⁶ N，正深度门为 10⁻⁴ N。沿用正 J、连续路径、摩擦与 Maxwell 历史独审。局部本构按真实 Δt 从上一步内变量回放，并逐项核对已存内变量。指定剖面以全域固定内变量积分交叉核对总储能。')]


def brief(d,root):
    stat=observation_stats(d)
    lines=['# 二维无断裂斜向压入　竖直力、承载足迹和局部断裂驱动量','',
        '2026-12-11。受审构型来自评审提交 ac00bc0。47 个阶段 2 工况中 42 案达到各自目标、5 案提前数值停止，共 14,615 个已审状态。另有 6 条同设计引用的阶段 1 历史。14 条核心轨迹在指定深度窗内共回放 '+f"{sum(len(x) for x in d['work'].values()):,}"+' 个状态。当前任务仅使用已存结果和检查点。','','## 整刀力和凹凸性','',
        mdtable(['Gv/G∞','0° 原地址 干 / 湿','0° 居中镜像 干 / 湿','33° 干 / 湿','57° 干 / 湿'],ratio_table(d)),'',
        '表中是 R20、h = 5 µm、α∞ = 2 的 rk。33° 干、湿由参考比降至 1 后，均从后窗较缓转为较陡。比例 1 的 33° 改为 α∞ = 4 时，干态由 1.1143 升至 1.1746，润滑由 1.2672 升至 1.4609，两案均已在 1 以上。57° 干态 α∞ = 4 只到 0.225 mm。0° 对中与 57° 的单侧覆盖须按具体网格比较。','',
        '33° 在同一 0.70 mm，参考比干 / 湿 Fz 为 11.610 / 11.279 N，比例 1 为 3.585 / 3.488 N。0.25–0.70 mm 共同名义节点的干湿差均方根由 0.4624 降为 0.1354 N，相对于干湿均值的均方根为 5.55% 和 5.65%。比例变化同时改变了宏观力级。','',
        '## 基于 IPC 正法向力的承载足迹','',
        f"47 个新工况中，圆鼻载荷中心在 {stat['force_center_states']:,}/{stat['states']:,} 个状态存在，直接受载且唯一的几何极点有 {stat['direct_unique_pole_states']:,} 个，1.25 µm 几何带的唯一极点有 {stat['wide_unique_pole_states']:,} 个。{stat['multiple_nodal_components']:,} 个状态的受载节点宽度由多个区间构成。最大整刀法向力分量重组误差为 {max(float(r['normal_closure_max_N']) for r in d['cover'] if d['meta'][r['case_id']]['source']=='stage2'):.3g} N。已审状态中 0.5 µm 主带的唯一极点原为 515 个。",'',
        '以下为 33°、Gv/G∞ = 1、共用 h = 1.25 µm 的 0.700 mm 终点。全部地址和分摊宽度以 µm 表示。','']
    rr=[]
    for radius in (20,10,5):
        for mode in ('DRY','LUB'):
            c=d['contact'][f'S2_A33_{mode}_V1_R{radius}_H125'][-1]
            cv=lambda k:num(float(c[k])*1000,2) if c[k] else '—'
            rr.append([radius,'干' if mode=='DRY' else '润滑',cv('SA_contact_mm'),cv('nose_width_mm'),cv('SA_pole_contact_mm'),cv('wide_pole_mm')])
    lines.extend([mdtable(['R (µm)','条件','载荷中心','受载节点宽','直接极点','宽带唯一极点'],rr),'',
        '## 33° 实测起裂深度的检验','',
        '润滑 0.7205 mm 由实际节点 0.7200、0.7225 mm 夹住，干态 0.7690 mm 由 0.7675、0.7700 mm 夹住。表中每行都是一个完整受审态。相邻端点的数值范围只描述这两个样本，区间内的真实极值未知。半径组只覆盖到 0.700 mm。','',
        mdtable(['Gv/G∞','条件','d (mm)','Fz (N)','λs,max','σ1,max (MPa)','2R 平均 W (MPa)','5R 平均 W (MPa)','|vt| (µm/s)'.replace('|',''),'超平滑分界载荷 (%)'],event_tables(d)),'',
        '以干湿均值作分母的有符号差为 2(润滑 − 干态)/(|润滑| + |干态|)。下列范围遍历两个试验事件各自两侧节点的四种组合。','',*outcome_text(d),'',
        '润滑时两种材料比例均有更大的表面拉伸，最大主应力却更低。参考比的随极点 5R 平均储能在两个事件附近相近，缩小至 2R、降低模量比或改用固定材料邻域，差异均扩大。单一通用拉伸、主应力或能量阈值缺少跨尺度与跨材料支持。','',
        '在同一 0.700 mm，原生圆鼻载荷加权切向速度在参考比工况为干态 0.38、润滑 1.70 µm/s。比例 1 工况为干态 3.91、润滑 1.32 µm/s。较小摩擦系数提高实际切向相对速度的趋势依赖本构。','',
        '以两个干态事件相邻态分别给定候选水平，参考比的润滑轨迹首次达到相应 λs,max 的受审深度为 0.5650 和 0.5675 mm，比例 1 两者均为 0.4250 mm。随极点 5R 平均 W 在参考比的首次达到深度为 0.7925 和 0.8000 mm，在比例 1 为 0.8225 和 0.8250 mm。润滑实测起裂在 0.7205 mm。两种材料下，润滑在 0.90 mm 内均未达到干态的事件主应力水平。首次跨越只依据实际接受态。干态自检和前一节点亦见阈值表。','',
        '同一 33°、R20、比例 1 的 0.70 mm 节点给出了网格限制。表面间距由 5 降至 1.25 µm，干态 λs,max 从 3.292 变为 8.431，润滑从 5.675 变为 9.466。干态 σ1,max 从 3.006 变为 12.131 MPa，润滑从 0.952 变为 6.834 MPa。随极点 2R 平均储能的干 / 湿值从 0.3941 / 0.3575 变为 0.3815 / 0.4432 MPa，干湿排序随网格反转。','',
        '局部场来自无损伤的二维平面应变 P1 模型。场量的空间真误差、断裂韧度和材料失效阈值尚未独立标定。上述对照支持拉伸重分布，不能由此确认实际提前起裂的唯一原因。','',
        '## 观测、能量与追溯',''])
    for title,desc_ in methods():
        lines.extend(['**'+title+'**　'+desc_,''])
    qa=json.loads((root/'summary/field_crosscheck.json').read_text())
    lines.extend([f"独立复算覆盖 {qa['surface_checkpoint_count']} 个关键状态和 {qa['surface_edge_state_rows']:,} 个表面边观测。固定已接受的逆黏性度量，直接由三角形边求变形梯度并组装三维 Cauchy 应力，σ1 与原生本构回放的最大绝对差为 {qa['max_absolute_errors']['sigma1_MPa']:.3g} MPa。",''])
    lines.extend(['## 文件索引','',
        '- PDF 前部收录力、凹凸性、干湿差及每组承载足迹，后部收录表层剖面、局部能量、实测事件节点及 SHA-256 对照。','- summary/force_slopes.csv、state_forces.csv.gz、paired_forces.csv.gz、pair_coverage.csv、curvature_effects.csv 分别给出含来源哈希的割线、逐状态力、所有共同节点的干湿差、配对范围和单因素效应。','- cases/<case_id>/contact.csv 和 positive_stencils.csv.gz 给出逐状态受力中心、宽度、所有分支、真实极点、1.25 µm 几何观测以及每个正载荷项的节点、插值系数和作用力。','- 核心工况的 surface.csv.gz、peaks.csv、regions.csv、work.csv、friction.csv 和 requests.csv 给出原上表面逐边场、左右峰及峰位集合、半圆积分、功分流、原生摩擦速度与锚点资格。','- summary/field_nodes.csv、flank_asymmetry.csv.gz、paired_surface_peaks.csv.gz、event_comparison.csv、threshold_checks.csv 及 out_of_range.csv 提供关键节点、非对称度、同深度峰位差、起裂节点四种组合、候选阈值首次跨越和未覆盖事件。','- summary/case_manifest.csv 和逐行检查点 SHA-256 连接原始审查。SHA256SUMS.txt 核对包内文件。'])
    text='\n'.join(lines)+'\n'
    (root/(BASE+'-brief.md')).write_text(text,encoding='utf-8')


def render(d,root):
    stat=observation_stats(d)
    with PdfPages(root/(BASE+'.pdf'),metadata={'Title':'二维橡胶斜向压入的承载足迹与局部驱动量'}) as pdf:
        a=Atlas(pdf)
        fig=frame('无断裂橡胶斜向压入　受力足迹与局部场','阶段 2 受审结果　｜　0°、33°、57°　｜　刀具竖直速度 200 µm/s　｜　2026-12-11')
        fig.text(.07,.77,'47 个新工况　　14,615 个已审态　　14 条局部场轨迹',fontsize=18,color=BLUE)
        fig.text(.07,.675,'33° 的后段割线是否变陡，取决于松弛支与长期模量的比例。\n相同 5 µm 表层网格上，参考比的干湿 rk 均小于 1，模量比 1 的干湿 rk 均大于 1。',fontsize=12,color=NAVY,linespacing=1.7)
        fig.text(.07,.505,'全部新状态都有圆鼻正法向载荷。直接受载且唯一的几何极点覆盖 '+f"{stat['direct_unique_pole_states']:,}"+' 态。\n受力中心、几何极点和宽度是三个不同的可观测量，图册分别给出。',fontsize=12,color=NAVY,linespacing=1.7)
        fig.text(.07,.34,'33° 润滑侧在各自实测起裂深度附近有更大的表面拉伸、更低的最大主应力。\n参考模量比的 5R 平均储能较接近，结果随取样半径和本构比例改变。',fontsize=12,color=NAVY,linespacing=1.7)
        fig.text(.07,.18,'42 案达到各自目标，5 案画到实际停止处。6 条阶段 1 参考历史另列。\n两个实验起裂深度均以相邻已审节点夹取。实测比较与候选阈值试验不引入新断裂模型。',fontsize=10,color=MUTED,linespacing=1.65)
        a.save(fig,'结论与覆盖','末页按问题列出页码范围。')
        captions=methods()
        for j,part in enumerate([captions[:3],captions[3:]]):
            fig=frame('定义与核验　'+str(j+1),'材料坐标、真实载荷项及有限元回放的统计范围')
            for k,(heading,body) in enumerate(part):
                yy=.80-k*(.68/len(part))
                fig.text(.066,yy,heading,fontsize=12,color=TEAL,weight='bold')
                fig.text(.066,yy-.032,textwrap.fill(body,width=65),fontsize=9.3,va='top',color=NAVY,linespacing=1.55)
            a.save(fig,'定义与核验')
        fig=curvature_plot(d)
        fig.savefig(root/(BASE+'-curvature.png'),dpi=150)
        a.save(fig,'曲率比例','rk > 1 为后段较陡，rk < 1 为后段较缓。57° 润滑细网格另列，h5 的材料比较只使用相同网格。')
        a.save(ogden_plot(d),'平衡支指数图','空心圆表示本案目标，叉号表示实际数值停止位置。')
        a.tables('两段割线随模量比的变化','R20，h5，α∞ = 2。每格为干态 / 润滑的 rk。缺项包括无同网格配对或未覆盖割线端点。',
                 ['Gv/G∞','0° 原地址','0° 居中镜像','33°','57°'],ratio_table(d),size=11,per=14)
        og=[]
        for r in d['effects']:
            if r['factor']=='alpha_eq':
                og.append([r['case_id'],r['reference_case'],num(r['reference_rk'],4),num(r['rk'],4),num(r['delta_rk'],4)])
        a.tables('平衡支 Ogden 指数的独立对照','同一模量比 1、网格与摩擦设置。57° 干态的 α∞ = 4 工况止于 0.225 mm。',
                 ['α∞ = 4 工况','α∞ = 2 工况','α2 的 rk','α4 的 rk','变化'],og,[.28,.27,.15,.15,.15],size=10)
        slopes=[]
        for m in d['slopes'].values():
            slopes.append([m['case_id'],num(m['audited_mm'],5),m['rejected'],num(m['Fz_N_025']),num(m['Fz_N_050']),num(m['Fz_N_070']),
                           num(m['k1_N_per_mm']),num(m['k2_N_per_mm']),num(m['rk'],4)])
        a.tables('逐案竖直力与割线','范围为全部 47 案及 6 条参考历史。Fz 用 N，割线用 N/mm。数值停止后的深度留空。',
                 ['case_id','已审 mm','拒绝','Fz(.25)','Fz(.50)','Fz(.70)','k1','k2','rk'],slopes,[.28,.10,.065,.095,.095,.095,.09,.09,.09])
        pairs=groups(d['meta'])
        pair_rows=[]
        for i,g in enumerate(pairs,1):
            for z in (.25,.5,.7):
                hits=[next((r for r in d['contact'][g[m]] if abs(float(r['depth_mm'])-z)<1e-10),{}) if m in g else {} for m in ('DRY','LUB')]
                dd,ww=hits
                sub=lambda key:num(float(dd[key])-float(ww[key])) if dd and ww else '—'
                pair_rows.append([str(i),num(z,2),num(dd.get('Fz_N')),num(ww.get('Fz_N')),sub('Fz_N'),
                                  num(dd.get('Fy_N')),num(ww.get('Fy_N')),sub('Fy_N')])
        a.tables('配对索引','条件相同的干态与润滑并列。下表组号同时标识干湿差数值表。',
                 ['组号','干态 case_id','润滑 case_id'],[[i,g.get('DRY','—'),g.get('LUB','—')] for i,g in enumerate(pairs,1)],[.12,.44,.44])
        a.tables('共同深度的干湿反力','差值取干减湿，全部力的单位为 N。一个工况未到指定深度时仍保留另一侧的实际值。',
                 ['组号','d (mm)','干 Fz','湿 Fz','ΔFz','干 Fy','湿 Fy','ΔFy'],pair_rows,per=18)
        for g in pairs:
            case_plot(a,d,g)
        contact_nodes=[]
        for name,trace in d['contact'].items():
            for r in trace:
                z=round(float(r['depth_mm']),12)
                if z not in (.25,.5,.7) and r is not trace[-1]: continue
                def um(k):
                    return num(float(r[k])*1000,2) if r[k] else '—'
                geometric_width=1000*sum(hi-lo for lo,hi in json.loads(r['wide_nose_intervals_mm']))
                contact_nodes.append([name,num(z,6),um('SA_contact_mm'),um('nose_width_mm'),
                    r['nose_component_count'],um('SA_pole_contact_mm'),um('wide_pole_mm'),num(geometric_width,2)])
        a.tables('承载足迹的关键深度数值','地址和宽度均为 µm，主列为正法向圆鼻载荷中心。极点列仅在唯一时给标量，多候选集合保存在逐态表。',
                 ['case_id','d (mm)','受力中心','节点宽','分支数','直接极点','宽带极点','宽带区间宽'],contact_nodes,
                 [.25,.115,.11,.105,.08,.11,.11,.12],per=18)
        for title,*ids in CORE_GROUPS:
            surface_plot(a,d,title,ids)
            energy_plot(a,d,title,ids)
        for title,*ids in CORE_GROUPS[:2]:
            surface_plot(a,d,title,ids,event=True)
        grid=mesh_rows(d)
        grid_labels={'Fz_N':'Fz (N)','Fy_N':'Fy (N)','surface_all_lambda_s':'λs,max','surface_all_sigma1_MPa':'σ1,max (MPa)',
            'surface_all_p_MPa':'pmax (MPa)','pole_projection_2R_W_mean_MPa':'2R 平均 W (MPa)','pole_projection_5R_W_mean_MPa':'5R 平均 W (MPa)'}
        a.tables('相同材料与刀尖下的网格敏感性','33°、R20、Gv/G∞ = 1、d = 0.700 mm。两套独立历史中只有表面网格方案变化。局部峰和 2R 平均 W 的干湿排序须分别检查。',
            ['条件','量','h = 5 µm','h = 1.25 µm','细减粗'],[
            ['干' if r['condition']=='DRY' else '润滑',grid_labels[r['quantity']],num(r['h5_value'],4),num(r['h125_value'],4),num(r['fine_minus_coarse'],4)] for r in grid if r['depth_mm']==.7],
            [.13,.29,.20,.20,.18])
        headers=['Gv/G∞','条件','d (mm)','Fz (N)','λs,max','σ1 (MPa)','W 2R均','W 5R均','|vt| µm/s','超界 %']
        fig=frame('同一角度下的实测起裂深度邻点','33°，R20，h5。两个材料比例均列出全部实际邻点。W 为随极点投影的参考体积密度，单位 MPa。')
        table_at(fig,[.055,.43,.89,.37],headers,event_tables(d),fontsize=8.6)
        fig.text(.065,.325,'润滑 0.7205 mm 由 0.7200 / 0.7225 mm 夹取。干态 0.7690 mm 由 0.7675 / 0.7700 mm 夹取。',fontsize=10,color=NAVY)
        fig.text(.065,.237,'超界 % 是正法向载荷中原生切向速度达到 0.4 µm/s 的占比。\n半径对照到 0.700 mm，两处实测起裂深度均超出其受审范围。',fontsize=10,color=MUTED,linespacing=1.65)
        fig.savefig(root/(BASE+'-event.png'),dpi=150)
        a.save(fig,'起裂端点数值')
        event_labels={'surface_all_lambda_s':'整表面 λs,max','surface_all_sigma1_MPa':'整表面 σ1,max','near5R_all_lambda_s':'局部 5R λs,max',
            'near5R_all_sigma1_MPa':'局部 5R σ1,max','pole_projection_2R_W_mean_MPa':'随极点 2R 平均 W','pole_projection_5R_W_mean_MPa':'随极点 5R 平均 W',
            'fixed_2R_W_mean_MPa':'固定 2R 平均 W','fixed_5R_W_mean_MPa':'固定 5R 平均 W','W_fric_tool_Nmm':'累计刀面摩擦耗散','Fz_N':'整刀 Fz'}
        erows=[]
        for key,label in event_labels.items():
            row=[label]
            for dry,wet in EVENT_PAIRS:
                sel=[r for r in d['events'] if r['quantity']==key and r['dry_case']==dry]
                row.extend([range_text((r['dry_value'] for r in sel),3),range_text((r['wet_value'] for r in sel),3),
                            range_text((r['signed_relative_wet_minus_dry'] for r in sel),1,100)])
            erows.append(row)
        a.tables('各自起裂深度的四种夹取组合','同一材料比较两干态邻点与两润滑邻点。δ = 2(湿 − 干) / (|湿| + |干|)，以 % 表示。',
                 ['量','比1 干','比1 湿','比1 δ%','参考 干','参考 湿','参考 δ%'],erows,[.21,.13,.13,.12,.14,.14,.13])
        threshold=read_csv(root/'summary/threshold_checks.csv')
        first_rows=[]
        for row in threshold:
            if row['projection_rule']!='any_projection' or row['quantity'] not in event_labels:continue
            first_rows.append([num(d['meta'][row['dry_case']]['Gv_over_Ginf'],3),
                '干' if row['case_id']==row['dry_case'] else '湿',event_labels[row['quantity']],
                num(row['dry_source_depth_mm'],4),num(row['level'],4),num(row['previous_mm'],5),num(row['first_mm'],5)])
        a.tables('候选阈值的首次达到深度','水平来自干态起裂两侧各一态。前一列和首次列是实际接受深度。首次为空表示至 0.90 mm 仍未达到。',
                 ['Gv/G∞','轨迹','候选量','干源 d','参考水平','前一 d','首次 d'],first_rows,[.11,.08,.25,.13,.14,.14,.15])
        for pair in CORE_GROUPS:
            for name in pair[1:]:
                key_pages(a,d,name)
        paired_key=[]
        for r in read_csv(root/'summary/paired_surface_peaks.csv.gz'):
            if r['domain']!='surface' or r['side']!='all' or r['quantity']=='p_MPa' or round(float(r['depth_mm']),8) not in (.25,.5,.7,.72,.7225,.7675,.77):
                continue
            shift=json.loads(r['wet_minus_dry_peak_S_intervals_mm'])
            span=' / '.join(f'{lo*1000:.1f}…{hi*1000:.1f}' for lo,hi in shift)
            paired_key.append([r['dry_case'],num(r['depth_mm'],4),r['quantity'],num(r['dry_peak']),num(r['wet_peak']),num(r['wet_minus_dry']),span])
        a.tables('同深度峰值与峰位偏移','工况号为同条件干态，润滑与其严格配对。最后一列为湿峰区减干峰区的材料位置差集，单位 µm。',
                 ['干态 case_id','d (mm)','量','干峰','湿峰','湿减干','峰区位置差'],paired_key,[.25,.1,.14,.1,.1,.1,.21])
        lookup=[]
        for name,trace in d['contact'].items():
            nd=unique_nodes(d,name) if name in d['nodes'] else {}
            chosen={0.,.25,.5,.7,round(float(trace[-1]['depth_mm']),10),*nd.keys()}
            for r in trace:
                if round(float(r['depth_mm']),10) in chosen:
                    lookup.append([name,num(r['depth_mm'],7),r['checkpoint_sha256']])
        a.tables('关键节点与完整检查点 SHA-256','精确受审节点按 case_id 与实际深度识别。其余绘图点的完整哈希随逐态表提供。',
                 ['case_id','d (mm)','检查点 SHA-256'],lookup,[.245,.105,.65],size=7.7,per=19)
        def chapter(label):
            if label.startswith(('结论','定义')): return '研究范围与物理定义'
            if label.startswith(('曲率','两段','平衡支','逐案竖直')): return '竖直反力与凹凸性'
            if label.startswith(('配对','共同深度')): return '配对索引与干湿差表'
            if label.startswith(('足迹','承载足迹')): return '逐组力曲线、正载荷足迹与几何宽带'
            if label.startswith(('表层剖面','能量　','事件表层')): return '核心组的表层剖面、功分流与局部场曲线'
            if label.startswith(('相同材料','起裂','各自','候选阈值')): return '网格敏感性、实测起裂两侧及候选阈值'
            if label.startswith(('局部峰','局部能量')): return '逐案锚点的峰位、左右非对称和能量数值'
            if label.startswith('同深度峰值'): return '同深度峰值与材料峰位差'
            return '关键节点与完整检查点 SHA-256'
        chapters=defaultdict(list)
        for i,label in enumerate(a.pages,1):
            chapters[chapter(label)].append(i)
        a.tables('图册目录','同一组页面持续覆盖到其末尾列出的页码。', ['内容','页码'],
                 [[k,f'{v[0]}–{v[-1]}'] for k,v in chapters.items()],[.78,.22],size=12)
        pages=a.pages
    return pages


def write_bundle(root,d,pages):
    files={p.name:p for p in (root/(BASE+'-brief.md'),root/(BASE+'.pdf'),
                               root/(BASE+'-curvature.png'),root/(BASE+'-event.png'))}
    allowed=('contact.csv','positive_stencils.csv.gz','work.csv','regions.csv','peaks.csv','surface.csv.gz','friction.csv','requests.csv')
    for name in d['meta']:
        for leaf in allowed:
            path=root/'cases'/name/leaf
            if path.exists():
                files['cases/'+name+'/'+leaf]=path
            elif leaf in allowed[:2] or name in d['work']:
                raise ValueError('Missing requested evidence '+str(path))
    for path in sorted((root/'summary').iterdir()):
        if path.name.endswith(('.csv','.csv.gz')) or path.name=='field_crosscheck.json':
            files['summary/'+path.name]=path
    index={'review_base':'ac00bc03bf5bbef642b041f3b757bcff8cd48f95',
           'closeout_sha256':'b630f5f4f6be70c3d748702de9d32a1b610d2ec16619c167c84e6757275077e4',
           'stage1_reference_sha256':'cafa15f2773722f84d49f740f5120c269c95c0b9e10101b8cb8a9afc5345e2d3',
           'field_cases':sorted(d['work']),'pdf_pages':{str(i):label for i,label in enumerate(pages,1)},
           'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
             [Path(__file__),Path(__file__).with_name('replay_intact_drivers.py'),Path(__file__).with_name('intact_surface_fields.py'),
              Path(__file__).with_name('summarize_intact_drivers.py')]}}
    (root/'index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n')
    files['index.json']=root/'index.json'
    sums=[]
    zipped=root/(BASE+'-evidence.zip')
    temp=zipped.with_suffix('.zip.tmp')
    with ZipFile(temp,'w',ZIP_DEFLATED,compresslevel=6) as archive:
        for name,path in sorted(files.items()):
            content=path.read_bytes()
            sums.append(hashlib.sha256(content).hexdigest()+'  '+name)
            archive.writestr(name,content)
        archive.writestr('SHA256SUMS.txt','\n'.join(sums)+'\n')
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise IOError('Corrupted output archive')
        for line in archive.read('SHA256SUMS.txt').decode().splitlines():
            expected,name=line.split('  ',1)
            if hashlib.sha256(archive.read(name)).hexdigest()!=expected:
                raise IOError('Archive verification failed '+name)
    temp.replace(zipped)
    for file in (root/(BASE+'-brief.md'),root/(BASE+'.pdf'),zipped):
        print(file.name,file.stat().st_size,hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    root=cli.parse_args().output
    available={f.name for f in font_manager.fontManager.ttflist}
    family=next((s for s in ('Droid Sans Fallback','Microsoft YaHei','SimHei','Noto Sans CJK SC','Noto Sans CJK JP') if s in available),None)
    if not family:
        raise ValueError('A Chinese font is required')
    plt.rcParams.update({'font.family':['DejaVu Sans',family],'pdf.fonttype':42,'axes.unicode_minus':True,
                         'text.color':NAVY,'axes.labelcolor':NAVY,'path.simplify':False})
    d=read_data(root)
    rows=mesh_rows(d)
    with (root/'summary/mesh_sensitivity.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    brief(d,root)
    pages=render(d,root)
    write_bundle(root,d,pages)
    print('PDF pages',len(pages))


if __name__=='__main__':
    main()
