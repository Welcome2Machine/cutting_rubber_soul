"""Paired, region-resolved accuracy, visibility, drift and held-out error envelopes."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
from src.workflows.optical_qualification import SCENES
from src.workflows.vision_source import load_arrays, read_json, write_json, ZONES


def percentile(x,q):
    x=np.asarray(x)
    x=x[np.isfinite(x)]
    return float(np.percentile(x,q)) if len(x) else np.nan


def write_rows(path, rows):
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:("" if isinstance(v,(float,np.floating)) and not np.isfinite(v)
                           else int(v) if k in ("contact_visible","rebound_green") and v!="" else v)
                        for k,v in row.items()})


def metrics(d,ix):
    valid=d["valid"][1:,ix]
    e=np.linalg.norm(d["positions"][1:,ix]-d["truth"][1:,ix],axis=-1)
    occ=d["blocked"][1:,ix]
    support=valid & ~occ
    fb=d["fb"][1:,ix]
    per=[]
    for i in range(len(e)):
        vv=support[i]
        per.append(dict(frame_id=i+1,time_s=(i+1)/200,position_median_px=percentile(e[i,vv],50),
                        position_p95_px=percentile(e[i,vv],95),fb_p95_px=percentile(fb[i,vv],95),
                        visible=int((~occ[i]).sum()),tracked_visible=int(vv.sum()),
                        lost_visible=int((~occ[i]&~valid[i]).sum()),false_visible=int((valid[i]&occ[i]).sum()),
                        position_over_1px=int((vv&(e[i]>1)).sum()),seconds=float(d["seconds"][i+1])))
    n=max(1,len(per)//10)
    drift=(percentile(e[-n:][support[-n:]],50)-percentile(e[:n][support[:n]],50))/(.9*len(e)/200)
    return dict(median=percentile(e[support],50),p95=percentile(e[support],95),
                fb95=percentile(fb[support],95),drift_px_s=drift,closure_px=percentile(e[-1,support[-1]],50),
                retained=float(support.sum()/max(1,(~occ).sum())),false_visible=int((valid&occ).sum()),
                all_valid_p95=percentile(e[valid],95),seconds=float(d["seconds"].sum())),per


def rigid_strain(d):
    p=d["truth"][0]
    i,j=np.triu_indices(len(p),1)
    length=pdist(p)
    gauges=(length>=16)&(length<=65)
    i,j,length=i[gauges],j[gauges],length[gauges]
    strain=np.linalg.norm(d["positions"][:,i]-d["positions"][:,j],axis=-1)/length-1
    support=d["valid"][:,i]&d["valid"][:,j]
    return int(len(i)),percentile(abs(strain[support])*100,95)


def report(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out)
    spec=read_json(out/"protocol.json")
    rows,frames,uncertainty,pooled=[],[],{},[]
    fig,ax=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    details=[]
    optical_artifacts=[]
    for scene in SCENES:
        pair={method:load_arrays(out/f"{method}_{scene}.npz") for method in ("legacy","qualified")}
        for k in ("truth","point_ids","blocked","glare","region","frame_id"):
            if not np.array_equal(pair["legacy"][k],pair["qualified"][k]):
                raise ValueError("Paired protocol mismatch: "+k)
        for method,d in pair.items():
            e=np.linalg.norm(d["positions"]-d["truth"],axis=-1)
            s=d["valid"] & ~d["blocked"]
            result,_=metrics(d,np.arange(e.shape[1]))
            m=sum(d["valid"][1:].ravel())
            common=s[1:] & pair["legacy"]["valid"][1:] & pair["qualified"]["valid"][1:]
            result.update(scene=scene,method=method,common_p95=percentile(e[1:][common],95),
                          glare_valid=int((d["valid"]&d["glare"]).sum()),valid_samples=int(m))
            pooled.append(result)
            if scene=="rigid":
                g,z=rigid_strain(d)
                details.append(f"- {method} 的 {g} 条 16–65 px 固定标距在真应变为零时，绝对工程应变 P95 为 {z:.3f}%。")
            if scene=="occlusion":
                after=np.zeros_like(d["blocked"])
                for lag in range(1,11):
                    after[lag:] |= d["blocked"][:-lag]
                after &= ~d["blocked"]
                for label,mask in (("刀身遮住中心",d["blocked"]),("饱和高光中心",d["glare"]),("解除遮挡后十帧内",after)):
                    yes=mask & d["valid"]
                    optical_artifacts.append((method,label,int(mask.sum()),int(yes.sum()),
                                              int((yes & (e>1)).sum()),percentile(e[yes],50)))
            for j,zone in enumerate(ZONES):
                ix=np.flatnonzero(d["region"]==j)
                summary,per=metrics(d,ix)
                rows.append(dict(scene=scene,method=method,zone=zone,**summary))
                frames.extend(dict(scene=scene,method=method,zone=zone,**r) for r in per)
            finite=e[1:][s[1:]]
            a=ax[SCENES.index(scene)]
            a.plot(np.sort(finite),np.linspace(0,1,len(finite)),label=method)
            a.set(xlabel="position error (px)",ylabel="visible supported CDF",title=scene,xlim=(0,2.5),ylim=(0,1.01))
            a.grid(alpha=.2)
            a.legend()
        held=pair["qualified"]
        for j,k in enumerate(ZONES):
            ix=np.flatnonzero(held["region"]==j)
            fit,test=ix[::2],ix[1::2]
            e=np.linalg.norm(held["positions"][1:]-held["truth"][1:],axis=-1)
            v=held["valid"][1:]&~held["blocked"][1:]
            ts=e[:,test][v[:,test]]
            by_marker=[percentile(e[:,j][v[:,j]],95) for j in fit if v[:,j].any()]
            uncertainty.setdefault(k,[]).append((max(by_marker),ts))
    calibrated={}
    for k,entries in uncertainty.items():
        bound=max(x for x,_ in entries)
        vals=np.concatenate([vv for _,vv in entries])
        coverage=float((vals<=bound).mean()) if len(vals) else None
        calibrated[k]=dict(empirical_radial_p95_px=bound,heldout_samples=len(vals),
                           heldout_coverage=coverage,conditional_95pct_supported=coverage is not None and coverage>=.95)
    write_json(out/"uncertainty.json",calibrated)
    write_rows(out/"by_region.csv",rows)
    write_rows(out/"by_frame_region.csv",frames)
    write_rows(out/"pooled.csv",pooled)
    fig.savefig(out/"qualification.png",dpi=155)
    plt.close(fig)
    lines=[f"# {spec['case']} 已知真值体检","",
           f"真实去网格初始纹理，条件尺度 {spec['conditional_mm_per_px']*1000:.4f} µm/px。四区各 {spec['per_zone']} 个固定原 ID，编号见 protocol.json。"
           "每个算法接收相同像素、刀片标签、固定网格和查询点。真值来自可逆解析变形。每一步按 200 Hz 生成；模拟采样与旧视频抽帧分开记录。","",
           "rigid 为 1001 帧亚像素平移往返，nonlinear 为两次空间剪切，occlusion 在相同变形上加实测宽度的刀身像素、窄反光及移动暗影。"
           "轮廓标签比真刀片边缘内缩 1 px。计时为实际跟踪墙钟时间，含初始化，排除造图、视频解码和写盘；同一算法各分区共享本次计时。","",
           "| 单元 | 算法 | 可见误差 P50/P95 px | 共同有效 P95 px | 可见留存 | 遮挡误报点帧 | 全部有效 P95 px | 耗时 s |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in pooled:
        lines.append(f"| {r['scene']} | {r['method']} | {r['median']:.3f} / {r['p95']:.3f} | {r['common_p95']:.3f} | {r['retained']:.1%} | {r['false_visible']} | {r['all_valid_p95']:.3f} | {r['seconds']:.1f} |")
    lines+=["","| 真值 | 分区 | 算法 | P50 / P95 px | FB P95 px | 可见留存 | 漂移 px/s | 闭合误差 px |",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['scene']} | {r['zone']} | {r['method']} | {r['median']:.3f} / {r['p95']:.3f} | {r['fb95']:.3f} | {r['retained']:.1%} | {r['drift_px_s']:.3f} | {r['closure_px']:.3f} |")
    lines+=["","| 算法 | 光学条件 | 真值点帧 | 判为有效 | 有效且误差>1 px | 有效误差中位 px |",
            "|---|---|---:|---:|---:|---:|"]
    for method,label,total,valid,wrong,value in optical_artifacts:
        measured=f"{value:.3f}" if np.isfinite(value) else "缺测"
        lines.append(f"| {method} | {label} | {total} | {valid} | {wrong} | {measured} |")
    lines+=["","中心 r≤0.25 mm，中带按初始表面切向投影左右分组且 0.25<r≤1 mm，远场 1<r≤2 mm。"
            "留存分母是有光学视线的真材料点帧。漂移为首尾各一成帧的中位误差差除以两窗中心时间差；闭合误差取末帧。FB 是实际逆向匹配误差。",
            "",*details,"","## 空间不确定度","",
            "每区原 ID 隔一个取一个用于定标，另半用于核查。分别计算每个定标 ID 在每个场景的径向 P95，然后取该区最大值，避免长寿命点支配界限。真实包再计入同片静止背景底噪，逐点保留 FB。覆盖率按合格点帧计算，同一材料点的多帧彼此相关。留出覆盖低于 95% 的分区只报告经验尺度。",
            ""]
    for k,v in calibrated.items():
        lines.append(f"- {k} 半径 {v['empirical_radial_p95_px']:.3f} px，留出点帧实测覆盖 {v['heldout_coverage']:.1%}。")
    lines+=["","基准显示移动遮挡与暗影共同放大误差尾部；刚体闭合提供独立漂移量。遮挡场景同时改变了暗影和高光，无法把全部变化定量归因于单一因素。"
            "合成图使用二维表面观测，真实局部面外运动、卷边、曝光与 H.264 压缩带来的误差仍需另外核查。","",
            "![三组误差累计分布](qualification.png)"]
    (out/"qualification_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    report(parser.parse_args().output)
