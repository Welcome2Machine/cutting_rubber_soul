"""Native-frame audit panels, a labelled display-only comparison clip, and trial qualification."""
from pathlib import Path
import cv2
import numpy as np


def render_review(t,out,record,ledger,m,shaft):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rev=record["video_withdrawal"]
    r=int(np.flatnonzero(t.source==rev["frame_id"])[0])
    cue=record["video_rebound"]
    target=(shaft["shift_px"][:,1]-shaft["shift_px"][t.contact,1])*t.mm
    k=np.arange(t.contact,r)
    mid=int(k[np.argmin(abs(target[k]-.5))])
    pre=(int(np.flatnonzero(t.source==cue["frame_id"])[0])-1) if cue else r-1
    markers={0:"01_initial",mid:"02_loading",pre:"03_before_rebound" if cue else "03_late_loading_cue_unresolved",
             len(ledger)-1:"04_post_withdrawal"}
    selected=sorted(set(np.linspace(0,len(ledger)-1,96,dtype=int))|set(markers))
    cap=cv2.VideoCapture(str(t.movie))
    writer=cv2.VideoWriter(str(out/"review.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),10.,(1024,408))
    if not writer.isOpened():
        raise RuntimeError("Unable to create comparison review")
    try:
        for i in selected:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,raw=cap.read()
            if not ok:
                raise ValueError(f"Cannot review source image {i}")
            overlay=raw.copy()
            if i<len(m["local"]):
                valid=m["status"][i]==1
                for j in np.flatnonzero(valid):
                    x,y=np.rint(m["positions"][i,j]).astype(int)
                    col=(240,180,65)
                    if i>=4 and np.all(m["status"][i-4:i+1,j]==1):
                        d=m["positions"][i,j]-m["positions"][i-4,j]
                        col=(70,220,70) if d[1]<0 else (30,140,255)
                    cv2.circle(overlay,(x,y),2,col,-1)
            if np.isfinite(ledger[i]["blade_z_mm"]):
                dx,dy=shaft["shift_px"][i]
                x,y=np.rint(shaft["tip_at_first"]).astype(int)
                for top in (max(3,y-125),y-95,y-67):
                    if top>=0 and top+24<=y-30:
                        a,b=round(x-6+dx),round(top+dy)
                        cv2.rectangle(overlay,(a,b),(a+12,b+23),(0,255,255),1)
            if i==len(ledger)-1 and record["split"].get("reviewed_cleft_x_px"):
                for x in record["split"]["reviewed_cleft_x_px"]:
                    cv2.line(overlay,(int(x),int(t.center[1])+7),(int(x),int(t.center[1])+83),(240,60,220),1)
            top=np.hstack((cv2.resize(raw,(512,384)),cv2.resize(overlay,(512,384))))
            bar=np.zeros((24,1024,3),np.uint8)
            stamp=ledger[i]["time_s"]
            when=f"{stamp:.3f}s" if np.isfinite(stamp) else "CLOCK CONFLICT"
            label=f"source {t.source[i]}  {when}  {ledger[i]['phase']}   |   raw (left) / measured material and upper shaft bands (right)"
            cv2.putText(bar,label,(9,17),cv2.FONT_HERSHEY_SIMPLEX,.43,(245,245,245),1,cv2.LINE_AA)
            panel=np.vstack((top,bar))
            writer.write(panel)
            if i in markers:
                cv2.imwrite(str(out/(markers[i]+".png")),panel)
    finally:
        writer.release()
        cap.release()
    test=cv2.VideoCapture(str(out/"review.mp4"))
    decoded=int(test.get(cv2.CAP_PROP_FRAME_COUNT))
    test.release()
    if decoded!=len(selected):
        raise RuntimeError("Review video frame count mismatch")
    time=np.array([row["time_s"] for row in ledger])
    fig,ax=plt.subplots(3,1,figsize=(9,6),sharex=True,constrained_layout=True)
    for a in ax:
        a.axvline(rev["time_s"],color="#a84e16",ls="--",lw=1,label="withdrawal")
        if cue:
            a.axvline(cue["time_s"],color="#36802e",ls=":",lw=1,label="rebound cue")
        a.grid(alpha=.2)
    ax[0].plot(time,[row["blade_z_mm"] for row in ledger],color="#334a71")
    ax[0].set_ylabel("blade z, up (mm)*")
    for side,color in (("left","#167783"),("right","#af552d")):
        ax[1].plot(time,[row["up_area_fraction_"+side] for row in ledger],color=color,label=side,lw=1)
        ax[2].plot(time,[row["area_coverage_"+side] for row in ledger],color=color,lw=1)
    ax[1].set_ylabel("upward area fraction")
    ax[2].set(ylabel="area coverage",xlabel="camera acquisition time (s)")
    ax[1].legend(ncol=3,fontsize=8)
    fig.savefig(out/"cycle_measurements.png",dpi=145)
    plt.close(fig)
    split=record["split"]
    iv=split["conditional_projected_delta_s_mm"]
    info=(f"近表面条件投影区间 [{iv[0]:.4f}, {iv[1]:.4f}] mm" if iv else "缺测")
    reasons={"one or both material sides missing":"缺少双侧材料身份",
             "no independently resolved post-cut cleft at the upper surface":"末段无法独立辨认上表面裂缝",
             "initial material side order overlaps":"原始材料地址的左右次序重叠",
             "two-sided conditional bracket":"原始材料地址有双侧界限"}
    thresholds="、".join("缺测" if v is None else f"{v:.2f}" for v in record["rebound_method"]["positive_speed_threshold_px_s"])
    contact=record["independent_visible_closure"]
    noise=record["uncertainty"]["static_noise"]
    clock=record["clock"]
    flags=np.asarray([row["rebound_green"] for row in ledger],float)
    peak_area=[max((float(row["up_area_fraction_"+side]) for row in ledger[:r]
                   if np.isfinite(row["up_area_fraction_"+side])),default=float("nan")) for side in ("left","right")]
    under=[name for name,item in record["uncertainty"]["regional_validation"].items()
           if item.get("conditional_95pct_supported") is False]
    lines=[f"# {t.case} 视觉测量质量记录","",
       f"使用工程旧片的原生 {t.metadata['native_image_size_px'][0]} × {t.metadata['native_image_size_px'][1]} 像素。"
       f"{len(ledger)} 张保留图像对应解码 AVI 源帧，按 200 Hz 计时，相邻保留帧间隔通常为 10 或 15 ms。"
       f"全周期刚性刀身交付 {record['sync']['readable_rows']} 行。图像和归档文件的指纹见 metadata.json。","",
       "## 时间与刀身","",
       f"- 上方刀身选取三个不同高度的固定纹理窗，每帧至少两窗匹配达到 NCC 0.67 且位移相差≤2 px。"
       f"主仓库自动退刀锚点为源帧 {rev['frame_id']}，{rev['time_s']:.3f} s，定位半宽 {rev['uncertainty_s']:.3f} s。",
       f"- 时间戳成功读取 {clock['stamp_readable']} 张，{clock['index_only']} 张采用已保存源帧号 / 200。"
       f"与顺序映射相差一个时钟刻度的有 {clock['one_tick_differences']} 张，使用画面时刻。"
       f"较大冲突 {len(clock['quarantined_source_ids'])} 张，逐帧在 frames.csv 标出。",
       f"- 冻结的运动首触参考为源帧 {record['contact_frame_id']}。独立轮廓可见闭合 "
       +(f"源帧 {contact['frame_id']}，{contact['time_s']:.3f} s。" if contact else "未取得连续充分证据。")
       +" 单独保存观测竖直间隙、参考零点和运动阶段。",
       f"- 条件比例尺 {t.mm*1000:.5f} µm/px，来源是历史约 3 mm 行程。逐试次保留刀身像素位移。","",
       "## 近场回弹与完整体窗口","",
       f"- 固定参考材料区按左右各 1 mm 宽、向内 0.5 mm 深分为 0.125 mm 等面积小格。"
       f"左右初始有点格数 {record['rebound_method']['tile_counts']}，实际可见覆盖≥60% 时才给面积占比。"
       "连续五张图像有支持的同一 ID 提供跨四间隔的上行速度。每格取中位数，速度门槛取各侧前段底噪 99.5 分位及静止底噪位移折算速度的较大值。",
       f"- 左右门槛分别为 {thresholds} px/s。任一侧面积占比≥35%、另一侧≥15%，"
       "持续至少三张且≥35 ms 后保留这一段。"
       +(f"首次合格光学回弹为源帧 {cue['frame_id']}，{cue['time_s']:.3f} s。" if cue else "主仓库无可定位的合格回弹首帧。")
       +f" 全周期有效 0/1 判读 {int(np.isfinite(flags).sum())} 张，空白表示未知。",
       f"- 退刀前有足够覆盖时，左右上行面积比例的各自峰值为 {peak_area[0]:.1%} 和 {peak_area[1]:.1%}。"
       "两侧峰值可发生在不同源帧。"+("留出覆盖不足 95% 的分区为 "+ "、".join(under)+"。" if under else "四个分区的留出覆盖均达到 95%。"),
       f"- 固定 ID 位移包在冻结参考帧开始，止于源帧 {int(t.source[record['source_last_frame']])}，"
       f"末端条件压深 {record['window_end_conditional_mm']:.4f} mm。"
       f"共 {record['material_id_count']} 个原 ID，全窗连续共同有效 {record['common_window_ids']} 个。"
       f"密集材料图像最后一个源帧 {t.source[record['material_local_last']]}。更晚的刚体观测单独保留。",
       f"- 静止背景有 {noise['background']['initial_features']} 个可辨特征，径向相对位移 P95 为 "
       +(f"{noise['background']['p95_px']:.3f} px。" if noise['background']['p95_px'] is not None else "缺测。")+
       f"去除字码、网格及匹配窗边距后，背景灰度变化 P95 为 {noise['background_intensity']['p95_abs_change_dn']:.1f} DN。"
       +("位移底噪采用首触前远场橡胶，其条件 P95 为 " if record['uncertainty']['floor_region']=="remote_precontact_rubber" else "位移底噪采用背景特征，P95 为 ")
       +f"{record['uncertainty']['floor_px']:.3f} px。分区误差包络与逐 ID 的 FB 见 NPZ；超过 2 mm 的点没有基准空间包络。",
       "- 双路完整体资格遵循同步工具。原时间力迹缺失时 intact_for_fit 为 0；历史深度界、可见闭合或单侧视频信号均不独立授予力学拟合资格。","",
       "## 初始材料切点","",
       f"- Δs₀_exp {info}。末段逐帧回到原始纹理检验同一 ID，要求双向独立搜索、相似度≥0.92、竞争峰差≥0.045、往返≤0.5 px。"
       f"持续重识别的近表面 ID 共 {len(split['recovered_ids'])} 个，左侧 {len(split.get('left_ids',[]))} 个，右侧 {len(split.get('right_ids',[]))} 个。"
       f"{reasons.get(split['reason'],split['reason'])}。",
       "- 初始切向地址以原上表面参考落点为零。最浅种子位于边界内 1.5 px。区间包含定位和法向层厚裕量；点间材料命运、面外鼓出和真实三维裂尖位置仍缺少直接观测。","",
       "## 核查图像","",
       "初始、加载、回弹候选前一张（若缺测则标作加载末期）及退刀末帧均含原图与观测叠加。"
       "黄框显示刀身纹理窗。绿/橙点仅标出有证据的局部上行/下行，蓝点为当前定位。"
       "review.mp4 是带源帧号的抽样核查片，播放帧率仅用于展示。","",
       "![全周期测量](cycle_measurements.png)"]
    (out/"quality_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
