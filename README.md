# SoftCut Solution · 橡胶斜向压入研究

**2026-12-08，京都大学 System B。** A/R20 双刃在 0°、33°、45°、57° 和两种有效摩擦系数下的八个作业均已结束，竖直速度为 0.200 mm/s。五案达到目标 1.450 mm，45° 低摩擦及 57° 两案的接受段分别止于 0.1353125、0.1259375、0.171875 mm。八案共 3,085 态通过审查。活动分支为 `codex/deformation-sliding-baseline`。[逐案终态](projects/softmodeling/docs/research_status.md) · [Fz–深度图](https://github.com/Welcome2Machine/cutting_rubber_soul/releases/download/intact-refinement-20261126/intact-R20-friction-1450um-Fz-20261208.png) · [下载结果包](https://github.com/Welcome2Machine/cutting_rubber_soul/releases/download/intact-refinement-20261126/intact-R20-friction-1450um-results-20261208.zip)

## 新 agent 只需先读这些

1. [唯一任务书](researchtopic/research_prototype_task.md)：研究定义、最新证据、下一步与验收。
2. [当前状态](projects/softmodeling/docs/research_status.md)：已经完成和仍未通过的内容。
3. [System B 环境与运行](docs/environment.md)：现有环境复用、Slurm、资源和日志。
4. 根与 FE 的 `AGENTS.md`、[Git 协作](docs/git_workflow.md)。改公共接口时再读 [接口契约](docs/interface_contract.md)。

可直接复制的入口见 [服务器提示词](researchtopic/server_agent_prompt.md)。统一远程交流为 [Issue #1](https://github.com/Welcome2Machine/cutting_rubber_soul/issues/1)。

## 项目目标与现状

研究完整橡胶在斜面支撑上的竖直压入，先验证力、材料变形、摩擦与接触地址的数值可信度，再分析滑移成因及切割定位。SA 是当前接触位置对应的**原材料表面坐标减初始下刀坐标**，不同于材料位移或累计界面滑程。

四角度干摩擦与低摩擦对照复用局部加密 P1 三角网格。先前的共节点 Q4 网格批次在刀尖附近布置密方格，向基座和远端逐级变粗。33°、45°、57° 的六案目标均为 2.000 mm，实际终点在 0.3275–0.4275 mm，880 个接受态通过原生审查。57° 两档均通过旧 0.18 mm 阻塞区。在 0–0.25 mm 共同窗口，三个角度的竖向力均达到双档差异目标，水平力均超差。采用较窄接触激活距离的历史 P1 两条 33° 轨迹均已审查至 2 mm，57° 两档分别止于 0.1578125 和 0.15421875 mm。[有限元模型、参数与数据处理](projects/softmodeling/docs/intact_q4_methods.md) · [当前结果、精度与作业控制](projects/softmodeling/docs/research_status.md)

## 代码地图

| 路径 | 职责 | 本轮处理 |
|---|---|---|
| `projects/softmodeling/mechanics/` | 材料能量、应力、切线与 Maxwell 更新 | 保持模型；按具体证据修数值实现 |
| `projects/softmodeling/prototype/` | P1/Q4、几何、IPC、平衡、历史及 SA | 本轮核心 |
| `projects/softmodeling/tools/` | 单算例、有限队列、验证与导出 | 复用现有入口 |
| `projects/softmodeling/workbench/` | 标准结果与图形显示 | 使用真实接受态 |
| `softcut_solution/` | FE／视频统一界面与接口 | 本轮不扩展平台 |
| `projects/rec_inc_soft_cut/` | 视频固定材料点跟踪 | 保留，当前不重跑 |
| `configs/` | 刀形测量与共享审阅配置 | 保留输入身份 |
| `researchtopic/` | 唯一任务与短入口 | 历史材料不自动执行 |
| `runs/`、各项目输出目录 | 本机日志、状态、证据与调度脚本 | Git 忽略，数据通过 Release 交接 |

Git clone 只包含源码和说明，不包含历史 NPZ、实验原始数据或运行库。当前模型输入由任务书和实际 manifest 对照；CLI 的历史默认值不自动代表本轮物性。

## 运行与验证入口

在仓库根目录，使用已确认的解释器执行：

```bash
python -m pytest -q
python tools/check_publish.py --staged
```

FE 在 `projects/softmodeling` 下运行。长期作业使用计算节点中的 `srun` 和现有队列 `--foreground`，详见 [环境说明](docs/environment.md)。启动、暂停、恢复均为显式动作，打开界面不会启动 FE。

已有桌面入口 `Launch.cmd` / `Start.ps1` / `python -m softcut_solution gui` 及视频比较继续保留。无断裂以外的历史内聚、动力学和断裂工具见 [方法历史](docs/fracture_implementation.md)，本轮不启动。研究原始目录、旧结果和其他用户数据不因维护而删除。
