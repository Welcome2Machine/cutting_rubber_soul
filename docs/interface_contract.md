# 共同观测接口

## 所有权和流程

视频算法由 `projects/rec_inc_soft_cut` 管理，完整体与受限裂后 FE 由 `projects/softmodeling` 管理。共同观测比较只读已有结果，以新目录输出派生比较；起裂诊断与裂后求解通过单独的显式动作进入复制 FE 工程。CLI 与桌面界面共用 `softcut_solution.api`，不会分别实现第二套计算规则。

```mermaid
flowchart LR
  V[视频固定ID NPZ与metadata] --> A[视频质量适配器]
  F[FE result / audit / states] --> E[原工程标准包导出]
  E --> B[连续合格前缀与接受参考态]
  A --> R[显式坐标与深度注册]
  B --> R
  R --> M[固定材料点形函数映射]
  M --> C[同材料点位移采样与共同群组]
  C --> O[HTML + manifest + CSV + validation]
```

## 视频输入

优先接入 `results/20261024_n_group_first_1mm/<case>/` 的 `material_displacements.npz` 与 `metadata.json`，目前有 1014n33a1、1014n57a1。所有 NPZ 用 `allow_pickle=False`；原生字段不改名。

| 量 | 字段 |
|---|---|
| 帧与身份 | `source_frames`, `avi_source_frames`, `point_ids` |
| 接触参考位置 | `contact_image_xright_yup_mm` |
| 参考态后位移 | `displacement_from_contact_xright_yup_mm` |
| 条件刀具行程 | `indentation_estimate_mm` |
| 采集时间依据 | `capture_time_from_contact_s`，不与播放时间混用 |
| 端点支持 | `displacement_endpoint_supported` |
| 连续支持 | `all_intermediate_measurement_supported` |
| 身份异常 | `tracker_inferred`, `tracker_ambiguous`, `tracker_blade_occluded` |

`bad = inferred OR ambiguous OR occluded`。端点有效要求端点支持、当前与参考均非 bad、有限参考与当前位移。连续有效要求全历史测量支持且从参考到当前无 bad；具体共同群组固定于所选比较窗口。原始帧顺序保留，包括图像深度轻微非单调。

适配器另外能摘要读取旧 exchange CSV（按 metadata.files 解析）和 MMT/OBT 曲线。旧分段 ID、旧接触地址零点不能直接拼入新固定 ID 位移比较；这些摘要不代表已经实施跨家族定量融合。

### 33° 和 57° 工程旧片复核（2026-12-04）

两条试次均沿用源 AVI 帧号和 200 Hz 采集时钟。工程旧片每秒保留约 80 张图像。33° 有 428 张图像的画面时钟与顺序映射相差 5 ms。57° 的源帧 3408–3580 间有 70 张时钟冲突图像，留在逐帧账本中，同步输入剔除这 70 张。两条刀身轨迹的退刀锚点分别在 17.350 s 和 16.190 s，定位半宽均为 0.020 s。同试次带原时间的竖直力记录缺失，实验双时钟对齐与起裂深度仍待实测。

33° 在冻结参考帧有 13 个刀口近表面固定 ID（初始半径 ≤0.25 mm、最浅层距表面 1.5 px）。条件压深约 0.10、0.25、0.50 mm 时分别保留 13、10、3 个。源帧 1188（约 0.765 mm）起这组点均失去连续观测。截图对应的源帧 1558 仍测得全场 1314/1692 个点，其中初始中心区为 9/70，最浅层为 0/13。逐点复核的主要限制为 6 个触及刀片安全边距、5 个有效纹理重叠不足、2 个参考图像超过时限。截图前后三帧的双参考重识别均未恢复这些点。

历史 MMT-v2、OBT-v2 滑移图只绘制运动与材料地址均有支持的样本，沿用各自归档的接触零点。新交付的两条试次均缺少双侧持续回弹及切开后双侧固定 ID 证据，实验切点偏移 `Δs₀_exp` 缺测。完整包提供逐帧有效性、条件比例尺、合成误差与留存率、全周期刀身轨迹、两条核查视频及失点诊断。[下载完整测量与复核包](https://github.com/Welcome2Machine/cutting_rubber_soul/releases/download/intact-refinement-20261126/rubber-vision-33-57-20261204.zip)

## 有限元输入

采用 `softcut-result/1`。`series.qualified` 为已有独立审查的连续前缀；不从 `raw_*` 恢复被屏蔽量。`mesh.reference_positions` 是未变形构型，比较参考采用指定的 `frames.positions` 接受态。`frames.index` 对应原接受态编号。

公共坐标 `[y,z]` 为右/上，mm；`fy_N` 对应求解器 x，`fz_N` 为竖直向上反力。旧基线缺横向力时保持 null。保存帧之间的深度插值是观测采样，不是新的平衡态，不能用于新时刻能量审查；报告记录左右态和权重。

## 共同FE原型输入与资格（2026-11-09）

2026-11-28 的四条无断裂长轨迹在 case 配置绑定 `run_purpose=exploratory_long`。每案独立输出 `solve_status`、`audit_status`、`export_status`、实际接受深度和已审查前缀。该用途保留独立 SA 观测协议、真实加载增量、每态原力与完整父弦验收。终态目录含分窗能量账本、逐态 SA 候选、固定原材料点及检查点摘要。产出资格沿用原表，生产模式仍使用绑定的短证据。

既有完整体/内聚入口显式传递drop_s、A-low完整夹角/厚度、速度、初始净空、dhat与位移摩擦正则；旧默认不变。
输出`resolved_model`从实际构造读取材料、轮廓/网格SHA及时间/摩擦方式，`config`保留旧配置载体，不代表其所有历史字段均生效。
内聚律以`cohesive_law`为准；`reaction_friction_assembled_fz_n`为独立装配摩擦分量，旧相减字段保留。
`endpoint_checks_passed`与`trajectory_checked`/逐态`trajectory_passed`分开；
`qualified_prefix_states`是首个失败弦之前的连续状态数。端点安全的条件静力分支不能作为已验证进入过程导出。
此变化复用现有入口/报告，不新增一层运行框架。
2026-11-10：显式`enforce_physical_chord=true`在原端点接受后、所有历史提交前检查完整弦。
接受记录保留`physical_chord.enforced/safe_fraction`，resolved_model/contact与signature绑定开启状态；
默认关闭保留旧模型身份。构造阶段被拒绝没有接受帧，不得导出为零深度基线或填补力曲线。

2026-11-10接缝采样：`mesh.seam_endpoint_sampling`可显式设为`coordinated_endpoints`，
仅适用于`prescribed_seam`；缺省`legacy`保留旧构型。既有`split_mesh`固定新缝端点，
只移除同一上/下外边直线上、距端点小于名义`surface_spacing_mm`的旧采样点；
外角点、内部节点和原seam节点受保护，仍用原Delaunay和完整原生接触。
新策略记录于config、fracture signature、topology/resolved geometry和NPZ；移除点坐标/数目可审阅。
缺失NPZ策略字段只代表legacy，审查拒绝跨策略/网格恢复。参考态零预载与加载后接触归因分别检查，
不能以短边长度或VV计数单独授予/撤销物理资格；完整体入口及其历史结果不改变。


## 显式比较配置

`configs/comparison.example.json` 提供 `registration`、`rotation_deg`、`translation_y_mm/translation_z_mm`、`depth_offset_mm`、`max_depth_mm`、`fe_reference_index`、`support_mode`、`intact_status`。

`tip_translation` 按源 metadata 的图像原点与比例尺把视频参考刀尖转换为图像毫米，再平移到 FE 接受参考态刀尖。它属于条件注册；不以 FE 最佳拟合调整尺度、平移或角度。`explicit` 使用明确给出的平移量。旋转作用于参考位置和位移，单位为度，逆时针为正。深度偏置和坐标平移分别记录，不相互推断。

固定参考材料点在选定接受态的单元内定位一次。P1 使用三节点重心权重，Q4 通过逆等参映射求四节点双线性权重，后续用同一组权重插值节点位移。Q4 结果的 quadrilaterals 保存体单元，triangles 提供每个单元的两个显示面，显示场为四个高斯值的参考面积加权平均。域外、非有限、资格中断及超出保存帧范围保留缺失，不做外推。连续模式固定窗口共同 ID；端点模式允许有效 ID 改变，报告保留对应计数，不能把它解释为固定群组的历史。

参考深度必须满足“视频第 0 帧深度 + depth_offset_mm = 所选 FE 接受参考态深度”；非零偏置需同时选择正确的已导出 FE 参考态。首次超过分析截止或退出 FE 合格保存范围后，后续帧保留为 `after_cutoff`，不因深度回落重新进入统计。窗口内部的小幅非单调仍按采集顺序保存。

机械首触、实验室标定和裂纹状态未经独立确认时分别保留 conditional/unknown；起裂未知不会自动变为“完整无裂”。默认比较窗口 1 mm 只是用户选择的分析范围。

## 输出与扩展

完整体运动学后处理使用`softcut-contact-kinematics/2`，与已有`softcut-result/1`兼容：
标准包可通过显式`trace_path`消费同源trace，在series/frames中携带`blade_contact_footprint`、
`relative_motion`及固定材料观测，metadata保留`tip_contact_tracking`。trace必须绑定相同result字节、
审查NPZ和深度；原路径status/completed不因后处理成功改变。v2新增同材料身份速度、有限刚体刀具框架输运、
最终result字节的原审查绑定、几何状态切换区间、分段累计和逐步εu/dt。运动学CSV显式给出valid/status，
未定义量为null。图中孤立的有效端点保留为点，连线不跨缺口。观测计算使用全部合格接受态，展示帧数不决定物理时间分辨率。
raw和输运相对运动均是有限gap几何邻近诊断，不自动授予受力界面滑移或静摩擦锁定资格。
固定材料ROI/标距的参考ID和轴向独立记录；变化中的footprint长度不能代替固定材料应变。

输出 `softcut-comparison/1`：`manifest.json` 记录来源哈希、单位、注册、算法与资格；`frames.csv` 保留源轴及 FE 采样信息；`points.csv`、`mapping.csv`、`cohorts.csv` 保存身份与固定映射；`observables.csv` 保存共同位移、误差和覆盖；`validation.json` 区分接口一致性与物理精度；`index.html` 提供曲线及导出链接。逐点数据的实际文件名以 manifest 为准。

目前范围是共同材料点位移接口。仿真原工作台提供力/场/接触/能量浏览。后续同标距应变、ΔL、共同表面地址、力—视频同步应各自新增观测算子及测试，不能仅更换标题冒充完成。

## 起裂与裂后研究接口（2026-10-28）

两条新流程与 `softcut-comparison/1` 分开。它们不会自动改变视频的裂纹资格，也不会把求解结束改写为实验验证。

| 统一调用 | FE 子进程入口 | 输入约束 |
|---|---|---|
| `fracture_onset(root, cases, length_mm=.15, threshold_mpa=None, seconds=300)` | `python -m tools.fracture_onset --case PATH ... --output PATH --length-mm VALUE --seconds VALUE [--threshold-mpa VALUE]` | 保存的完整体算例位于复制 FE 工程 `outputs/`，具有 result/audit/states；阈值可缺失；不加载新增量 |
| `fracture_run(root, config, seconds=300)` | `python -m tools.run_cohesive_cut --config PATH --output PATH --seconds VALUE` | 工作区内 JSON；`softcut-cohesive/1` 保留0°径向示例；`softcut-cohesive/2` 为显式混合模式，角度[0,90)、0.2 mm/s、行程≤2 mm，选择预设接缝或全内部边网络 |

路径解析后检查范围；不接受原始工程作为写入目标。调用使用参数列表、复制 FE 工作目录与登记解释器。`seconds` 是 1–3600 的整数，统一进程监督超时为 `seconds+60`。每次生成唯一 `runs/<作业>/`：外层 `job.json` 记录命令、解释器、时间、状态、预算、输入/入口哈希，`process.log` 保存子进程输出，`artifact.json` 指向新建 `result/index.html`。研究资产页递归发现本地报告；构建界面不启动求解。

### 完整体诊断输出

`onset_summary.json` 使用 `softcut-onset-summary/1`；每个子目录的 `onset.json` 使用 `softcut-onset/1`，同时输出 CSV、场快照和 HTML。每个已接受状态重新核对保存态哈希、储能和最小 J，仅采用原审查的连续前缀。

事件状态明确区分 `missing_threshold`、`crossed`、`already_above_at_first_qualified_state`、`not_triggered_in_qualified_range`、`censored_by_qualification`。`crossed` 保存前后接受态索引、行程/反力区间、参考位置及局部方向。局部方向是获选单元的方向，不能当成平均场预测的裂纹路径。初态已超阈时下界未知，不能补成 0 mm。示例阈值保持 `calibrated=false`。

### 裂后计算输出

`result.json` 使用 `schema=softcut-cohesive-result/1`，记录配置、示例参数状态、假设、事件、源代码哈希、接受步、失败尝试及能量分账；`audit.json` 保存独立重算审查，`states/` 保存材料和内聚历史，`curves.csv` 与 HTML 展示接受前缀。具体文件以本次结果为准，未产生审查或未完成的运行不能补造通过状态。

当前模型采用有限参考间距，内聚张开为当前节点对距离减参考距离，参考间距不计损伤。两张接缝面始终接入 IPC/CCD。该径向律没有独立的混合模式强度，预设参考路径不能算作预测。模型完成、数值审查、空间/时间细化和实验标定是不同状态；任一已接受的键损伤不能直接写入视频 `intact_status`。

新 `softcut-cohesive/2` 要求 `cohesive_kind=mixed_mode_energy`、`fracture_topology=prescribed_seam|edge_network` 和 `no_experimental_force_fitting=true`，四个物性及损伤开关必须显式给出；共同Gc限制与Ks的派生关系保留在输出。网络另声明正的 `network_metric_floor_n_per_mm`，只作用于PTC方向度量，不增加物理力、储能或耗散；显式 `network_predictor=body_stationary_if_safe|baseline` 控制初值。前者先尝试保持材料上一接受位置、移动刀具，完整CCD/J检查不通过则回退原仿射初值；不改物理时间、残量或接受标准。输出继续使用 `softcut-cohesive-result/1` 并记录配置版本、拓扑、求解策略、参考面积、面积损失和源码哈希。

新检查点的 `cohesive_maximum` 为 `[界面段数,2]`，与 `interface_segments` 四节点、逐Gauss参考法向间隙/切向偏置绑定；不能读作旧径向节点历史。完整失效段要求两个Gauss点均完全失效，事件名为 `first_fully_separated_segment`；保存段/积分点编号和参考/当前位置。网络连通长度是与原外表面连通的失效原边总长，可含分叉；它不是竖直裂深。旧 `*_bonds` 计数字段在混合分支仅作段计数兼容别名，明确标注。全过程能量余项及数值路径审查各有资格，2%余项诊断线不是模型通过网格收敛或实验验证的声明。

`softcut-cohesive/3` 新增显式有限间隙闭合正则化：`closure_regularization=reversible_compression_penalty`、正的 `cohesive.compression_stiffness_mpa_per_mm`、固定 `preparation_clearance_mm`、`minimum_increment_mm` 及 `ccd_tolerance_mm`。后者不超过原生默认1e-6 mm，且不超过间隙及dhat的十分之一；只收紧完整CCD精度。准备净空是竖直行程定义，所有物理时间仍按实际行程/速度推进。旧版本不隐式启用压缩项或自定义最小步。网络可显式选择 `safe_affine_blend`，在刀具精确达到目标位置的候选中，以完整CCD/J、边界和新鲜残量选择安全的材料初猜；原affine重试继续保留。

新输出的 `compression_stored_energy_n_mm` 与 `damageable_stored_energy_n_mm` 加和等于原 `cohesive_stored_energy_n_mm`；能量账使用总量一次，不把可恢复压缩功计入Gc。压缩从参考正间隙开始且完全损伤后仍保留，与IPC法向力相加；现摩擦仅基于IPC法向载荷。`compression_internal_force_norm_n` 是全体节点内力范数，不是刀具反力或法向载荷份额。`regularization_scales` 中尺度比只作诊断，不能代替柔度、网格及间隙验证。缺失的载荷分担保持null。

网络可显式设 `ptc_model_backtracks`（整数0–30，默认0）。它只在原PTC候选未通过局部力模型检查时，沿已经通过CCD/J的同一方向减半数值步长，再以新鲜接触/摩擦残量检验原判据。失败后才回到原增大shift流程；18次方向重试、500次迭代、墙钟、物理时间与最终残量均保持。该数值缩步不是新的物理加载态，不提交材料或损伤历史。

版本3的 `bounded_reversible_compression_penalty` 模式额外强制 `cohesive.compression_regularization_mm=reference_gap_mm`；该派生长度不能单独拟合。它保留近零Kc切线，同时将配对本构法向压力限制在Kc乘该长度以内，防止已经远滑开的失效配对产生无界虚拟压力。旧线性模式要求该字段缺失或null。gap控制族仅允许这一强制派生字段随gap联动，仍固定dhat、CCD和其他物性。实际牵引上界不等于总接触力或摩擦误差界。

`tools.verify_network_compliance` 是独立无损伤弹性patch验证，不是刀切。`tools.verify_network_sensitivity` 的 `template` 仅生成清单、`compare` 只读保存证据、`runstudy` 才按清单逐例有界求解。控制族仅允许声明的网格/间隙/刚度/时间等轴变化；材料、强度、Gc、摩擦、准备净空等保持。未完成目标、缺审计、哈希不符或近零参考力一律保留inconclusive，不能靠裁短共同前缀认证完整行程。两两差异可用不代表收敛通过，能量资格也不由比较器自动升级。

这些输出尚未作为 `softcut-result/1` 裂后观测适配器发布，不直接接入现有完整体—视频位移比较器。完整体导出器和起裂诊断入口均拒绝耦合损伤历史，资产列表也将其排除在完整体候选之外。后续必须明确裂面拓扑、材料点所在侧、失效点支持和裂后资格，才能建立跨模型的共同观测。

### 实验标签与对照

`softcut-fracture-labels/1` 目录保留 `trial_id`、`event_kind`、`depth_reference`、观测区间、证据和 `split`。`tools.fracture_labels.compare_event` 只在身份、参考与事件定义可比时计算区间重叠和有符号间隔；不自动改试次、调整深度、用区间中点取代不确定性或把没有事件视作零误差。物理起裂、可见张开、力趋势代理和分析截止始终分开。当前示例目录全部为 `unused`，已核实且可用于物理起裂标定的标签为 0。

新增 `right_censored_observation` 表示观察窗口内未裂，使用 `censoring=right`、`lower_bound_mm`、`bound_relation=strictly_greater`、`depth_interval_mm=null`，不能进入 calibration。用户报告的57°重复试验截至2 mm未裂按 `observation_scope=condition` 保存，`trial_id=null`，具体次数/编号不补造；这是一条已接受的用户报告约束，独立图像/时钟核查状态另列。条件级比较必须显式指认 `condition_constraint_id` 与 `condition_id`；深度参考尚未注册时必须声明 `depth_reference_assumption`，结果保留条件性，不能冒充逐试次验证。输出 `contradicted/consistent/unresolved`。未触发路径另需 `qualified_no_event_history={depth_interval_mm:[start,end], continuous:true, from_initial_intact_state:true}`，沿用预测的同一深度参考；声明的连续合格无事件区间必须覆盖观察下限，不能只因末态深度足够就把晚开始片段或资格中断当未裂。事件区间按保守闭区间处理，`[2,2.01]` 对严格 `d_c>2` 仍为 unresolved。此接口只检验给定预测，不选取或反演阈值。

模型公式、文献、运行状态与下一步验证见 [起裂与裂后实现说明](fracture_implementation.md)。

版本3可选 `ptc_residual_guard` 为布尔值，默认false；true要求正的`ptc_model_backtracks`并仅用于全边网络。在原模型误差门之外叠加新鲜残差平方的Armijo下降门（c=1e-4），不含旧残差merit后备的10%固定下降要求；控制迭代过程，不替代最终1e-4 N验收。此严格策略仍可能停滞，必须报告实际验证，不自动认证完整切割。历史检查点绑定该开关。

版本3的`mesh.fine_halfwidth_mm`为可选正有限值，省略保留原3 mm。它只设置已有graded网格刀尖细化区域的半宽，实际mesh/hash随几何保存；同一尺寸敏感性族需固定它，不能把外围改变隐藏为纯表面细化。准备净空、速度、材料时间、刀尖半径与刀鼻面片数仍单独固定。

版本3可选 `ptc_shift_policy=residual_ratio|backtrack_aware`，默认前者；后者要求正`ptc_model_backtracks`并仅在网络启用。它读取已接受方向的额外模型回溯次数调整下一次PTC移位，几何初始截步本身不触发；独立于`ptc_residual_guard`。配置、接受记录和检查点绑定策略，不允许跨策略直接恢复。原物理方程、500次迭代与残量门槛不变。

版本3另提供显式研究模式 `closure_regularization=finite_face_bounded_compression_penalty`，必须配合 `cohesive.compression_kinematics=finite_faces` 及 `compression_regularization_mm=reference_gap_mm`。它保留混合损伤的共转张开/滑移定义，单独将可恢复闭合势改为两侧各两个Gauss点到对侧**有限线段**的最近距离；参考距离在自身未变形网格计算，并以 `reference_closure_distances_mm` 写入检查点、恢复与独立审查。力与切线包含最近点位置/方向变化的导数，双侧各半权重，不重复计入压缩能或Gc。

该模式在真实有限面距离超过全部参考闭合距离时具有严格为零的压缩能和节点力。失效不触发删除力或能量；近距离闭合势在完全失效后仍保留。它仍是有限间隙数值补偿，激活范围可能大于IPC的dhat，不能因此称为物理接触已收敛；IPC/CCD、自接触和既有摩擦定义全部保留，摩擦法向载荷仍只来自IPC。新旧模式有不同的物理签名，禁止移植旧历史。原默认配置不隐式迁移；`fracture_network_finite_faces.json`是独立研究配置。

纯界面响应在 `finite_faces` 模式下，`traction/tangent` 表示可损伤的共转分量，完整压缩积分点响应位于 `finite_face_closure`；`compression_traction`仅为双侧平均诊断量。真正参与平衡的是总`gradient/hessian`，能量使用总`stored_energy_n_mm`一次。配对审计区分超出IPC激活距离与超出数值闭合支持范围，两者不能互换。

`tools.verify_cutting_compliance --front-diagnostic`显式扩展无损伤诊断目标至0.5 mm，默认仍限制0.05 mm。这个开关只用于分辨离散/接触与损伤效应，不声明实验在该窗口未裂。每个算例从自身初态加载、预算独立、目标完成和逐态审查仍是定量比较门槛。

### 断裂专项研究接口（2026-10-28）

FE版本3可显式声明`nonlinear_solver="newton_lm"`，缺省仍为`ptc`；非缺省求解器写入检查点并核查身份。该选项不改变力容差、CCD、物理时间、材料或损伤历史，不自动出现在桌面默认工况。零间隙拓扑和标量动力学仅为可验证研究内核，未提供虚假的生产切割运行入口。独立验证输出`softcut-fracture-resolution/1`，逐步能量后处理输出`softcut-fracture-energy-screen/1`；它们的`full_cutting_qualified`/`physical_evolution_qualified`保持false。`softcut-independent-fracture-plan/1`是待执行试验计划，null和空证据不能提升为物性。

新增独立显式入口`tools.run_zero_gap_cut`，配置`softcut-zero-gap-dynamics/1`，输出
`softcut-zero-gap-result/1`。这是30×5×20 mm、刀具居中s=15 mm、0°镜像对称的
预设mode-I裂路控制；原s=7 mm基线和版本3自由边网络不迁移。它保留两个惯性分量、
Maxwell真实时间与半域完整IPC/CCD，未断法向连接为精确约束，裂面接触为镜像半空间约束。
它不支持一般裂面滑移、偏心/斜切或自由选路，`offcentre_or_oblique_qualified`及
`free_path_qualified`为false。`completed_2mm_control`只表示到达行程，不能替代
`accepted_prefix_audited`、能量/时间/网格收敛和独立材料证据。

该入口必须指定唯一新输出目录、配置与墙钟预算；`attempt_seconds`控制单次尝试预算，
`energy_tolerance`显式启用数值功缺口门，`dynamic_cutback`控制按真实质量缩小时间步。
不读取实验力、不放大质量、不移植历史、不自动续算。保存位置及独立本步位移增量、
速度、质量、接缝释放状态和全部前后历史；结果绑定源码及输入哈希。
动能、材料/断裂/摩擦功、后向Euler损失、接触表面出现的势跳变及端点求积缺口分账。
代数恒等式成立不自动令`energy_qualified=true`。此研究入口不在UI启动时触发计算。

`energy_normalization`区分历史`increment_work`与`mechanical_reservoir`，后者配合
`energy_absolute_tolerance_n_mm`使用前后平均机械储能；储能不跨步相加。
`cohesive_unloading`为`secant`（默认）或`constant_traction`，这是物理卸载律差异，
写入完整配置哈希，不得混为同一物理模型的时间收敛。`friction_velocity_epsilon_mm_s`
明确速度平滑尺度，内部位移平滑为该值乘以实际dt。
独立重算的端点方程/历史通过与`accepted_chord_ccd_safe`分开报告；后者为接受态之间
直线路径的碰撞及正J检查，历史输出中可能为false，不能以端点审查掩盖它。
额外的保存态审查输出独立sidecar，不覆盖原算例的预算耗尽或审查未完成状态。

2026-10-29新增`time_integrator=backward_euler|discrete_gradient`，缺省BE保持旧算法。
后者是独立研究分支：C空间体离散梯度、内聚路径功、末变形Maxwell真实dt分裂，
`barrier_quadrature_rule=gauss|lobatto`及`barrier_quadrature=2|3|5`写入配置。
内部Gauss不保持步末屏障发散性，保留供反例重算；当前修正采用Lobatto。
`kinematic_theta`范围[.5,1]，缺省.5；大于.5的惯性数值耗散必须分账。
旧能量键`backward_euler_inertia_loss_n_mm`在该分支存放
`(2theta−1) sum_full(m*|Δv|²)/2`，不是物理阻尼；其余`*_endpoint_defect`键表示
算法功与能量增量的缺口，不能仍按BE端点求积解释。
`viscous_endpoint_dissipation_n_mm`在该分支表示固定末变形的Maxwell能量减少，
实际定义同时写入`material.dissipation_quadrature`。
`reaction_sampling=algorithmic interval-average`明确Fz采样方式。

新分支可选`insertion_rule=local_strength|connected_patch|nonlocal_tensile|nonlocal_intact`。
后三者需要独立的正`nucleation_length_mm`；不是已标定参数或耦合FFM。
`nonlocal_intact`只在未释放连接上平均约束牵引；旧`nonlocal_tensile`含已释放点的零残量，
保留为已发现稀释问题的对照，不能把它解释为真实邻域体应力。
`contact_activation_mm`仅改变IPC的数值激活距离，缺省.0025 mm；零参考裂缝间隙不变。
可选`blade_surface_spacing_mm`范围(0,.05]，保持原刀具轮廓/鼻部顶点，只细分直边并向
远端渐粗；缺省保留旧分段。它改变接触权重与拓扑，必须从自身初态验证。
负摩擦功不接受；离散功分支将其转为可回退失败，最小步仍失败即退出。
这些配置只能从自身初态执行有界任务。完整体基线和UI默认仍不迁移。

`fracture_criterion=finite_increment`显式启用冻结历史的有限裂增量CC/CZM组合；缺省
`local_or_neighbourhood`保持旧分支。不能与非局部`insertion_rule`叠加。
`ffm_virtual_seconds`、`ffm_friction_epsilon_mm`、`ffm_max_candidates`分别限制虚拟求解
墙钟、摩擦位移平滑与候选数量，全部属于配置身份。虚拟候选未算完为失败，不是未裂证据。
每态`finite_increment_checks`记录同段强度、前后储能、摩擦功、参考面积、能量余量及
求解残差；接受项关联独立NPZ及SHA256。真实`insertion_events`必须逐一有双条件证据。
`tools.audit_finite_increment`生成独立sidecar，重算17点摩擦积分；无真实加载。
`producer_source_matches_current`、`primary_seed_increment_complete`与审查通过分别报告。
该接口不赋予完整行程、时间/网格收敛或实验预测资格，详细假设见断裂说明第22节。

零间隙入口另可显式选择`nonlinear_solver=increment_ptc|friction_continuation`。
前者以独立位移增量保留极小步惯性精度；后者仅在非线性求解内调整摩擦平滑，接受前
必须恢复原模型。真实dt/质量/材料不变，`force_continuation`记录各阶段和恢复状态。
这些是求解策略，不能将中间平滑力写成真实观测或耗散。

虚拟审查的`seed_path_energy_support_complete`另核对真实种子至虚拟前/后态的储能
减摩擦余量。`tools.report_finite_increment`核对审查与结果哈希，按接受点并集计算
图示分段线性Fz的L2及最大点差，保留原始回落、事件能量窗口完整性及表面连通全失效
长度。Fz为区间平均，不能将该插值比较称为瞬时力收敛。独立同源码续算须显式新预算
及新目录，先重新审查父路径，不由UI或队列自动触发。

## 显微刀形参数

`softcut-blade-shape-catalog/1` 保存来源哈希、投影轮廓、阈值/像素敏感性和未分辨的
刃口参数；不等同于 `softcut-config/1`。`softcut_solution.blade_config` 仅在明确
确认法截面、接受对称近似和独立提供半径后生成工作台配置，不启动求解、不读力数据。
它不改变旧几何默认值，也不将粗略宏观轮廓赋予微刃或物理预测资格。
来源原图和逐像素结果留在本机；详见 `docs/blade_profile_config.md`。
2026-10-29 用户已确认本批图的仿真侧视截面方向，配置直接携带该确认，无须重复传入
`--confirm-view-plane`。A 的 `use_state=repeatedly_used` 及 `use_observation` 记录用户
报告的同刀性能稳定、刀间差异大；没有据此推定磨损量、初始制造状态或已测鼻部半径。


## 条件动力释放的时间积分接口（第五轮）

`tools.dynamic_release`的`softcut-conditional-dynamic-release/1`仅是保存真实状态的
独立条件过程；不授予FFM起裂或生产后缀资格。显式`--integrator`选择原中点、
完整端点BE或保守离散力加端点摩擦。记录完整质量动量与各接触/约束冲量、实际
接受dt、算法反力采样方式和数值功。端点摩擦的可选能量字段
`friction_time_defect_n_mm`在能量门、累计绝对误差及保存态审查中均计入，不作为
摩擦或材料耗散。独立弦积分与生产时间公式的差是时间误差，不能改称求积误差。

`--accepted-index`只允许取已完整审查父路径中的真实已接受态；条件父路径还须
同源码、已完成窗口与结果哈希绑定的双审查。该能力不允许给未完成窗口改状态、
跨版本移植历史或将条件裂段当作已认证起裂。所有输出保持独立目录和状态哈希，
原完整体—视频接口与UI默认不变。


## 断裂路线结果资格补充（2026-10-31）

研究入口`run_fracture_route`结果分别记录`preexisting_connected_length_mm`、
`new_connected_failed_length_mm`、`model_activation_occurred`、
`activation_witness_verified`、`blade_contacted_strict_crack_face`、
`blade_contacted_strict_new_face`、`physical_initiation_prediction_validated`。
不再把输入预裂统称surface_connected或把模型释放称initiation_predicted。
激活见证由独立审查sidecar绑定result SHA256给资格，生产文件不追改为已审查。
只有原顶面/角点接触不得升级为严格内部裂面接触；初始预裂内接触也不证明新增
裂纹增长或完整材料起裂。2 mm、完整事件、能量/时间/网格、实验预测逐项独立。
原始拒绝态按签名有界保存，不导出为已接受物理路径。条件模型转换有独立schema
及history_committed=false，不能被比较层拼接为生产后缀。

### 第八轮条件耦合接触窗口

`python -m tools.run_coupled_contact`明确标记`conditional_comparison=true`和
`production_continuation=false`；只允许纯预裂、固定共同窗口及预登记时间步。
其`solve_tolerance_n`是可收紧的求根目标，`physical_acceptance_n=1e-4`独立保留。
父态、旧生产源码、配置和独立审查的SHA必须匹配；换积分器的条件结果不得接入
旧生产series.qualified。`audit_coupled_contact`重新装配动量和功，逐态重建内部
接触并报告首次进入区间。`report_coupled_contact`比较共同绝对时刻，不对齐事件。
净能量余项、绝对数值项（含方程残量功）、窗口完成、进入和时间资格分别保存。
未测得拒绝量的`worst`可为null；下游不能再无条件解引用或称首条为最严重。

### 受限的全域条件BE事件模式

`tools.run_cohesive_cut`仅在v3、0°、prescribed_seam＋finite_faces配置显式给出`event`时启用；
默认QS不改变。`role=pilot|window`、`source_kind=qs_condition|dynamic_seed`、`dt_s`、`duration_s`、
密度及其假设身份、固定`epsilon_v_mm_s=.0004`和源result/audit SHA、源index必须登记。
QS条件起点仅.300 mm/.295 mm差分速度；先导h=.001且≤.2 s，动态种子窗口h=1e-5或5e-6且≤.005 s。
源完整请求前缀和逐态SHA必须合格；QS producer绑定固定Git对象，动态种子要求数值文件完全同源。
这不是普通resume；后者在复制状态前必须核实audit通过且覆盖全部请求态。

输出沿用result/audit/curves/energy_ledger，新增`conditional_initialization`、`initial_state.npz`与逐态`event`。
初态标为conditional_initialization_only，不计接受步；production_continuation=false，保留原来源与初始能量。
检查点增加velocity/previous_velocity、event_time/previous_event_time、密度与实际摩擦速度尺度。
独立审查交叉核对真实时间、刀具运动、速度、A/κ和累积耗散；原拒绝态另存，不能追加为接受尾段。
`accepted_prefix_audited`只表示逐步力/几何/历史合格；`completed_window`只表示到达请求终点。
`physical_event_qualified=false`默认保留，必须依据共同时间的运动/事件/能量分配另行研究判断，不能由代数闭合自动授予。
