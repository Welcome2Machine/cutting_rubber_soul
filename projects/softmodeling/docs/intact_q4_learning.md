# 从材料点到接受态的有限元讲义

## 问题和记号

一把刚性双刃刀以规定速度竖直下降，压入底面固定、表面倾斜的橡胶。已知量是刀位。采用等温、准静态分析，惯性力忽略。待求量是橡胶各自由节点的位移，刀具反力由平衡解反算。橡胶有黏弹性，刀具与橡胶之间有摩擦，因此同一刀位还必须指明到达它的加载历史。下文沿一次加载步推导。A/R20 指 A 型双刃及半径 20 µm 的对称刀鼻。下文采用这六条轨迹实际使用的平面应变、共节点四边形和接触设置，数值源码固定于 `f90f474`。[研究工况与输入](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/researchtopic/research_prototype_task.md) · [评审稿与原理图](intact_q4_methods.md)

| 计算发生在哪里 | 此时已知 | 此步要求得 |
|---|---|---|
| 一个材料积分点 | 本次候选变形、上一接受步的材料内部变量、本步真实历时 | 应力、应力对变形的导数和待提交的内部变量 |
| 一个单元及整个试样 | 四个节点的位置、各积分点的应力 | 各节点的材料内力，再叠加接触与摩擦贡献 |
| 一个真实加载步 | 上一接受态、新刀位和物理约束 | 自由节点达到力平衡、整个加载路径安全的新状态 |

长度用 mm，时间用 s，力用 N。$1\,\mathrm{MPa}=1\,\mathrm{N/mm^2}$，能量用 N·mm，单位参考体积的能量用 N·mm/mm³，与 MPa 同量纲。粗体表示向量或矩阵，上标 $\mathsf T$ 表示转置，$^{-1}$ 表示逆，$^{-\mathsf T}$ 表示逆的转置。$\det$ 表示行列式，$\operatorname{tr}$ 表示矩阵对角元素之和，$\ln$ 和 $\exp$ 分别表示自然对数及其反函数。$\Delta$ 是两个状态的有限差，$\mathrm d$ 在微分中表示无穷小变化，变量上的点表示对真实时间求导。

用 $n$ 标记上一个已接受的真实加载步，$n+1$ 标记本步目标。$k$ 标记在同一刀位下的全局非线性迭代，$m$ 标记在同一材料点内的局部迭代。两种迭代都可以重复多次，材料时钟只在提交新的真实加载步时向前走。

## 一　材料本构与空间离散

### 1.1 从两个材料点的位置得到变形梯度

用 $\mathbf X$ 表示一个材料点的参考位置，$\mathbf x(\mathbf X,t)$ 表示它在真实时刻 $t$（s）的当前位置，二者单位均为 mm。位移为 $\mathbf u=\mathbf x-\mathbf X$。在参考态取相邻的两个材料点，其间的微小连线为 $\mathrm d\mathbf X$。将当前位置在第一个点附近作一阶展开，当前连线的第 $i$ 个分量满足

$$
\mathrm dx_i=\sum_{j=1}^{3}\frac{\partial x_i}{\partial X_j}\,\mathrm dX_j .
$$

因此把三个方向的导数排成矩阵，定义**变形梯度** $\mathbf F$。$i$ 是当前方向，$j$ 是参考方向，两者均取 1、2、3。$\mathbf I_3$ 是 $3\times3$ 单位矩阵，$\nabla_X$ 表示对参考位置求梯度。由 $\mathbf x=\mathbf X+\mathbf u$ 得到

$$
F_{ij}=\frac{\partial x_i}{\partial X_j},\qquad
\mathbf F=\mathbf I_3+\nabla_X\mathbf u,\qquad
\mathrm d\mathbf x=\mathbf F\,\mathrm d\mathbf X .
$$

分子和分母都是长度，因此 $\mathbf F$ 无量纲。三个参考方向上的短向量围成一个小平行六面体，行列式给出其有向体积的倍率。记参考体积为 $\mathrm dV_0$、当前体积为 $\mathrm dV$，则

$$
J=\det\mathbf F,\qquad \mathrm dV=J\,\mathrm dV_0 .
$$

$J=1$ 表示局部保体积，伸长和剪切仍可发生。$J=0$ 表示局部体积塌缩，$J<0$ 表示定向翻转。连续加载要求 $J>0$。

本模型的第 1、2 方向对应实验室水平 $x$ 和竖直 $z$，第 3 方向为面外方向。二维平面应变假设令面外位移为零，面内位移沿面外方向均匀。记 $\mathbf F_2$ 为 $\mathbf F$ 的面内 $2\times2$ 子矩阵，则

$$
\mathbf F=
\begin{pmatrix}F_{11}&F_{12}&0\\F_{21}&F_{22}&0\\0&0&1\end{pmatrix},
\qquad J=F_{11}F_{22}-F_{12}F_{21}=\det\mathbf F_2 .
$$

面外总伸长固定为 1，维持该约束可以产生面外应力。下列材料公式的迹、体积和三个主伸长都按三维定义计算。面外参考宽度记作 $B=20$ mm，用于将截面积分换算为整宽试样的力和能量。

### 1.2 用小剪切实验理解两个剪切模量和一个时间尺度

设一小块橡胶受到均匀、足够小的剪切，工程剪应变为 $\gamma$（无量纲）。模型中有两条并联的剪切支路。并联意味着两条支路经历相同的 $\gamma$，总剪应力等于两支路剪应力之和。平衡支路是一只剪切模量为 $G_\infty$ 的弹簧，产生剪应力 $G_\infty\gamma$。另一条是 Maxwell 支路，其弹簧的剪切模量为 $G_v$，黏性元件的剪切黏度为 $\eta_s$（MPa·s）。

同一串联支路内，两个元件承担相同的剪应力 $s_v$。定义弹簧的剪应变 $\gamma_e$ 和黏性元件的剪应变 $\gamma_v$，均无量纲。串联关系、弹簧律和黏性律依次给出

$$
\gamma=\gamma_e+\gamma_v,\qquad s_v=G_v\gamma_e,\qquad
s_v=\eta_s\dot\gamma_v .
$$

从无应力状态瞬时施加小剪应变 $\gamma_0>0$，然后保持。瞬间黏性元件来不及产生有限应变，故 $s_v(0^+)=G_v\gamma_0$，$0^+$ 表示刚加载完。保持阶段 $\dot\gamma=0$，于是 $\dot\gamma_e=-\dot\gamma_v=-s_v/\eta_s$。对弹簧律求导并定义松弛时间 $\tau_r=\eta_s/G_v$（s），得到

$$
\dot s_v=G_v\dot\gamma_e=-s_v/\tau_r,\qquad
\int_{s_v(0^+)}^{s_v(t)}\frac{\mathrm ds}{s}=-\int_0^t\frac{\mathrm dt'}{\tau_r}=-t/\tau_r .
$$

左侧 $s$ 是积分用的应力变量，右侧 $t'$ 是积分用的时间变量。对等式取指数，再加上恒定的平衡支路剪应力，得到小应变松弛模量 $G(t)$，即总剪应力除以施加的 $\gamma_0$。

$$
s_v(t)=G_v\gamma_0\exp(-t/\tau_r),\qquad
G(t)=G_\infty+G_v\exp(-t/\tau_r).
$$

本批取 $G_\infty=0.1064$ MPa、$G_v=0.9424$ MPa、$\tau_r=1.7$ s。瞬时剪切模量 $G_0=G_\infty+G_v=1.0488$ MPa，$\eta_s=1.60208$ MPa·s。在 $t=\tau_r$ 时，$G(t)=0.1064+0.9424/\exp(1)=0.45309$ MPa。恒定大变形压入下的接触面积和应变场均可随时间改变，刀具反力需通过整个边值问题求出。

![并联平衡支路与串联 Maxwell 支路，以及阶跃小剪应变后的理论剪切松弛曲线。][q4-material]

体积变化由独立的弹性体积模量 $K=23.3433333$ MPa 控制。为理解其数量级，令 $E_\mathrm{lin}$ 为选定小应变极限下的杨氏模量，$\nu$ 为该极限下的泊松比，$G$ 为同一极限下的剪切模量。各向同性线弹性给出 $E_\mathrm{lin}=2G(1+\nu)=3K(1-2\nu)$。展开等号两侧、移项得 $(2G+6K)\nu=3K-2G$，所以 $\nu=(3K-2G)/[2(3K+G)]$。代入 $G_0$ 和 $G_\infty$ 分别得到 0.47787 和 0.49772。后一个值说明长期剪切较软而体积压缩仍较难。上述数值是本批各工况共用的条件性材料输入，针对这批试样的独立标定仍待完成。[本批材料参数与工况](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/researchtopic/research_prototype_task.md)

### 1.3 将两条支路写成有限变形储能

**第一步，描述可恢复变形。** 平衡支路感受总变形，其左 Cauchy–Green 张量为 $\mathbf b=\mathbf F\mathbf F^\mathsf T$。这是一个无量纲对称矩阵，三个特征值为总主伸长 $\lambda_i$ 的平方，$i=1,2,3$。Maxwell 支路引入中间构形，将总变形分解为 $\mathbf F=\mathbf F_e\mathbf F_v$。从右向左读，$\mathbf F_v$ 表示参考态到中间构形的黏性变形，$\mathbf F_e$ 表示中间构形到当前态的可恢复变形。两者都无量纲。这里采用偏应力驱动的等容黏性流动，$\det\mathbf F_v=1$，所以 $\det\mathbf F_e=J$。

代码在每个积分点保存逆黏性度量 $\mathbf A$。由 $\mathbf C_v=\mathbf F_v^\mathsf T\mathbf F_v$ 得 $\mathbf A=\mathbf C_v^{-1}=\mathbf F_v^{-1}\mathbf F_v^{-\mathsf T}$。初态取 $\mathbf A=\mathbf I_3$。由 $\mathbf F_e=\mathbf F\mathbf F_v^{-1}$ 可直接得到 Maxwell 弹性支路的左张量

$$
\mathbf b_e=\mathbf F_e\mathbf F_e^\mathsf T
 =\mathbf F\mathbf F_v^{-1}\mathbf F_v^{-\mathsf T}\mathbf F^\mathsf T
 =\mathbf F\mathbf A\mathbf F^\mathsf T .
$$

因此，同一 $\mathbf F$ 配上不同历史的 $\mathbf A$，一般会得到不同应力。乘法分解和内部变量更新采用有限黏弹性理论的思路。项目材料核也参考了 Dammaß 等对平衡与非平衡储能的处理。本批具体选用一个等容 Maxwell 支路及独立弹性体积项，损伤演化处于关闭状态。[Reese 与 Govindjee 的有限黏弹性原文](https://giref.ulaval.ca/~deteix/bois/documents_references/article4.pdf) · [Dammaß 等的有限变形材料框架，§2.2](https://doi.org/10.1007/s00466-023-02310-1)

**第二步，分离形状与体积。** 三个主伸长的乘积等于 $J$。令 $\bar\lambda_i=J^{-1/3}\lambda_i$，则三个 $\bar\lambda_i$ 的乘积为 1，保留了改变形状的部分。平方后 $\sum_i\bar\lambda_i^2=J^{-2/3}\sum_i\lambda_i^2=J^{-2/3}\operatorname{tr}\mathbf b$。Maxwell 弹性支路也有体积比 $J$，同样处理后只需将 $\mathbf b$ 换为 $\mathbf b_e$。

**第三步，选择储能函数。** Ogden 模型用主伸长的幂来写各向同性弹性储能。本实现的一项写作 $(m_{\mathrm O}/\alpha_{\mathrm O})(\sum_{i=1}^3\bar\lambda_i^{\alpha_{\mathrm O}}-3)$。$m_{\mathrm O}$ 是应力量纲的系数，$\alpha_{\mathrm O}$ 是无量纲指数，减去 3 使未变形态的储能为零。可用小变形决定系数与剪切模量的关系。取三个等容主伸长为 $\exp(a),\exp(-a),1$，$a$ 是很小的无量纲对数伸长。展开指数，有 $\exp(\alpha_{\mathrm O}a)+\exp(-\alpha_{\mathrm O}a)-2\simeq\alpha_{\mathrm O}^2a^2$，两项的一阶部分抵消。于是这项储能的小变形近似为 $m_{\mathrm O}\alpha_{\mathrm O}a^2$。同一变形的线弹性主应变近似为 $a,-a,0$，体积应变为零，故剪切储能为 $G[a^2+(-a)^2]=2Ga^2$。比较系数得到 $G=m_{\mathrm O}\alpha_{\mathrm O}/2$。

本批两支路都取 $\alpha_{\mathrm O}=2$，因此 $m_{\mathrm O}=G$，一条支路的等容储能简化为 $(G/2)(\sum_i\bar\lambda_i^2-3)$。这也是等容 neo-Hookean 形式。体积部分选取 $(K/2)(J-1)^2$，它在 $J=1$ 处取零，且对 $J$ 的导数为 $K(J-1)$。将三项相加，每单位参考体积的可恢复储能 $W$ 为

$$
W=\frac{G_\infty}{2}\big(J^{-2/3}\operatorname{tr}\mathbf b-3\big)
 +\frac K2(J-1)^2
 +\frac{G_v}{2}\big(J^{-2/3}\operatorname{tr}\mathbf b_e-3\big).
$$

若初态只作刚体转动，$\mathbf F\mathbf F^\mathsf T=\mathbf I_3$、$\mathbf A=\mathbf I_3$、$J=1$，三项均为零。这个代入检查解释了等容因子和常数项的作用。Ogden 的工作提供了主伸长储能形式，本项目的可压缩体积势、支路数和参数来自当前模型选择。[Ogden 的主伸长储能原文](https://doi.org/10.1098/rspa.1972.0026) · [项目储能实现](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/mechanics/finite_strain.py#L49)

### 1.4 从储能求应力，再选择适合积分的应力量

保持当前内部变量 $\mathbf A$ 固定，对 $W$ 作一个无穷小变形 $\mathrm d\mathbf F$。定义第一类 Piola–Kirchhoff 应力 $\mathbf P$ 使 $\mathrm dW=\mathbf P:\mathrm d\mathbf F$。冒号表示对应分量逐项相乘后求和。$\mathbf P$ 将参考面积上的方向映为当前方向上的力，适用于参考构形上的内力积分。

为同时处理两条剪切支路，引入临时记号 $\mathbf M$。平衡支路取 $\mathbf M=\mathbf I_3$、$G=G_\infty$，Maxwell 支路取 $\mathbf M=\mathbf A$、$G=G_v$。两种 $\mathbf M$ 都对称。令 $I_M=\operatorname{tr}(\mathbf F\mathbf M\mathbf F^\mathsf T)$。乘积求导时，$\mathbf F$ 和 $\mathbf F^\mathsf T$ 各贡献一项，两项相等。因此

$$
\mathrm d I_M=2(\mathbf F\mathbf M):\mathrm d\mathbf F,\qquad
\mathrm dJ=J\mathbf F^{-\mathsf T}:\mathrm d\mathbf F,\qquad
\mathrm d(J^{-2/3})=-\tfrac23 J^{-2/3}\mathbf F^{-\mathsf T}:\mathrm d\mathbf F .
$$

第二式为行列式的微分，来自对 $\det\mathbf F$ 的每个矩阵元素求导得到余子式矩阵 $J\mathbf F^{-\mathsf T}$。第三式来自幂函数求导，再代入第二式。对乘积 $J^{-2/3}I_M$ 分别求导，收集乘在 $\mathrm d\mathbf F$ 前的矩阵，得到一条剪切支路与体积项各自的应力

$$
\mathbf P_M=GJ^{-2/3}\left(\mathbf F\mathbf M-\frac{I_M}{3}\mathbf F^{-\mathsf T}\right),\qquad
\mathbf P_\mathrm{vol}=K(J-1)J\mathbf F^{-\mathsf T}.
$$

将两支 $\mathbf P_M$ 与 $\mathbf P_\mathrm{vol}$ 相加得到总 $\mathbf P$。右乘 $\mathbf F^\mathsf T$ 时，$\mathbf F\mathbf M\mathbf F^\mathsf T$ 分别成为 $\mathbf b$、$\mathbf b_e$，并有 $\mathbf F^{-\mathsf T}\mathbf F^\mathsf T=\mathbf I_3$。定义任一 $3\times3$ 方阵 $\mathbf T$ 的偏量 $\operatorname{dev}\mathbf T=\mathbf T-(\operatorname{tr}\mathbf T/3)\mathbf I_3$，即去掉均匀的球形部分。于是总 Kirchhoff 应力 $\boldsymbol\tau$ 和按当前面积定义的 Cauchy 应力 $\boldsymbol\sigma$ 满足

$$
\begin{aligned}
\boldsymbol\tau=\mathbf P\mathbf F^\mathsf T
 &=J^{-2/3}\!\left(G_\infty\operatorname{dev}\mathbf b+
                     G_v\operatorname{dev}\mathbf b_e\right)
    +KJ(J-1)\mathbf I_3,\\
\boldsymbol\sigma&=\boldsymbol\tau/J,\qquad
\mathbf P=\boldsymbol\tau\mathbf F^{-\mathsf T}.
\end{aligned}
$$

三种应力均用 MPa，区别在于面积和方向的参照构形。$\mathbf P$ 的面内块用于单元内力，$\boldsymbol\sigma$ 用于描述当前构形的应力场。粗体 $\boldsymbol\tau$ 是应力张量，带下标的标量 $\tau_r$ 是以秒计的松弛时间。

### 1.5 一个积分点如何从上一步走到本步

**先固定父态与时间。** 已知上一接受态的内部变量 $\mathbf A_n$、本步候选变形 $\mathbf F$ 和本步真实历时 $\Delta t>0$。暂时锁住黏性变形，计算假设本步还来不及松弛的弹性试算张量 $\mathbf b_e^\mathrm{tr}$。上标 $\mathrm{tr}$ 在此表示试算，与取迹的运算符 $\operatorname{tr}$ 含义不同。

$$
\mathbf b_e^\mathrm{tr}=\mathbf F\mathbf A_n\mathbf F^\mathsf T .
$$

**再找试算主方向。** 对这个对称正定矩阵作特征分解。记 $\rho_i>0$ 为第 $i$ 个特征值，$\mathbf m_i$ 为相应单位特征向量。$\rho_i$ 是试算主伸长的平方，$\sqrt{\rho_i}$ 为伸长本身，故试算主对数伸长为 $e_i^\mathrm{tr}=\ln(\sqrt{\rho_i})=\tfrac12\ln\rho_i$。在各向同性支路中，松弛修正在这些试算主方向上求解。面外方向同样保留。

**写出松弛后的主偏应力。** 记 $e_i$ 为本步末待求的弹性主对数伸长，$\bar e=(e_1+e_2+e_3)/3$。从每个主伸长去掉体积因子，在对数中等价于减去 $\bar e$。因此 $v_i=\exp[2(e_i-\bar e)]$ 是第 $i$ 个等容弹性主伸长的平方，$\bar v=(v_1+v_2+v_3)/3$。$v_i$ 表示大小，单位向量 $\mathbf m_i$ 给出对应方向。由 1.4 节的偏量公式，Maxwell 支路三个主偏应力为

$$
q_i=G_v(v_i-\bar v),\qquad \sum_{i=1}^3 q_i=0 .
$$

**把流动速率变成本步方程。** 模型取与主偏应力成正比的黏性流动速率 $q_i/(2G_v\tau_r)$，单位为 s⁻¹。系数中的 2 对应张量剪应变与工程剪应变的换算，使小剪切极限的时间常数回到 1.2 节的 $\tau_r$。试算值已计入本步施加的总变形，随后黏性流动使弹性主对数伸长减少。采用后向 Euler，即用**步末**的速率乘以整个真实历时。定义 $c_t=\Delta t/(2G_v\tau_r)$，单位为 MPa⁻¹。三条局部残差方程为

$$
e_i=e_i^\mathrm{tr}-c_t q_i(\mathbf e),\qquad
R_i^e(\mathbf e)=e_i-e_i^\mathrm{tr}+c_t q_i(\mathbf e)=0 .
$$

其中 $\mathbf e=(e_1,e_2,e_3)^\mathsf T$，$R_i^e$ 无量纲。$q_i$ 通过平均值依赖所有三个 $e_j$，所以三个未知数要一起求解。

**展开局部 Newton 修正。** 以 $\mathbf e^{(0)}=\mathbf e^\mathrm{tr}$ 为初值。在第 $m$ 次局部迭代，以 $\Delta\mathbf e$ 表示对 $\mathbf e^{(m)}$ 的修正。Kronecker 符号 $\delta_{ij}$ 在 $i=j$ 时为 1，其余为 0。由 $\partial\bar e/\partial e_j=1/3$ 开始逐项求导，得到

$$
\begin{aligned}
\frac{\partial v_i}{\partial e_j}&=2v_i(\delta_{ij}-1/3),\\
\frac{\partial\bar v}{\partial e_j}
 &=\tfrac13\sum_{i=1}^3 2v_i(\delta_{ij}-1/3)=\tfrac23(v_j-\bar v),\\
H^e_{ij}=\frac{\partial R_i^e}{\partial e_j}
 &=\delta_{ij}+2c_tG_v\left[v_i(\delta_{ij}-1/3)-(v_j-\bar v)/3\right].
\end{aligned}
$$

$\mathbf H^e$ 是局部方程的无量纲导数矩阵。以一阶展开 $R_i^e(\mathbf e^{(m)}+\Delta\mathbf e)\simeq R_i^e(\mathbf e^{(m)})+\sum_j H^e_{ij}\Delta e_j$ 逼近目标零点。解 $\mathbf H^e\Delta\mathbf e=-\mathbf R^e$，更新 $\mathbf e$，重算 $v_i,q_i,R_i^e$。代码对过大的单次修正作限幅。平面应变中面外**总**对数伸长已固定为零，实现复用的局部系统还带有这个已知量的约束行。消去该行即得上面的三个材料未知数。

**回到原坐标，生成候选历史。** 令 $\mathbf V$ 的三列分别为 $\mathbf m_1,\mathbf m_2,\mathbf m_3$，$\operatorname{diag}(\cdot)$ 表示以给定数值为对角元的矩阵。收敛的 $\exp(2e_i)$ 给出了修正后的弹性左张量的特征值，故

$$
\mathbf b_e=\mathbf V\,\operatorname{diag}\!\big(\exp(2e_1),\exp(2e_2),\exp(2e_3)\big)\mathbf V^\mathsf T,
\qquad \mathbf A_*=\mathbf F^{-1}\mathbf b_e\mathbf F^{-\mathsf T}.
$$

星号表示待验收的候选值。将三条 $R_i^e=0$ 相加，利用 $\sum_iq_i=0$ 得 $\sum_i e_i=\sum_i e_i^\mathrm{tr}$。父态满足 $\det\mathbf A_n=1$，因此 $\det\mathbf b_e^\mathrm{tr}=J^2$，其三个主对数伸长之和为 $\ln J$。于是 $\det\mathbf b_e=\exp(2\sum_i e_i)=J^2$，继而 $\det\mathbf A_*=\det\mathbf b_e/J^2=1$。这解释了验收时检查单位行列式的依据。$F_{33}=1$ 约束的是总变形，$A_{*,33}$ 仍可随黏性历史改变。

**从应力得到耗散与切线。** 单位参考体积的黏性耗散率 $\mathcal D_v$ 是支路主偏应力乘以相应黏性流动速率之和。将速率代入得

$$
\mathcal D_v=\sum_{i=1}^{3}q_i\frac{q_i}{2G_v\tau_r}
   =\frac{\sum_i q_i^2}{2G_v\tau_r}\geq0 .
$$

$\mathcal D_v$ 单位为 MPa/s。步末 $\mathcal D_v$ 乘 $\Delta t$ 和积分点参考体积即得该点的离散耗散能。材料求解用的局部增量势另含黏性更新的二次项 $(G_v\tau_r/\Delta t)\sum_i(e_i-e_i^\mathrm{tr})^2$。代入 $e_i-e_i^\mathrm{tr}=-c_t q_i$，这个二次项化为 $\Delta t\,\mathcal D_v/2$。因此增量势密度为 $W+\Delta t\,\mathcal D_v/2$。能量收支分别使用可恢复储能 $W$ 和耗散增量 $\Delta t\,\mathcal D_v$。

全局求解还需要**算法切线**，即从相同父态和相同 $\Delta t$ 出发，略微改变 $\mathbf F$ 后应力的变化率。在局部平衡点微分 $\mathbf R^e=\mathbf 0$，得 $\mathbf H^e\,\mathrm d\mathbf e=\mathrm d\mathbf e^\mathrm{tr}$。因此一次小的变形变化会依次改变试算主伸长、修正主伸长、主应力以及一般情形下的主方向。把这些变化带回 $\mathbf P=\boldsymbol\tau\mathbf F^{-\mathsf T}$，就得到面内算法切线 $\mathbb C_{iI jL}=\mathrm dP_{iI}/\mathrm dF_{jL}$。这里 $i,j$ 是当前面内方向，$I,L$ 是参考面内方向，均取 1 或 2，$\mathbb C$ 单位为 MPa。[材料返回、耗散及切线的实现](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/mechanics/finite_strain.py#L243)

### 1.6 手算一个材料点的松弛与应力

以下是均匀变形的教学算例。取初态 $\mathbf A_n=\mathbf I_3$、$\Delta t=0.0125$ s、$\mathbf F=\operatorname{diag}(1.10,1/1.10,1)$。三个分量依次对应水平、竖直和面外方向。沿 $x$ 拉长 10%，沿 $z$ 相应缩短，故 $J=1$。$\mathbf b_e^\mathrm{tr}$ 的三个特征值为 $1.10^2,1/1.10^2,1$。依照这个轴序，试算主对数伸长为 $(0.09531018,-0.09531018,0)$。

1. 用本批参数得到 $c_t=0.0125/(2\times0.9424\times1.7)=0.00390118$ MPa⁻¹。初始迭代的 $\bar e=0$，故 $v_1=1.21$、$v_2=0.82644628$、$v_3=1$。从每个 $v_i$ 减去三者的平均，再乘 $G_v$，得 $\mathbf q=(0.186455,-0.175006,-0.011449)$ MPa。
2. 初始 $\mathbf e=\mathbf e^\mathrm{tr}$，局部残差只有 $c_t\mathbf q$。第一分量为 $0.00390118\times0.186455=0.00072739$。按 1.5 节的矩阵求修正，各次结果列于下表。$\lVert\mathbf R^e\rVert_\infty=\max_i|R_i^e|$ 是三个局部残差分量中的最大绝对值。

以第一次修正为例，将三个 $v_i$ 代入 $H^e_{ij}$，得下列矩阵。解这个三元线性方程，把求得的修正加在试算值上，即得表中的第 1 行。

$$
\mathbf H^e\simeq
\begin{pmatrix}
1.00544644&-0.00251053&-0.00293591\\
-0.00251053&1.00450636&-0.00199583\\
-0.00293591&-0.00199583&1.00493174
\end{pmatrix},
\qquad
\Delta\mathbf e=-(\mathbf H^e)^{-1}c_t\mathbf q
\simeq\begin{pmatrix}-0.000721634\\0.000677950\\0.000043684\end{pmatrix}.
$$

| 局部迭代 $m$ | $e_1$ | $e_2$ | $e_3$ | $\lVert\mathbf R^e\rVert_\infty$（无量纲） |
|---:|---:|---:|---:|---:|
| 0 | 0.095310180 | −0.095310180 | 0 | $7.27\times10^{-4}$ |
| 1 | 0.094588546 | −0.094632230 | 0.000043684 | $2.47\times10^{-9}$ |
| 2 | 0.094588544 | −0.094632230 | 0.000043686 | $<10^{-16}$ |

3. 此例主方向与坐标轴重合，故 $A_{*,ii}=\exp(2e_i)/F_{ii}^2$。三个对角值为 $0.99855777,1.00135682,1.00008738$，其乘积按未舍入值为 1。第三个值直接显示了面外材料历史的演化。
4. 将候选 $\mathbf b_e$ 与 $\mathbf b=\operatorname{diag}(1.21,0.82644628,1)$ 代入 1.4 节。体积应力项因 $J=1$ 消失，得到 $P_{11}=0.1873003$ MPa、$P_{22}=-0.2128935$ MPa、$P_{33}=-0.0124908$ MPa，非对角分量为零。1.8 节用这组应力计算节点内力。

### 1.7 Q4 如何把四个节点的位置变成积分点的变形

**从一条线开始。** 用自然坐标 $\xi\in[-1,1]$ 标记一条参考线，左端的线性权重为 $(1-\xi)/2$，右端的为 $(1+\xi)/2$。二者之和为 1。再引入第二个自然坐标 $\eta\in[-1,1]$，上下方向采用同样的权重。四边形第 $a$ 个角点的自然坐标记作 $(\xi_a,\eta_a)$，$a=1,2,3,4$ 按逆时针依次对应 $(-1,-1),(1,-1),(1,1),(-1,1)$。沿两个方向的权重相乘得到该节点的**形函数**

$$
N_a(\xi,\eta)=\tfrac14(1+\xi_a\xi)(1+\eta_a\eta),
\quad
\partial_\xi N_a=\tfrac{\xi_a}{4}(1+\eta_a\eta),
\quad
\partial_\eta N_a=\tfrac{\eta_a}{4}(1+\xi_a\xi).
$$

四个 $N_a$ 无量纲，和为 1。在节点自身取 1，在另外三节点取 0，在单元中心都取 $1/4$。每个方向分别为一次函数，乘积含 $\xi\eta$ 项，因此称为双线性四节点单元（Q4）。

**参考几何、当前几何和位移使用同一组权重。** 这个做法称为等参插值。以下几何式中的 $\mathbf X,\mathbf x,\mathbf u$ 均取面内两分量。$\mathbf X_a,\mathbf x_a,\mathbf u_a$ 是四个节点相应的列向量。

$$
\mathbf X=\sum_{a=1}^4N_a\mathbf X_a,\qquad
\mathbf x=\sum_{a=1}^4N_a\mathbf x_a,\qquad
\mathbf u=\sum_{a=1}^4N_a\mathbf u_a .
$$

令 $\boldsymbol\xi=(\xi,\eta)^\mathsf T$，$\nabla_{\xi}N_a=(\partial_\xi N_a,\partial_\eta N_a)^\mathsf T$。定义参考映射导数 $\mathbf H_0=\partial\mathbf X/\partial\boldsymbol\xi$、当前映射导数 $\mathbf H=\partial\mathbf x/\partial\boldsymbol\xi$，两者单位为 mm。逐项求导，再利用 $\mathrm d\mathbf x=\mathbf H\,\mathrm d\boldsymbol\xi$、$\mathrm d\boldsymbol\xi=\mathbf H_0^{-1}\mathrm d\mathbf X$，便得到面内变形梯度

$$
\mathbf H_0=\sum_a\mathbf X_a(\nabla_{\xi}N_a)^\mathsf T,\qquad
\mathbf H=\sum_a\mathbf x_a(\nabla_{\xi}N_a)^\mathsf T,\qquad
\mathbf F_2=\mathbf H\mathbf H_0^{-1}.
$$

同理，由 $\mathrm dN_a=(\nabla_{\xi}N_a)^\mathsf T\mathrm d\boldsymbol\xi$ 得参考位置上的梯度 $\nabla_XN_a=\mathbf H_0^{-\mathsf T}\nabla_{\xi}N_a$，单位为 mm⁻¹。将 $\mathbf x_a=\mathbf X_a+\mathbf u_a$ 代回，得到计算内力时使用的等价形式 $\mathbf F_2=\mathbf I_2+\sum_a\mathbf u_a(\nabla_XN_a)^\mathsf T$，$\mathbf I_2$ 为二阶单位矩阵。[Bathe 的等参单元讲义](https://ocw.mit.edu/courses/2-094-finite-element-analysis-of-solids-and-fluids-ii-spring-2011/resources/mit2_094s11_lec7/) · [Q4 形函数和参考导数实现](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/quadrilateral.py#L9)

**为什么是四个高斯点。** 在 $[-1,1]$ 上以两个对称点 $-a_\mathrm G,+a_\mathrm G$ 近似积分。两点等权，准确积分常数 1 要求每个权重为 1。准确积分 $\xi^2$ 要求 $2a_\mathrm G^2=\int_{-1}^1\xi^2\,\mathrm d\xi=2/3$，故 $a_\mathrm G=1/\sqrt3$。奇次项 $\xi,\xi^3$ 由对称性抵消。两个方向各取这两个点，共有四种组合。记 $p=1,\ldots,4$ 为积分点序号，$\boldsymbol\xi_p$ 为其自然坐标。由面积变换 $\mathrm dA_0=\det\mathbf H_0\,\mathrm d\xi\,\mathrm d\eta$，第 $p$ 个积分点贡献的参考体积权重为 $V_p=B\det\mathbf H_0(\boldsymbol\xi_p)$（mm³）。这里 $\det\mathbf H_0$ 的单位是 mm²，材料体积比 $J=\det\mathbf H/\det\mathbf H_0$ 则无量纲。四点积分用于逼近一般非线性应力场的积分，每点有自己的 $\mathbf A_n$。

**如何从刀下细格过渡到基座与远端。** 沿初始顶面从左端量取坐标 $S$，下刀处 $S_0=7$ mm。细格目标区沿 $S$ 向两侧各延伸 0.4 mm，距顶面向内厚 0.025 mm。令 $h_\mathrm{tip}$ 为刀下目标边长，$\ell_s,\ell_n$ 分别为一个待细分方格到该目标区的切向、法向最近距离（mm），在相应方向重叠时取零。该处的目标边长为 $h_\mathrm{tip}+0.65\max(\ell_s,\ell_n)$。方格过大时沿两个方向各三等分，再平衡邻域使相邻原始方格边长比不超过 3。三条细边通过四个凸四边形接到一条粗边，交界两侧使用同一组节点，位移插值连续。

![共节点的三细边接一粗边模板及 Q4 的四个角点和四个高斯点。][q4-mesh]

Q1、Q2 是两档尺寸的名称，插值阶次相同。两档基座格边长分别为 1.250 和 0.625 mm，最细格是对应基座格的 $1/3^5$，即 5.144 和 2.572 µm。Q1 有 2,426 个单元、9,704 个材料积分点，Q2 有 6,673 个单元、26,692 个材料积分点。高斯点决定应力积分与材料历史的取值位置。角点承担的几何检验见 2.5 节。[共节点过渡模板](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/quadrilateral.py#L53)

### 1.8 应力怎样回到节点，并形成全体自由节点的平衡方程

**为何对虚位移作功能检验力平衡。** 试样没有体力，在参考域内部的准静态平衡写作 $\sum_{I=1}^2\partial P_{iI}/\partial X_I=0$，$i$ 分别取两个面内方向。它表示一个微小材料块各面传入、传出的第 $i$ 方向力相抵。对每一行，乘上允许的微小位移分量 $\widetilde u_i$，再对参考截面 $\Omega_0$ 积分。固定一对方向 $i,I$，乘积求导给出

$$
\widetilde u_i\,\frac{\partial P_{iI}}{\partial X_I}
=\frac{\partial(\widetilde u_i P_{iI})}{\partial X_I}
 -P_{iI}\frac{\partial\widetilde u_i}{\partial X_I}.
$$

对 $i,I$ 求和并利用散度定理，右边第一项的面积积分变成外边界 $\partial\Omega_0$ 上的积分。令 $\mathbf n_0$ 为参考外单位法向，$\mathrm dL_0$ 为参考边长微元（mm），$\mathbf t_0=\mathbf P_2\mathbf n_0$ 为单位参考面积上的面力（N/mm²），$\mathbf P_2$ 是 $\mathbf P$ 的面内块。左边为零，移项并乘试样宽度 $B$ 得

$$
B\int_{\Omega_0}\mathbf P_2:\nabla_X\widetilde{\mathbf u}\,\mathrm dA_0
 =B\int_{\partial\Omega_0}\widetilde{\mathbf u}^\mathsf T\mathbf t_0\,\mathrm dL_0 .
$$

两边单位均为 N·mm。连续体的平衡因而可以表述为材料内部的虚功等于边界力的虚功。这个积分表述称为弱式。分割截面成单元后，相邻单元在内边界的作用力互相抵消，整个截面的内力虚功可以对单元求和。

**取出每个节点虚位移的系数。** $\widetilde{\mathbf u}$ 是为检验平衡而设想的虚位移（mm），在已规定位置的节点上为零。平面应变使面外的虚位移梯度为零。记 $E$ 为单元编号，$\Omega_0^E$ 为该单元的参考截面，$\mathrm dA_0$ 为参考面积微元。材料内力的虚功 $\delta W_{\mathrm{int}}$（N·mm）为

$$
\delta W_{\mathrm{int}}
 =\sum_E B\int_{\Omega_0^E}\mathbf P_2:\nabla_X\widetilde{\mathbf u}\,\mathrm dA_0 .
$$

给定真实位移的平衡条件是，对每一种允许的虚位移，内力虚功都等于外力虚功。本批没有体力，橡胶自由边界上的外力来自接触。用 $\widetilde{\mathbf u}=\sum_a N_a\widetilde{\mathbf u}_a$ 代入上式，$\nabla_X\widetilde{\mathbf u}=\sum_a\widetilde{\mathbf u}_a(\nabla_XN_a)^\mathsf T$。双点积逐分量展开后，节点 $a$ 的项为 $\widetilde{\mathbf u}_a^\mathsf T\mathbf P_2\nabla_XN_a$。把各个虚位移的系数提出，并按 1.7 节的四点公式积分，得到**单元节点内力**

$$
\mathbf f^E_{a,\mathrm{int}}
 =B\int_{\Omega_0^E}\mathbf P_2\nabla_XN_a\,\mathrm dA_0
 \ \simeq\ \sum_{p=1}^4 V_{Ep}\,\mathbf P_{2,Ep}\,\nabla_XN_a(\boldsymbol\xi_p).
$$

下标 $Ep$ 表示在第 $E$ 个单元的第 $p$ 个积分点取值。右端单位为 mm³ × N/mm² × mm⁻¹ = N。各单元按共用节点编号，将同方向的内力相加，得到整个网格的 $\mathbf f_{\mathrm{int}}$。每个自由节点的两个虚位移分量都可独立取值，故内外力之差的**每个自由分量**都必须为零。受约束节点上的同一组系数用于计算支座或执行器载荷。

稍微改变节点 $b$ 在当前坐标方向 $j$ 的位移 $u_{bj}$，则 $F_{jL}$ 改变 $(\partial N_b/\partial X_L)\,\mathrm du_{bj}$。利用 1.5 节的切线 $\mathbb C$ 对内力再求一次导数，得到单元材料切线的一项

$$
\frac{\mathrm d f^E_{a i,\mathrm{int}}}{\mathrm d u_{b j}}
 =\sum_{p=1}^4 V_{Ep}\sum_{I,L=1}^{2}
 \frac{\partial N_a}{\partial X_I}\,
 \mathbb C_{iI jL}\,
 \frac{\partial N_b}{\partial X_L}.
$$

右端各梯度和切线均在 $Ep$ 取值，$i,j$ 是当前面内分量，$I,L$ 是参考面内分量。这一项的单位是 N/mm，表示改变一个节点位置会怎样改变另一个节点的内力。接触和摩擦还会贡献其各自的导数。[材料内力与切线的节点组装](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/material.py#L32) · [等参单元的虚功推导](https://ocw.mit.edu/courses/2-094-finite-element-analysis-of-solids-and-fluids-ii-spring-2011/resources/mit2_094s11_lec7/)

**完成 1.6 节的手算。** 参考正方形边长取 $h=1$ mm，四个节点依次在 $(0,0),(h,0),(h,h),(0,h)$。取 $X_1,X_2$ 为面内参考坐标，规定 $u_x=0.1X_1$、$u_z=(1/1.1-1)X_2$。形函数能准确插值这个线性位移，故四个积分点都有 $\mathbf F_2=\operatorname{diag}(1.1,1/1.1)$。配上相同的无历史初态和本步时间，每一点都给出 1.6 节的同一 $\mathbf P_2$。参考映射为 $\mathbf H_0=(h/2)\mathbf I_2$，各点体积权重为 $Bh^2/4=5$ mm³。

左下节点的 $N_1=(1-\xi)(1-\eta)/4$。因 $X_1=h(1+\xi)/2,\ X_2=h(1+\eta)/2$，链式法则给出其参考梯度的两个分量 $-(1-\eta)/(2h),-(1-\xi)/(2h)$。高斯点成对对称，四点的平均梯度为 $(-1/(2h),-1/(2h))^\mathsf T$。用总权重 $Bh^2$ 乘以这个平均梯度和该例的对角应力，得到

$$
\mathbf f^E_{1,\mathrm{int}}
 =-\frac{Bh}{2}\begin{pmatrix} P_{11}\\P_{22}\end{pmatrix}
 =\begin{pmatrix}-1.8730\\+2.1289\end{pmatrix}\ \mathrm N .
$$

由于 $\sum_a N_a=1$，四个节点的形函数梯度之和为零，该单元四个内力向量之和也为零。每个节点仍有各自的内力。若孤立地维持这块方形的指定拉伸，边界需要相应的外力。因此单元内力合力为零，仍须逐个自由分量检验平衡。

## 二　接触、增量求解与接受条件

### 2.1 从边界特征的距离到法向接触力

**先求几何距离。** 节点坐标按顺序堆叠成列向量 $\mathbf y$（mm），包含橡胶与刚性刀具的所有面内坐标。取一个顶点 $v$ 和一条由端点 $a,b$ 构成的非零长边，它们在候选构形中的位置分别为 $\mathbf x_v,\mathbf x_a,\mathbf x_b$。令 $\mathbf l=\mathbf x_b-\mathbf x_a$、$\mathbf h=\mathbf x_v-\mathbf x_a$。边上一点可写成 $\mathbf x_a+\beta\mathbf l$，无量纲参数 $\beta$ 的区间为 $[0,1]$。到顶点的距离平方为

$$
D(\beta)=(\mathbf h-\beta\mathbf l)^\mathsf T(\mathbf h-\beta\mathbf l),
\qquad D'(\beta)=-2\mathbf l^\mathsf T(\mathbf h-\beta\mathbf l).
$$

使导数为零得到无限直线上的投影参数。取到线段时，小于 0 的值取 0，大于 1 的值取 1，记此操作为 $\operatorname{clip}_{[0,1]}$。用 $c$ 标记当前特征对，最近点参数 $\beta_c$、分离向量 $\mathbf h_c$、间隙 $g_c$（mm）于是为

$$
\beta_c=\operatorname{clip}_{[0,1]}
 \frac{\mathbf l^\mathsf T\mathbf h}{\mathbf l^\mathsf T\mathbf l},
\qquad
\mathbf h_c=\mathbf h-\beta_c\mathbf l,\qquad
g_c=\lVert\mathbf h_c\rVert_2 .
$$

这里 $\lVert\cdot\rVert_2$ 表示分量平方和开方。当最近位置在端点，也会用到顶点–顶点特征，其距离直接取两点间距。算法在当前几何上建立刀具–橡胶及橡胶自接触的候选集，按 improved-max 规则组合顶点和边特征，以免重复累加同一小段边界的作用。

**再将距离转成储能和节点力。** $\delta=0.000125$ mm（0.125 µm）是屏障激活距离，$\kappa=6.6$ MPa 是屏障刚度参数。用无量纲距离平方 $y_c=g_c^2/\delta^2$，为每一个几何项定义截断对数屏障 $b$。离散法向势能为 $\Phi_N$（N·mm），其中 $B$ 是面外宽度，$w_c$ 是含特征组合修正的参考边界长度权重（mm）。

$$
b(y)=
\begin{cases}
 -(y-1)^2\ln y,&0<y<1,\\
 0,&y\geq1,
\end{cases}
\qquad
\Phi_N=\kappa B\delta\sum_c w_c b(y_c).
$$

当 $g_c\geq\delta$，该项能量及导数为零。当 $g_c$ 从正侧逼近零，$-\ln y_c$ 发散，逼近穿透会受到越来越强的排斥。$g_c>0$ 与 $g_c<\delta$ 可以同时成立，此时表面仍有正间隙，已存在法向载荷。$\kappa B\delta w_c$ 的单位为 N·mm。对 $b$ 用乘积法则，再对 $y_c$ 求导，便得到单项未乘长度权重的法向载荷尺度 $\lambda_c^N$（N/mm）

$$
b'(y)=-2(y-1)\ln y-\frac{(y-1)^2}{y}\quad(0<y<1),\qquad
\frac{\mathrm dy_c}{\mathrm dg_c}=\frac{2g_c}{\delta^2},\qquad
\lambda_c^N=-\kappa B\delta\,b'(y_c)\frac{2g_c}{\delta^2}.
$$

例如 $g_c=\delta/2$ 时，$y_c=1/4$、$b(y_c)=0.77979$、$b'(y_c)=-4.32944$。能量随开距增加而下降，物理力沿增大间隙的方向。对节点坐标再用链式法则，法向残差为 $\mathbf r_N=\nabla_{\mathbf y}\Phi_N$，物理接触力为 $-\mathbf r_N$。因此一个简单距离项按 $w_c\lambda_c^N$ 乘上距离对各节点的梯度分配力。完整的 improved-max 求和还含特征间的修正权重，接触反力须组装整个集合。屏障思想、连续接触离散和本批 Toolkit 的归一化分别可追溯到以下来源。[Li 等的 IPC 原文与补充材料](https://ipc-sim.github.io/) · [连续势与边界权重](https://arxiv.org/abs/2307.15908) · [Toolkit 屏障物理尺度](https://github.com/ipc-sim/ipc-toolkit/blob/v1.6.0/src/ipc/potentials/barrier_potential.cpp)

**力如何分给三个节点。** 对最近点位于边内部的一对，令 $\mathbf n_c=\mathbf h_c/g_c$ 为从边指向顶点的单位法向。对长度 $g_c$ 微分得到 $\mathrm dg_c=\mathbf n_c^\mathsf T\mathrm d\mathbf h_c$。再对最近点公式微分，得到

$$
\mathrm d\mathbf h_c=\mathrm d\mathbf x_v-(1-\beta_c)\mathrm d\mathbf x_a
                     -\beta_c\mathrm d\mathbf x_b-\mathbf l\,\mathrm d\beta_c .
$$

投影最优条件 $D'(\beta_c)=0$ 给出 $\mathbf n_c^\mathsf T\mathbf l=0$，所以末项对距离的一阶变化没有贡献。于是三个节点的距离梯度依次为 $\mathbf n_c,-(1-\beta_c)\mathbf n_c,-\beta_c\mathbf n_c$。乘以 $w_c\lambda_c^N$ 就得到该距离项对三节点的物理力，三力之和为零。顶点–顶点情形只剩相反的两支法向力。在特征切换处，程序按当前构形重新建立特征集。

### 2.2 从相对切向位移到摩擦力与摩擦功

在同一候选接触对上取单位切向 $\mathbf t_c$，与分离方向 $\mathbf h_c/g_c$ 垂直。切向任选一个一致的正方向即可。对特征中的任一节点 $j$，$\Delta\mathbf x_j=\mathbf x_{j,*}-\mathbf x_{j,n}$ 表示自父态至候选端点的位移增量。当前最近边点以权重 $1-\beta_c,\beta_c$ 随两个端点运动。将顶点增量减去这两项，再投影到切向，得到本次相对滑动增量 $s_c$（有符号，mm）

$$
s_c=\mathbf t_c^\mathsf T
 \big[\Delta\mathbf x_v-(1-\beta_c)\Delta\mathbf x_a-\beta_c\Delta\mathbf x_b\big].
$$

这一步用同一组当前权重作用在父子位移差上。刚性刀具节点也有规定的运动，必须计入相对位移。顶点–顶点对则直接投影两顶点的位移增量之差。如果各节点作同一刚体平移，括号中的三项抵消，摩擦力自然为零。

理想库仑滑动的阻力幅值为摩擦系数乘法向力，方向与相对滑动相反。为在零滑速附近连续求力，本批取相等的静、动系数 $\mu=0.35$，取速度正则化尺度 $\epsilon_v=0.0004$ mm/s。真实子步历时 $\Delta t$ 给出位移尺度 $\epsilon_u=\epsilon_v\Delta t$（mm）。令 $a_s=|s_c|/\epsilon_u$，其中 $|\cdot|$ 为标量绝对值。在 $[0,1]$ 用二次多项式 $m(a_s)$ 从零接到库仑平台。条件 $m(0)=0$、$m(1)=1$、$m'(1)=0$ 使常数项为零、一次项系数为 2、二次项系数为 −1。于是

$$
m(a_s)=
\begin{cases}
 2a_s-a_s^2,&0\le a_s<1,\\
 1,&a_s\ge1.
\end{cases}
$$

将 $\mathbf t_c,-(1-\beta_c)\mathbf t_c,-\beta_c\mathbf t_c$ 三个二维向量依次堆叠为列向量 $\mathbf T_c$。令 $\Delta\mathbf y_c$ 按 $v,a,b$ 次序堆叠三节点位移，则 $s_c=\mathbf T_c^\mathsf T\Delta\mathbf y_c$。用 $\operatorname{sgn}(s_c)$ 表示滑动方向，正、零、负分别取 $1,0,-1$。单个特征贡献的切向残差 $\mathbf r_{t,c}$（N）和对应的阻力耗功可写成

$$
\mathbf r_{t,c}=w_c\mu\lambda_c^N m(a_s)\operatorname{sgn}(s_c)\mathbf T_c,
\qquad
\mathbf r_{t,c}^\mathsf T\Delta\mathbf y_c
 =w_c\mu\lambda_c^N m(a_s)|s_c|.
$$

物理摩擦力为 $-\mathbf r_{t,c}$。改变切向正方向，$s_c$ 和 $\mathbf T_c$ 同时反号，节点上的物理力不变。实现将全部特征的残差组装为 $\mathbf r_t$，以 $\mathbf r_t^\mathsf T(\mathbf y_*-\mathbf y_n)$ 记录本步的摩擦耗功（N·mm）。求每个候选残差时重建最近点、切向和法向载荷，位移差始终相对于同一已接受父态。后处理另取刀鼻接触处对应的原材料表面坐标 $S$，报告相对于初始下刀地址 $S_0$ 的变化 $\mathrm{SA}=S-S_0$（mm）。同时有多段候选时保留其集合，缺测时保留缺测。

取真实 $\Delta t=0.0125$ s，则 $\epsilon_u=0.000005$ mm。若某一对的 $|s_c|=0.0000025$ mm，则 $a_s=0.5$、$m=0.75$。若子步历时减半、相对速度保持相同，$|s_c|$ 与 $\epsilon_u$ 都减半，仍得到 $m=0.75$。这说明缩小真实步长时同步更新 $\epsilon_u$ 的物理原因。[Toolkit 的正则化函数](https://github.com/ipc-sim/ipc-toolkit/blob/v1.6.0/src/ipc/friction/smooth_friction_mollifier.cpp#L15) · [按真实时间更新摩擦尺度](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/ipc_viscoelastic.py#L120)

### 2.3 给定新刀位和真实历时，构造全局迭代的初值

**先确定本步的物理输入。** $d_n$ 是上一接受态的竖直下刀深度，$d_*$ 是请求的新深度，向下为正，单位为 mm。刀具的规定竖直速度大小为 $V_d=0.200$ mm/s。匀速运动满足 $\Delta d=V_d\Delta t$，故

$$
\Delta d=d_*-d_n,\qquad \Delta t=\frac{d_*-d_n}{V_d}.
$$

从 $d_n=-0.005$ mm 的初始净空位置到 $d_*=0$ 的准备步有 $\Delta t=0.025$ s。其后名义增量为 0.0025 mm，每个这样的正深度步历时 0.0125 s。倾角指试样表面相对于水平的角度，三组工况为 33°、45°、57°。刀具规定的是同一竖直速度，故相同的竖直行程具有相同历时。该时间进入 1.5 节的黏性流动和 2.2 节的摩擦正则化。

![试样底面约束、刀具竖直行程及其在试样初始表面方向上的两个投影。][q4-loading]

图中 $\theta$ 为倾角，$S_0$ 是初始下刀处的原材料表面地址。竖直行程 $d$ 与初始表面内法线的夹角也是 $\theta$，故其法向和沿面投影的大小分别为 $d\cos\theta$ 和 $d\sin\theta$。这两个投影是刀具的规定运动，接触对处的相对滑动仍需用 2.2 节的两侧位移计算。

**再猜一个可能的位移场。** 定义 $\mathbf e_z$ 为实验室坐标中竖直向上的单位向量。刀具的每个节点取已知增量 $-\Delta d\,\mathbf e_z$。橡胶底面固定。记 $N$ 为橡胶节点在试样参考坐标中沿基座法向量取的高度（mm），$H_s=5$ mm 为试样总高度。用 $N/H_s$ 使预测的竖直增量从底部的零逐渐增加到顶面的全量，即

$$
\mathbf x_{\mathrm{aff}}=\mathbf x_n-(N/H_s)\Delta d\,\mathbf e_z .
$$

下标 $\mathrm{aff}$ 表示以高度线性插值的仿射初值。实际顶面节点的运动随后由材料和接触决定。若已有连续两个接受态，还可以从最近两个深度估计节点运动对深度的斜率。令 $\mathbf y_f$ 为 $\mathbf y$ 中只取橡胶自由分量的向量，则

$$
\mathbf y_{f,\mathrm{sec}}
 =\mathbf y_{f,n}+
 \frac{\Delta d}{d_n-d_{n-1}}\big(\mathbf y_{f,n}-\mathbf y_{f,n-1}\big),
\qquad
\mathbf y_f^{(0)}=\mathbf y_{f,\mathrm{aff}}
  +\omega\big(\mathbf y_{f,\mathrm{sec}}-\mathbf y_{f,\mathrm{aff}}\big).
$$

下标 $\mathrm{sec}$ 指割线外推，$\mathbf y_f^{(0)}$ 是待筛选的初值，$\omega$ 为无量纲混合权重，可取 $0,1,1/2,1/4,1/8$。各候选共享相同刀位和固定底面。先筛除边界或路径不合格的候选，在余下候选中取重新组装自由力残差最小者。准备历史不足时使用仿射值。每次计算候选的应力，均取同一份父态 $\mathbf A_n$ 和同一个 $\Delta t$。[预测与候选筛选实现](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/ipc_reference.py#L861)

### 2.4 在同一刀位下迭代求自由节点平衡

**待解的方程。** 对橡胶自由分量，1.8 节给出材料内力，2.1、2.2 节给出分别与物理接触力反号的两项残差。因此定义

$$
\mathbf r(\mathbf y_f)=
 \big[\mathbf f_{\mathrm{int}}+\mathbf r_N+\mathbf r_t\big]_{\mathcal F}
 =\mathbf 0 .
$$

$\mathcal F$ 为全部自由坐标的编号集合，$[\,\cdot\,]_{\mathcal F}$ 表示取出这些行。组装时材料项在刀具行取零。每个 $r_j$ 是一个未平衡的力分量（N）。当试探位移改变时，材料应力、法向间隙、最近点、切向和法向载荷都会改变。若把当前接触信息合记为 $\mathcal L(\mathbf y_f)$，摩擦项实际形如 $\mathbf r_t(\mathbf y_f,\mathcal L(\mathbf y_f))$。在一个可微的接触分支上，按链式法则求导需包含直接位移导数和几何变化导数

$$
\frac{\mathrm d\mathbf r_t}{\mathrm d\mathbf y_f}
 =\frac{\partial\mathbf r_t}{\partial\mathbf y_f}
  +\frac{\partial\mathbf r_t}{\partial\mathcal L}
   \frac{\mathrm d\mathcal L}{\mathrm d\mathbf y_f}.
$$

第一项保持接触信息固定，第二项将几何和法向载荷的变化传递给切向力。将这些分量与材料、屏障导数一同组装，得到全局耦合切线 $\mathbf K_c=\mathrm d\mathbf r/\mathrm d\mathbf y_f$（N/mm），通常不对称。几何特征在迭代中可能切换，局部一阶模型的准确程度要在试探处复核。

**从线性近似求一次修正。** 第 $k$ 次迭代的残差记作 $\mathbf r_k$。若自由坐标改变 $\mathbf p_k$（mm），一阶近似给出 $\mathbf r(\mathbf y_f^{(k)}+\mathbf p_k)\simeq\mathbf r_k+\mathbf K_c\mathbf p_k$。令右端为零就是 Newton 方向。本批用伪瞬态延拓调节方向。其方程可从一个辅助演化 $\mathbf M_k\,\mathrm d\mathbf y_f/\mathrm d\zeta+\mathbf r=\mathbf 0$ 得到，其中 $\zeta$ 是无量纲的迭代参数，$\mathbf M_k$ 是与刚度同量纲的数值矩阵。以伪步长 $\Delta\zeta>0$ 作隐式离散，用 $\mathbf p_k/\Delta\zeta$ 近似导数，再用上述一阶式近似步末残差，得到

$$
\mathbf M_k\frac{\mathbf p_k}{\Delta\zeta}
 +\mathbf r_k+\mathbf K_c\mathbf p_k=\mathbf 0,
\qquad
(\mathbf K_c+\gamma_k\mathbf M_k)\mathbf p_k=-\mathbf r_k,\qquad
\gamma_k=1/\Delta\zeta .
$$

实现用投影后的局部曲率组装 $\mathbf M_k$，并在对角线上加微小正则项。投影把选定局部块的负特征值截为零。$\gamma_k$ 是无量纲偏移参数，初值为 0.1，求解器依据试探结果调整。矩阵与位移相乘仍给出 N，PARDISO 稀疏直接解法用于求 $\mathbf p_k$。这个线性系统只生成方向。试样的真实时间始终取 2.3 节的 $\Delta t$，物理力只取 $\mathbf r$。[伪瞬态延拓的理论，Kelley 与 Keyes](https://doi.org/10.1137/S0036142996304796) · [耦合切线与数值偏移实现](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/ipc_reference.py#L447)

**试探方向是否可信。** 取无量纲更新比例 $0<\alpha_k\le1$，试探点为 $\mathbf y_{f,\mathrm{tr}}=\mathbf y_f^{(k)}+\alpha_k\mathbf p_k$。连续碰撞与单元正定向限制 $\alpha_k$，单个坐标的改变量还不得超过半个刀鼻半径。本批半径为 0.020 mm，单次坐标修正上限为 0.010 mm。重新在试探位置组装原方程的力，记为 $\mathbf r_{\mathrm{tr}}$。局部模型预报的力为 $\mathbf r_k+\alpha_k\mathbf K_c\mathbf p_k$。两者之差是以 N 计的预报误差，本批判据为

$$
\left\lVert\mathbf r_{\mathrm{tr}}-\mathbf r_k-\alpha_k\mathbf K_c\mathbf p_k\right\rVert_2
 \le 0.25\max\big(\lVert\mathbf r_k\rVert_2,\lVert\mathbf r_{\mathrm{tr}}\rVert_2\big).
$$

该判据检验线性近似能否解释力的变化，允许个别中间迭代残差回升。试探点若已达到原力门槛，也可进入端点验收。一次试探成为新的迭代点，只改变这个刀位的求根起点。能否把它写入加载历史，还要通过以下路径和端点检查。

### 2.5 证明整个单元、整个加载段上的几何安全

**先固定时间，看单元内部。** 1.7 节的形函数展开后，当前几何可写成

$$
\mathbf x(\xi,\eta)=\mathbf a_0+\xi\mathbf a_1+\eta\mathbf a_2+\xi\eta\mathbf a_3.
$$

四个向量皆为 mm。将 $N_a\mathbf x_a$ 逐项展开并求和可得，$\mathbf a_0,\mathbf a_1,\mathbf a_2,\mathbf a_3$ 分别是四个 $\mathbf x_a$ 以 $1,\xi_a,\eta_a,\xi_a\eta_a$ 为权的和再除以 4。因此 $\mathbf H$ 的两列为 $\mathbf a_1+\eta\mathbf a_3$、$\mathbf a_2+\xi\mathbf a_3$。记 $\det(\mathbf u,\mathbf v)$ 为以两个二维列向量为列的行列式。行列式对两列分别线性，且两列相同时为零，所以

$$
\det\mathbf H
 =\det(\mathbf a_1,\mathbf a_2)+\xi\det(\mathbf a_1,\mathbf a_3)
  +\eta\det(\mathbf a_3,\mathbf a_2).
$$

右端没有 $\xi\eta$ 项，是自然坐标的仿射函数。分别沿两个方向取最小值，总能在参考方形的四角中找到最小值。参考单元有 $\det\mathbf H_0>0$，故四角 $\det\mathbf H$ 都严格为正，就能保证整个单元内 $J=\det\mathbf H/\det\mathbf H_0>0$。这一步只需判定**正负号**。正定向来自分子和分母在同一点处均为正。

**再让节点沿真实采用的加载段移动。** 从已接受父态到候选端点，采用直弦 $\mathbf y(s)=(1-s)\mathbf y_n+s\mathbf y_*$，$s\in[0,1]$ 为无量纲的段内行程比例。所有节点都按同一 $s$ 插值。对既定角点，参考映射固定，故 $\mathbf F_2(s)$ 的两列可以写成 $\mathbf c_1+s\mathbf d_1,\mathbf c_2+s\mathbf d_2$。这里 $\mathbf c_1,\mathbf c_2$ 是父态面内变形梯度的列，$\mathbf d_1,\mathbf d_2$ 是终、初两态对应列之差，均无量纲。再用行列式的双线性展开得

$$
J(s)=\det(\mathbf c_1,\mathbf c_2)
+s\big[\det(\mathbf d_1,\mathbf c_2)+\det(\mathbf c_1,\mathbf d_2)\big]
+s^2\det(\mathbf d_1,\mathbf d_2).
$$

因此可求四角各自最早的正根，在达到单元退化前截断。端点抽查可能漏过翻转。例如让某一仿射单元从 $\mathbf F_2(0)=\mathbf I_2$ 到 $\mathbf F_2(1)=\operatorname{diag}(-2,-1/2)$。两端都给 $J=1$，直弦上却有 $J(s)=(1-3s)(1-1.5s)$。在 $s=1/3,2/3$ 时 $J=0$，在 $s=1/2$ 时 $J=-0.125$。四个高斯点在两端的应力检查无法发现这个发生在中途的问题。

**同时检查不同边界之间的相交。** 单元保持正定向仍容许相距很远的两段边界相互靠近。连续碰撞检测（CCD）检查整个线性运动期间的边界特征对，给出保守安全比例 $s_{\mathrm{CCD}}$。四角行列式给出另一安全比例 $s_J$。程序取两者较小值。若一次覆盖全弦，路径检查通过。若初次给出介于 0 与 1 之间的比例，程序在**同一条直弦**上对半划分区间，在每一段上重新做完整 CCD 和正 $J$ 检验，最多六层。只有覆盖全弦的每一段都可证安全，整条路径才通过。如果仍有无法证明安全的区间，候选不能提交。

这里的几何细分只改变检验区间，几何中点没有单独求平衡、时间记录或材料更新。若改为两个**真实**加载子步，则必须在物理中点重新求平衡，按半段历时更新黏弹性与摩擦，并以该接受态为第二步的父态。这两种二分的判别，是解读路径与历史记录的前提。[正定向与连续碰撞限制](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/ipc_reference.py#L431) · [整弦证书与有限递分](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/ipc_reference.py#L927)

### 2.6 哪些检查通过才提交，失败后从哪里重算

**原力复算。** 候选端点到达求解器门槛后，按父态材料历史、真实 $\Delta t$ 和端点位置重新计算材料响应及全部接触项，提取每个自由坐标的未平衡力 $r_j$。自由自由度整体的欧几里得范数取所有分量平方和的平方根

$$
R_{\mathrm{free}}
 =\lVert\mathbf r(\mathbf y_{f,*})\rVert_2
 =\sqrt{\sum_{j\in\mathcal F}r_j^2}.
$$

$R_{\mathrm{free}}$ 单位为 N。准备零点要求 $R_{\mathrm{free}}\le10^{-6}$ N，正深度要求 $R_{\mathrm{free}}\le10^{-4}$ N。求和涵盖所有自由分量，没有按分量个数作平均，计算这个范数时直接使用原方程的力。例如仅两个自由分量分别为 $6\times10^{-5}$、$9\times10^{-5}$ N，其余为零，则整体范数是 $\sqrt{6^2+9^2}\times10^{-5}=1.0817\times10^{-4}$ N。两个分量各自都小于 $10^{-4}$ N，该候选仍无法通过正深度门槛。

**同时检验几何、边界和历史。** 下面各项回答不同的问题，提交一个新状态需要同时满足它们。

| 所检验的对象 | 如何判断及物理含义 |
|---|---|
| 端点与整段几何 | 候选端点的接触候选距离须为正，边界不能相交，单元须保持正定向。对父态到该端点的整条直弦另作 2.5 节的检验，要求安全比例为 1。 |
| 规定边界与时钟 | 固定底面保持参考位置，刀具按深度增量作刚体竖直平移。逐步审查自初始位置重放已接受的刀位增量，核对父子坐标、历时及 $\epsilon_v\Delta t$。 |
| 材料历史 | 每个积分点的候选逆黏性度量 $\mathbf A_*$ 必须有限、正定，且 $\lvert\det\mathbf A_*-1\rvert\le10^{-8}$。正定指三个特征值均严格为正，保证弹性主伸长与其对数有定义。 |
| 耗散 | 每点的末端黏性耗散率 $\mathcal D_v$ 须有限，数值下限为 $-10^{-10}$ MPa/s。全模型一步的摩擦耗功也须有限，下限为 $-10^{-12}$ N·mm。负号极小量是程序的浮点容差，1.5 节的理论黏性耗散非负。 |

上述门槛均通过后，新父态取 $\mathbf y_{n+1}=\mathbf y_*$、$\mathbf A_{n+1}=\mathbf A_*$。将 $\Delta t\sum_{E,p}V_{Ep}\mathcal D_{v,Ep}$ 加到累计黏性耗散，将该端点加入预测历史并保存检查点。$\mathcal D_{v,Ep}$ 为该单元积分点的步末耗散率。下一步摩擦以本次已接受节点坐标为位移起点。逐态审查从净空参考态和单位黏性度量另行重放，依次复核父态衔接、原力、端点和整弦，并以哈希值将记录与检查点对应。[端点原力和摩擦功检验](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/ipc_reference.py#L722) · [材料验收和历史提交](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/ipc_viscoelastic.py#L94) · [独立逐步审查](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/material_case.py#L235)

**遇到困难增量时怎样保留真实历史。** 一次尝试开始前保留父态构形、内部变量、材料时间、累计耗散、摩擦尺度和预测历史。如果出现可恢复的非线性失败，先恢复这些量。按本批控制规则，可以在相同刀位用仿射初值重试。可分的正深度步若已耗尽本次局部墙钟，就直接把行程一分为二。设中点深度 $d_m=(d_n+d_*)/2$。先从 $d_n$ 求到 $d_m$，按 $(d_m-d_n)/V_d$ 更新历史。只有接受了中点，才从新父态求到 $d_*$，用 $(d_*-d_m)/V_d$。若第二段失败，已接受的第一段仍然有效。困难区过去后，控制器重新对准名义输出深度。

本批正深度真实最小步长为 0.00015625 mm，对应 $\Delta t=0.00078125$ s、$\epsilon_u=3.125\times10^{-7}$ mm。Q1/Q2 的单次尝试墙钟分别为 240/480 s，每次最多 500 次非线性迭代，每个名义目标的拒绝预算为 8 次。Q1/Q2 的整案求解预算分别为 18/48 h。**墙钟**是计算机实际耗时，**材料时间**由刀具速度和接受行程决定。局部缩步受最小步长和拒绝预算限制。整案到时或遇到未预期的程序错误时终止并保留已有接受链。[有界回滚与真实加载二分](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/f90f474b5eb452ada545d962c70e4d5f6ad20b14/projects/softmodeling/prototype/ipc_reference.py#L1064)

### 2.7 对照一个已审查的真实加载步

选取 57° 的细档 Q2 工况 `A57_Q2_2mm`。其服务器存档位于仓库内的 `runs/server_intact/A57_Q2_2mm/A57_Q2_2mm/`。下表取自首个正深度检查点 `states/0001.npz` 及生产记录 `result.json`、独立复算记录 `audit.json` 对应的条目。零点准备态的整体残差为 $6.28123\times10^{-7}$ N，已达到准备门槛。下表从这个父态出发。

| 顺序 | 存档值与推导 | 对该步的判断 |
|---|---|---|
| 1. 规定刀位与时间 | $0\to0.0025$ mm，$\Delta t=0.0025/0.200=0.0125$ s。从最初净空起算已经历 $0.025+0.0125=0.0375$ s。 | 两个时间原点可同时复现。 |
| 2. 计算本步摩擦与材料响应 | $\epsilon_u=0.0004\times0.0125=5.0\times10^{-6}$ mm。原统计给出的积分点最大单位行列式偏差为 $2.22\times10^{-15}$，此步黏性耗散为 $2.52782\times10^{-7}$ N·mm。 | 尺度与真实时间相符，单位行列式偏差低于门槛，黏性耗散为正。 |
| 3. 复核端点 | 原方程整体自由力残差为 $8.07603\times10^{-6}$ N。端点最小角点 $J=0.973361$，接触最小间隙为 0.000111338 mm，即 0.111338 µm。 | 力达标，端点保持正定向，最小间隙在屏障激活区内且仍为正。 |
| 4. 复核路径 | 初次整弦安全比例为 0.67626953125。整弦及其两个半段共检查 3 次，最后覆盖比例为 1。 | 两个半段均获几何证书，物理上只接受了一个 0.0025 mm 增量。 |
| 5. 读取反力 | 刀具所受水平反力 $F_x=0.0165575$ N，竖直反力 $F_z=0.0218302$ N。按刀具受力符号，两者来自完整残差中刀具节点对应分量的负和。 | 反力是维持规定运动所对应的接触响应。自由节点残差量度剩余的力不平衡。 |

这一步展示了在给定网格、真实步长和接触模型下如何验证平衡与历史。判断反力或位移的离散误差还需要同条件的网格与步长比较。该案接受链最终至 0.3715625 mm，共 151 个含零点的已审查状态。本例引用其中的一个步，并未作 2 mm 终态或实验精度的推断。[六案终点与分窗精度记录](https://github.com/Welcome2Machine/cutting_rubber_soul/blob/c615f21d0d1c943eaccc483c3e57b2ec2977b14b/projects/softmodeling/docs/research_status.md)

## 按取值位置查符号

| 位置 | 常用符号与单位 | 对应章节 |
|---|---|---|
| 同一材料点的参考态与当前态 | $\mathbf X,\mathbf x,\mathbf u$ 为参考位置、当前位置和位移（mm）。$\mathbf F,\mathbf F_e,\mathbf F_v$ 为总、弹性和黏性变形梯度，$J$ 为体积比，均无量纲。 | 1.1、1.3 |
| 一条材料支路 | $G_\infty,G_v,K$ 为平衡剪切、附加瞬时剪切及体积模量（MPa）。$\tau_r$ 为松弛时间（s），$\eta_s$ 为剪切黏度（MPa·s）。 | 1.2、1.3 |
| 一个材料积分点 | $\mathbf A$ 为逆黏性度量，$\mathbf b,\mathbf b_e$ 为总、弹性左张量，$e_i$ 为弹性主对数伸长（均无量纲）。$q_i$ 为 Maxwell 主偏应力。$\mathbf P,\boldsymbol\tau,\boldsymbol\sigma$ 为三种应力（均为 MPa）。 | 1.3–1.6 |
| 一个参考单元 | $\xi,\eta,N_a$ 为无量纲自然坐标与形函数。$\mathbf H_0,\mathbf H$ 为参考和当前几何映射的导数（mm），$B$ 为宽度（mm），$V_{Ep}$ 为参考积分体积（mm³），$\mathbf f^E_{a,\mathrm{int}}$ 为节点内力（N）。 | 1.7、1.8 |
| 一个接触特征对 | $\beta_c$ 为边上权重，$\mathbf t_c$ 为单位切向。$g_c,\delta,s_c,\epsilon_u$ 依次为间隙、激活距离、有符号相对滑动增量、摩擦平滑长度（mm）。$\mu$ 无量纲，$\kappa$ 为 MPa，$\Phi_N$ 为 N·mm。 | 2.1、2.2 |
| 一个加载步 | $d,\Delta d$ 为竖直行程及其增量（mm），$V_d$ 为规定速度（mm/s），$\Delta t$ 为材料历时（s），$\mathbf y_f$ 为自由坐标（mm）。$s$ 为加载弦上的无量纲比例。 | 2.3、2.5 |
| 同一刀位的一次迭代 | $\mathbf r_k,R_{\mathrm{free}}$ 分别为自由残差向量和整体范数（N）。$\mathbf K_c,\mathbf M_k$ 为耦合切线和数值矩阵（N/mm），$\mathbf p_k$ 为方向（mm），$\gamma_k,\alpha_k$ 为无量纲的数值偏移和更新比例。 | 2.4、2.6 |

[q4-material]: https://github.com/Welcome2Machine/cutting_rubber_soul/releases/download/intact-refinement-20261126/q4-method-material.png
[q4-mesh]: https://github.com/Welcome2Machine/cutting_rubber_soul/releases/download/intact-refinement-20261126/q4-method-mesh.png
[q4-loading]: https://github.com/Welcome2Machine/cutting_rubber_soul/releases/download/intact-refinement-20261126/q4-method-loading.png
