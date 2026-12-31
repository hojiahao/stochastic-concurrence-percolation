# 高分支动力学与经典重构参照：有限核验报告

日期：2026-12-31。范围：声明的保空边 BSC、强制使用所有可用输入、冲突后整个模块 abort、无重试协议。未修改正式稿件或参考文献。以下新数值不是相界证书，也不构成原创性认证。

## 1. 本轮实际完成

- b=2,…,40，以及60、100；零质量轴从q₀=1迭代至8192及32768层。
- 完美边界(q₀,m₀)=(1,1)，对每个b扫描c=0,.01,…,1；分别记录末层m、最后2048层的最小／最大值、算术均值、平均log m，以及半程log m漂移。
- b=3、6、10、20、25、30、40、100做80位轴复核；另核验b=13、22、39的周期窗口。
- 16个完整二维轨道做80位8192层复核；b=39/40的三个初态／参数组合追加至65536层。浮点和高精度的混沌候选轨道不要求逐点重合。
- 独立核对75个核更新与90位原解析式，最大q绝对误差1.95×10⁻¹⁶、最大m相对误差6.89×10⁻¹⁵。全参数扫描没有NaN。

主运行约85秒CPU；精选复核及多初态复核另约两分钟。无需GPU。

## 2. 指标与取样定义

零质量轴为

\[
 f_b(q)=2(1-q/2)^b-2(1-q)^b,
 \qquad q_0=1.
\]

在该轴附近，m方向的单层倍率是

\[
 L_b(q;c)=bc(1-q/2)^{b-1}.
\]

每个深度N丢弃前N/2层，用j=N/2,…,N−1取样：

\[
 \widehat\lambda_q=\frac2N\sum_j\log|f'_b(q_j)|,
 \qquad
 \widehat c_{\rm lin}=\exp\!\left[-\frac2N\sum_j
 \log\{b(1-q_j/2)^{b-1}\}\right].
\]

这是从指定初态访问的轴轨道的局部横向增长诊断，不是所有轴不变集的统一指数，也不是完美边界全局相界。未证明遍历性或无限时间指数存在。split-window数值用于检查漂移，不是独立样本置信区间。

周期候选：对最后4096个双精度样本寻找1≤p≤256的最小p，要求max|qⱼ−qⱼ₋ₚ|<10⁻¹¹。高精度检验用80位数、尾部1024个样本、容差10⁻⁵⁰。有限轨道重复不能替代严格周期轨道存在／吸引证明。

## 3. 哪些高分支断言得到支持

### 周期窗口确实存在数值证据，但不能概括成单调混沌化

双精度长轨道给出：b=2–5周期1，b=6–10周期2，b=11/12周期4，b=13周期16。此后多个b有正的有限Lyapunov估计，但又出现b=22/23周期3、b=24周期12、b=39周期4窗口。80位复核确认b=13、22、39分别满足16、3、4的极高精度重复判据。

因此，整数b上的样本支持“复杂轴动力学与周期窗口”；它们不足以证明完整倍周期级联、Feigenbaum规律或数学意义的混沌。b=2的吸引固定点导数恰为零，双精度约−35.76的指数是舍入下限，不应当作准确有限Lyapunov常数。

| b | 轴周期候选 | 双精度λ估计，N=32768 | 双精度c_lin | 80位c_lin，N=32768 |
|---:|---:|---:|---:|---:|
| 3 | 1 | −0.84730 | 0.65333333 | 0.65333333 |
| 6 | 2 | −0.12004 | 0.53315061 | 0.53315061 |
| 10 | 2 | −0.10226 | 0.47621288 | 0.47621288 |
| 20 | 未识别≤256周期 | +0.40570 | 0.42675310 | 0.42716017 |
| 22 | 3 | −0.90243 | 0.45445606 | 额外复核周期3 |
| 25 | 未识别≤256周期 | +0.19391 | 0.45062671 | 0.45070137 |
| 30 | 未识别≤256周期 | +0.39834 | 0.43320432 | 0.43324204 |
| 39 | 4 | −0.17426 | 0.48402080 | 额外复核周期4 |
| 40 | 未识别≤256周期 | +0.07643 | 0.48482218 | 0.48481250 |
| 100 | 未识别≤256周期 | +0.50910 | 0.50179792 | 0.50125839 |

**轴局部指标有可信的非单调线索。** 例如20→22上升、30→39上升，100仍约.50。这不是已经证明“网络全局阈值回升”。尤其b=100，N=8192的80位c_lin约.50351，N=32768约.50126；不宜报成精确到五六位的物理临界常数。

## 4. 完美边界结果与轴线性化必须分开

`finite_depth_detection_bands.csv`记录“第一个尾部算术均值≥10⁻⁶的网格c”；网格间距.01，不能解释为严格阈值。

N=32768的代表性检测值：b=3为.66、6为.54、10为.48、20为.43、22为.45、25为.46、30为.44、39为.47、40为.48、100为.51。b=39从N=8192的.46漂移至N=32768的.47，是慢收敛警告。

**最有判别力的新线索是初态依赖，而非单独一条阈值曲线。** b=40、c=.4798222低于 sampled c_lin≈.48482：

| 初态 | 80位m₈₁₉₂ | 80位m₃₂₇₆₈ | 80位m₆₅₅₃₆ |
|---|---:|---:|---:|
| 完美边界(1,1) | .04859 | .02460 | .08736 |
| q₀=.030658901812472356，m₀=e⁻²⁰ | 2.65×10⁻⁴⁶ | 1.09×10⁻¹⁵⁶ | 3.65×10⁻³⁰⁴ |

完美边界最后2048层的log m最小值在三个深度约为−10.77、−10.48、−10.43，没有随这一轮深度增加而向负无穷漂移。微小种子则持续指数衰减。b=39、c=.47的完美边界也保持有限深度活跃。

这支持继续检验“同参数下非线性正质量吸引行为与轴稳定行为并存”的候选机制；尚不能宣称已证多吸引子、迟滞或不连续转变，也不能排除超长瞬态。本轮停止继续扩扫。若继续，优先给一个清晰参数点建立不变域／吸引或长期逃逸界，而不是先补整张大b相图。

### 单层末值会造成假孔洞

b=100、c=.60时，m₃₂₇₆₈≈4.53×10⁻⁹，但尾部2048层算术均值≈exp(−3.388)≈.0338。单用m_N≥10⁻⁶会将其判为“消失”，即使c=.51在该层已超过阈值。这不是已经发现重入相区。

必须区分infₙmₙ>0、liminfₙmₙ>0、limsupₙmₙ>0和深度平均为正。有限窗口平均活跃不证明均匀持续，有限窗口最小值为正也不证明liminf>0。

## 5. 数值稳定性处理

朴素公式在b=100、q₀=1时，q₁=2⁻⁹⁹≈1.57772×10⁻³⁰仍能表示；但下一层直接相减得到浮点0，正确q₂约1.57772×10⁻²⁸。若继续迭代朴素核，就会制造虚假的吸收态。

本轮使用与原式代数等价的log1p/expm1核。m很小时维护log m；仅在log m<−300时省略低于双精度的O(m²)反馈，并以精确轴更新q。这是数值稳定近似，不是新物理近似或证书。q=1使某个比值严格等于1，浮点可产生1+ulp；对该概率比值做物理边界夹取，并逐轮检查NaN及状态域。90位原式与80位整轨道核验已纳入输出。

## 6. KS与majority：可以比较什么，不能比较什么

在**另行声明的经典二元广播嵌入**中，根标签均匀±，边为BSC，ε=(1−c)/2。当前三态局部门输出±/空，给定根+时分布为((q+m)/2,(q−m)/2,1−q)，给定根−时交换±；将空态随机猜测，正确率为(1+m)/2。该符号递归与指定协议的q,m多项式相同。

在这个经典问题里：

- 观察全部叶标签的重构阈值是c_KS=1/√b；它是信息丰富的经典参照。
- 每个节点仅传一个比特、采用多数表决（偶数b公平随机破平）时，零偏置导数d_b=2⁽¹⁻ᵇ⁾∑_{k>b/2}(2k−b)binom(b,k)，临界c_maj=1/d_b。奇数b化为b·binom(b−1,(b−1)/2)/2⁽ᵇ⁻¹⁾的倒数。b=2时c_maj=1，b=3时2/3。
- Jain等已证明固定有限字母算法与完整BP阈值存在间隙；“有限消息压缩损失信息”不是本研究新发现。

**权限限制必须写在正文或图注中。** 经典KS访问全部叶标签；物理网络控制者不能免费读取隐藏Bell误差标签。majority允许冲突证据继续投票，当前abort仪器消耗并丢弃物理对。这些基准有不同信息／操作权限，不是同资源量子协议的吞吐或质量公平竞赛。最多在已证明的经典符号嵌入内用KS约束该递归的重构能力；**不能把KS称为当前root-to-meganode双边联合量子操作下所有协议的普遍下界，不能说突破或逼近量子最优界。**

## 7. 原始文献与元数据核验

1. William Evans, Claire Kenyon, Yuval Peres, Leonard J. Schulman, *Broadcasting on trees and the Ising model*, **The Annals of Applied Probability 10(2),410–433 (2000)**. DOI：[10.1214/aoap/1019487349](https://doi.org/10.1214/aoap/1019487349)。[期刊原页](https://projecteuclid.org/journals/annals-of-applied-probability/volume-10/issue-2/Broadcasting-on-trees-and-the-Ising-model/10.1214/aoap/1019487349.full)，[原始PDF入口](https://projecteuclid.org/download/pdf_1/euclid.aoap/1019487349)。本轮重新查询Crossref，作者、年月、卷期页、DOI均一致，原始元数据保存在`ks_crossref_metadata.json`。浏览器期刊原页仅返回iframe，因此具体阈值陈述另据已读取的下两篇原始全文交叉核验，未声称本轮逐页重读Evans全文。
2. Elchanan Mossel, *Recursive reconstruction on periodic trees*, **Random Structures & Algorithms13(1),81–97 (1998)**. [DOI](https://doi.org/10.1002/(SICI)1098-2418(199808)13:1%3C81::AID-RSA5%3E3.0.CO;2-O)，[作者全文](https://www.stat.berkeley.edu/~mossel/publications/recursive.pdf)。Theorem1.2及Lemma2.5给递归多数门的精确阈值与导数；作者PDF首页2007日期不改写出版年。本轮重开原始全文，沿用`ROUND8_PROPOSITION_COMPARISON_ZH.md`既定命题核验，不把该定理误套成三态核的精确阈值。
3. Vishesh Jain, Frederic Koehler, Jingbo Liu, Elchanan Mossel, *Accuracy-Memory Tradeoffs and Phase Transitions in Belief Propagation*, **COLT2019，PMLR99,1756–1771**. [官方记录及全文](https://proceedings.mlr.press/v99/jain19b.html)。PMLR不另造DOI。Theorem1回顾KS，Theorem3／Corollary4给有限字母与BP的间隙。

这三项足够支持当前经典基准及其权限解释。无需为了本轮多加引用或重新泛搜；它们不能认证高b新机制的原创性。如果要将“次临界非线性持续”或“混沌”升级为主贡献，再围绕明确命题作有限查重。

## 8. 文件与复现

- `audit_branching.py`：主扫描、log核、轴与多初态诊断。
- `mp_and_classical_checks.py`：16个80位完整轨道、额外周期窗口、经典基准。
- `focused_basin_precision.py`：三个65536层多初态复核。
- `axis_diagnostics.csv`、`axis_high_precision.csv`、`period_window_high_precision.csv`。
- `perfect_boundary_scan.csv`、`finite_depth_detection_bands.csv`、`multistart_basin_probe.csv`、`full_map_high_precision.csv`、`focused_basin_high_precision.csv`。
- `kernel_validation.json`、`audit_summary.json`、`selected_checks_summary.json`。
- `classical_information_references.csv`、`ks_crossref_metadata.json`。
- `build_diagnostic_figure.py`、`branching_diagnostics.tex`、`branching_diagnostics.pdf`。PDF为PGFPlots纯矢量，已实际渲染查看；11种字体均Type1且嵌入，无Type3位图字体。图不是正式稿件的相图。

运行方式（项目根目录）：

```powershell
C:\Users\hojiahao\.venv\Scripts\python.exe -X utf8 results\quantum_upgrade_branching\audit_branching.py
C:\Users\hojiahao\.venv\Scripts\python.exe -X utf8 results\quantum_upgrade_branching\mp_and_classical_checks.py
C:\Users\hojiahao\.venv\Scripts\python.exe -X utf8 results\quantum_upgrade_branching\focused_basin_precision.py
C:\Users\hojiahao\.venv\Scripts\python.exe -X utf8 results\quantum_upgrade_branching\build_diagnostic_figure.py
```

随后在该结果目录运行`pdflatex -interaction=nonstopmode -halt-on-error branching_diagnostics.tex`。

**收束判断：** 高b确有值得继续的可复核动力学线索；最重要的修正是不能以轴线性指标代替完美边界相界，也不能以末层m代替均匀持续。b40初态分离是下一步最具体的理论目标。当前没有新的全局相界、混沌证明或量子最优性结论。
