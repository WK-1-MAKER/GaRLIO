# 浓烟环境下的自适应紧耦合 GaRLIO 方案

## 1. 目标与场景

在火场等浓烟环境中，烟尘分布可能在空间上不均匀。同一帧内，部分 LiDAR 点可能受到散射影响，另一部分仍能提供可靠几何约束；Radar 在假设场景中受烟雾影响较小。因此，系统应逐点调整 LiDAR 观测对滤波更新的影响，同时保留可用的 Radar 约束。

本方案把当前帧点云的几何一致性作为 LiDAR 可靠性的代理指标。它检测的是“几何观测是否可靠”，不直接判断烟雾的物理浓度。

## 2. 设计原则

- LiDAR 点面残差和由模型计算的雅可比保持原样。
- 根据每个 LiDAR 点的可靠性调整其观测协方差。
- 烟雾主要影响 LiDAR 的前提下，Radar 残差、雅可比及基础协方差保持原有模型。
- 低可信 LiDAR 点不参与地图插入，避免异常点污染后续匹配。
- 第一版不进行跨帧点对点匹配或多帧累计确认。

## 3. LiDAR 观测与局部可靠性

### 3.1 地图点面观测

对当前帧去畸变后的 LiDAR 点进行状态变换，得到世界坐标系中的点 $\mathbf p_i^W$。从地图中查找其近邻并拟合平面：

$$
\mathbf n_i^{M\,T}\mathbf p+d_i^M=0.
$$

当前点对地图平面的标量残差为：

$$
r_i^L=\mathbf n_i^{M\,T}\mathbf p_i^W+d_i^M.
$$

其雅可比 $\mathbf H_i^L$ 按现有 GaRLIO 状态与点面模型计算，不因可靠性评分而修改。

### 3.2 当前帧局部平面拟合误差

直接使用现有流程中已去畸变的当前帧点云。对每个点取其周围的 $K$ 个邻近点，拟合局部平面：

$$
\mathbf n_i^{F\,T}\mathbf x+d_i^F=0.
$$

当前帧近邻与地图近邻使用不同的空间索引：地图近邻继续由现有 `ikdtreeSurf` 查询；当前帧近邻则对当前帧点云单独建立 PCL KD-tree。每帧点云准备完成后，以去畸变后的 `featsDownBody` 作为输入建树一次。对第 $i$ 个点查询 $K+1$ 个近邻，再按点索引排除查询点自身，取其余 $K$ 个点拟合局部平面。这样无需把当前帧点云加入地图，也无需在每个 IESKF 迭代中重建这棵树，因为当前帧去畸变点云在迭代期间不变。

伪代码如下：

```cpp
pcl::KdTreeFLANN<PointType> frame_tree;
frame_tree.setInputCloud(featsDownBody);

// 对每个点查询 K + 1 个近邻，并从结果中去掉索引等于 i 的点。
frame_tree.nearestKSearch(featsDownBody->points[i], K + 1,
                          indices, squared_distances);
```

若返回的有效邻点不足 $K$ 个，则该点局部平面拟合失败，按下文规则跳过该观测并禁止入图。局部平面拟合误差使用这 $K$ 个邻点计算；若要检测单个点偏离其邻域的情况，可另外计算被评估点到该平面的距离。

邻域点到局部平面的 RMS 拟合误差定义为：

$$
e_i=
\sqrt{\frac{1}{K}\sum_{j=1}^{K}
\left(\mathbf n_i^{F\,T}\mathbf x_{ij}+d_i^F\right)^2}.
$$

初版以 $e_i$ 作为协方差膨胀指标。拟合邻域排除被评估点自身，以免单个离群点参与拟合后降低自己的误差。

如果邻点不足或局部平面无法有效拟合，则该点无法形成可靠的点面观测：跳过该观测，并禁止该点进入地图。初版暂不增加边缘、角点或跨表面邻域识别逻辑，需通过正常场景数据评估其误报影响。

可选的后续增强是计算目标点到其邻域平面的距离：

$$
\delta_i=\left|\mathbf n_i^{F\,T}\mathbf x_i+d_i^F\right|.
$$

若实验发现局部邻域整体拟合正常、但个别异常点漏检，再将 $\delta_i$ 纳入可靠性指标。第一版不要求该项。

## 4. 误差到观测协方差的映射

设 $R_{L,0}$ 是现有 LiDAR 点面残差的基础方差，设置误差下限 $e_{\mathrm{low}}$、上限 $e_{\mathrm{high}}$，以及最大方差 $R_{L,\max}$：

$$
R_{L,i}^{\mathrm{eff}}=
\begin{cases}
R_{L,0}, & e_i\le e_{\mathrm{low}},\\[4pt]
R_{L,0}+(R_{L,\max}-R_{L,0})
\dfrac{e_i-e_{\mathrm{low}}}{e_{\mathrm{high}}-e_{\mathrm{low}}},
&e_{\mathrm{low}}<e_i<e_{\mathrm{high}},\\[10pt]
R_{L,\max}, & e_i\ge e_{\mathrm{high}}.
\end{cases}
$$

拟合误差在正常范围内时使用基础方差；误差增大时线性膨胀方差；达到上限后封顶。初版不因误差超过上限直接丢弃已有有效点面观测，而是使用 $R_{L,\max}$，让该点对滤波的贡献变得很小。只有无法有效拟合平面、无法构造观测等情况才直接剔除。

阈值应使用正常场景数据标定，并考虑 LiDAR 误差随距离变化的情况。可按距离段估计正常拟合误差分布，再确定相应阈值；具体数值需通过正常与烟雾数据实验确定。

## 5. IESKF 联合更新

对所有有效 LiDAR 点堆叠残差和雅可比：

$$
\mathbf r_L=\begin{bmatrix}r_1^L&\cdots&r_{N_L}^L\end{bmatrix}^T,
\qquad
\mathbf H_L=\begin{bmatrix}(\mathbf H_1^L)^T&\cdots&(\mathbf H_{N_L}^L)^T\end{bmatrix}^T.
$$

LiDAR 观测协方差为逐点方差构成的对角矩阵：

$$
\mathbf R_L^{\mathrm{eff}}=
\operatorname{diag}\left(
R_{L,1}^{\mathrm{eff}},\ldots,R_{L,N_L}^{\mathrm{eff}}
\right).
$$

Radar 观测沿用现有 GaRLIO 模型，记其残差、雅可比和协方差为 $\mathbf r_R$、$\mathbf H_R$、$\mathbf R_R$。假设 LiDAR 与 Radar 观测噪声互不相关，则联合观测为：

$$
\mathbf r=\begin{bmatrix}\mathbf r_L\\\mathbf r_R\end{bmatrix},
\qquad
\mathbf H=\begin{bmatrix}\mathbf H_L\\\mathbf H_R\end{bmatrix},
\qquad
\mathbf R=\begin{bmatrix}
\mathbf R_L^{\mathrm{eff}}&\mathbf 0\\
\mathbf 0&\mathbf R_R
\end{bmatrix}.
$$

IESKF 按现有迭代更新流程使用联合观测。以标准 Kalman 更新形式表示，其增益为：

$$
\mathbf K=\mathbf P\mathbf H^T
\left(\mathbf H\mathbf P\mathbf H^T+\mathbf R\right)^{-1}.
$$

因此，低可信 LiDAR 点的观测协方差增大后，其信息贡献下降；Radar 观测模型不变，其相对贡献自然增大。实现时应将逐点协方差一致地用于现有 IESKF 的加权更新，不能通过缩放残差或修改雅可比来替代。

### 5.1 与现有更新分支的兼容方式

GaRLIO 当前按观测总行数 `h_size` 是否小于状态自由度 23 选择更新分支。第一版自适应方案保留这一分支行为：

- 当 `h_size < 23` 时，继续使用现有的小观测数回退分支及其当前协方差处理，不在该分支启用逐点自适应 LiDAR 协方差。
- 当 `h_size >= 23` 并进入现有使用 `lidar_weight` 和 `vel_cov` 的信息形式更新分支时，才将自适应后的逐点 LiDAR 方差写入 `lidar_weight`；Radar 仍使用原有 `vel_cov`。

因此，自适应融合只改变观测数足够、进入加权信息形式分支时的 LiDAR 权重，不改变小观测数时的现有回退逻辑。

### 5.2 逐点方差与观测行的对应

`lidar_weight` 是逐点观测方差的向量表示，不是显式存储的完整矩阵。当前每个点面残差是一个标量，因此 LiDAR 协方差为对角形式：

$$
\mathbf R_L^{\mathrm{eff}}=
\operatorname{diag}\left(
R_{L,1}^{\mathrm{eff}},\ldots,R_{L,N_L}^{\mathrm{eff}}
\right),
\qquad
\texttt{lidar\_weight}[i]=R_{L,i}^{\mathrm{eff}}.
$$

每次 IESKF 迭代重新组装 LiDAR 有效观测时，必须同步清空并重建 `lidar_weight`，按与残差和雅可比完全相同的点顺序写入当前方差。也就是说，`lidar_weight[i]` 必须对应当前第 $i$ 条 LiDAR 残差/雅可比行，不能读取之前迭代或之前帧累积留下的旧方差。若 IESKF 在同一帧内重新匹配并再次组装观测，也要用该轮当前点的拟合误差重新生成对应权重。

## 6. 地图插入策略

滤波使用连续协方差权重，地图插入使用独立的准入判定：

- 达到地图准入可靠性要求的 LiDAR 点，才可参与地图更新。
- 低可信点不插入地图。
- 局部平面拟合失败或邻点不足的点不插入地图。
- 第一版不为低可信点维护跨帧点对应关系，也不做多帧支持累计。

地图准入阈值可以比“仍可为当前滤波提供少量信息”的阈值更严格。具体的准入阈值需要在实现和数据验证阶段确定。

## 7. Radar 与异常回退

在烟雾主要影响 LiDAR 的假设下，Radar 的 Doppler 残差、雅可比和基础协方差保持原样。Radar 是否有效仍由 Radar 自身质量决定，例如速度估计是否成功、内点数或 Doppler 残差是否满足现有条件。

基于当前状态与 Radar 速度不一致而关闭 Radar 的跨传感器判断应暂时禁用，避免 LiDAR 退化造成状态偏差后，系统又误关闭正常 Radar 约束。异常回退流程也应保留有效 Radar 约束，不应通过只使用 LiDAR 重算来绕开 Radar。

## 8. 初版限制与验证重点

- 当前帧局部平面误差是几何可靠性代理量，不是烟雾浓度测量。
- 正常的非平面结构、稀疏点云或运动物体也可能造成拟合误差增大。
- 一片散射点如果恰好形成近似平面，局部拟合误差可能仍较小；地图点面残差可作为补充证据，但不能保证识别所有烟雾点。
- 用正常场景数据检查误降权和地图点损失；用浓烟场景检查定位漂移、LiDAR 降权是否及时、Radar 是否仍有效参与更新，以及低可信点是否被阻止入图。
- 重点调节参数为邻域点数 $K$、误差阈值 $e_{\mathrm{low}}$、$e_{\mathrm{high}}$、最大协方差 $R_{L,\max}$ 和地图准入阈值。

