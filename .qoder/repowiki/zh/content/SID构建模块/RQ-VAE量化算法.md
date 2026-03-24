# RQ-VAE量化算法

<cite>
**本文引用的文件列表**
- [rq/models/rqvae.py](file://MiniOneRec-main/rq/models/rqvae.py)
- [rq/models/rq.py](file://MiniOneRec-main/rq/models/rq.py)
- [rq/models/layers.py](file://MiniOneRec-main/rq/models/layers.py)
- [rq/models/vq.py](file://MiniOneRec-main/rq/models/vq.py)
- [rq/rqvae.py](file://MiniOneRec-main/rq/rqvae.py)
- [rq/trainer.py](file://MiniOneRec-main/rq/trainer.py)
- [rq/datasets.py](file://MiniOneRec-main/rq/datasets.py)
- [rq/generate_indices.py](file://MiniOneRec-main/rq/generate_indices.py)
- [rq/rqvae.sh](file://MiniOneRec-main/rq/rqvae.sh)
- [requirements.txt](file://MiniOneRec-main/requirements.txt)
- [README.md](file://MiniOneRec-main/README.md)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能与训练策略](#性能与训练策略)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录：参数与使用指南](#附录参数与使用指南)

## 简介
本技术文档围绕三层残差向量量化（Residual Quantizer, RQ-VAE）在推荐系统中的应用展开，系统性阐述其核心原理、网络架构、训练流程与工程实现。RQ-VAE通过多级向量量化器逐层重构输入嵌入，形成离散的语义索引（SID），用于后续生成式推荐流水线。本文将从代码层面解析：
- 残差向量量化层的设计思想与数学实现
- 量化损失权重、K-means初始化与Sinkhorn优化
- 模型配置参数、训练策略与性能优化技巧
- 在推荐系统中进行商品语义编码的具体步骤与最佳实践

## 项目结构
该仓库以“RQ-VAE”为核心模块，配合数据集加载、训练器、指标评估与索引生成工具，形成端到端的训练与推理链路。

```mermaid
graph TB
subgraph "RQ-VAE核心"
A["models/rqvae.py<br/>RQ-VAE模型"]
B["models/rq.py<br/>ResidualVectorQuantizer"]
C["models/vq.py<br/>VectorQuantizer"]
D["models/layers.py<br/>MLPLayers/KMeans/Sinkhorn"]
end
subgraph "训练与数据"
E["rq/rqvae.py<br/>命令行入口"]
F["rq/trainer.py<br/>Trainer训练循环"]
G["rq/datasets.py<br/>EmbDataset"]
H["rq/generate_indices.py<br/>生成SID索引"]
I["rq/rqvae.sh<br/>训练脚本"]
end
J["requirements.txt<br/>依赖清单"]
A --> B
B --> C
C --> D
E --> A
E --> F
F --> A
F --> G
H --> A
I --> E
J --> E
```

图表来源
- [rq/models/rqvae.py:10-66](file://MiniOneRec-main/rq/models/rqvae.py#L10-L66)
- [rq/models/rq.py:7-56](file://MiniOneRec-main/rq/models/rq.py#L7-L56)
- [rq/models/vq.py:7-102](file://MiniOneRec-main/rq/models/vq.py#L7-L102)
- [rq/models/layers.py:7-108](file://MiniOneRec-main/rq/models/layers.py#L7-L108)
- [rq/rqvae.py:52-95](file://MiniOneRec-main/rq/rqvae.py#L52-L95)
- [rq/trainer.py:14-256](file://MiniOneRec-main/rq/trainer.py#L14-L256)
- [rq/datasets.py:6-40](file://MiniOneRec-main/rq/datasets.py#L6-L40)
- [rq/generate_indices.py:1-151](file://MiniOneRec-main/rq/generate_indices.py#L1-L151)
- [rq/rqvae.sh:1-7](file://MiniOneRec-main/rq/rqvae.sh#L1-L7)

章节来源
- [rq/models/rqvae.py:10-85](file://MiniOneRec-main/rq/models/rqvae.py#L10-L85)
- [rq/models/rq.py:7-56](file://MiniOneRec-main/rq/models/rq.py#L7-L56)
- [rq/models/vq.py:7-102](file://MiniOneRec-main/rq/models/vq.py#L7-L102)
- [rq/models/layers.py:7-108](file://MiniOneRec-main/rq/models/layers.py#L7-L108)
- [rq/rqvae.py:14-95](file://MiniOneRec-main/rq/rqvae.py#L14-L95)
- [rq/trainer.py:14-256](file://MiniOneRec-main/rq/trainer.py#L14-L256)
- [rq/datasets.py:6-40](file://MiniOneRec-main/rq/datasets.py#L6-L40)
- [rq/generate_indices.py:1-151](file://MiniOneRec-main/rq/generate_indices.py#L1-L151)
- [rq/rqvae.sh:1-7](file://MiniOneRec-main/rq/rqvae.sh#L1-L7)
- [requirements.txt:1-140](file://MiniOneRec-main/requirements.txt#L1-L140)

## 核心组件
- RQ-VAE模型：由编码器MLP、三层残差向量量化器、解码器MLP组成，支持重建损失与量化损失的加权组合。
- 残差向量量化器：按序对残差进行逐层量化，输出聚合后的量化向量与每层量化指标。
- 向量量化器：单层VQ，支持随机初始化或K-means初始化，并可选使用Sinkhorn算法进行软分配优化。
- 训练器：封装优化器、学习率调度、梯度裁剪、碰撞率评估与模型保存逻辑。
- 数据集：加载预计算的商品文本嵌入，自动处理NaN/Inf并统计基本统计信息。
- 索引生成：基于已训练模型批量生成SID索引文件，解决冲突并保证唯一性。

章节来源
- [rq/models/rqvae.py:10-85](file://MiniOneRec-main/rq/models/rqvae.py#L10-L85)
- [rq/models/rq.py:7-56](file://MiniOneRec-main/rq/models/rq.py#L7-L56)
- [rq/models/vq.py:7-102](file://MiniOneRec-main/rq/models/vq.py#L7-L102)
- [rq/trainer.py:14-256](file://MiniOneRec-main/rq/trainer.py#L14-L256)
- [rq/datasets.py:6-40](file://MiniOneRec-main/rq/datasets.py#L6-L40)
- [rq/generate_indices.py:1-151](file://MiniOneRec-main/rq/generate_indices.py#L1-L151)

## 架构总览
RQ-VAE采用自编码器框架，编码器将高维嵌入映射至潜空间；三层残差VQ逐层重构，形成离散表示；解码器将量化后的潜变量还原为近似输入，从而实现语义压缩与离散化。

```mermaid
sequenceDiagram
participant U as "用户"
participant M as "RQ-VAE模型"
participant ENC as "编码器MLP"
participant RQ as "残差VQ层"
participant VQ1 as "VQ层1"
participant VQ2 as "VQ层2"
participant VQ3 as "VQ层3"
participant DEC as "解码器MLP"
U->>ENC : 输入嵌入x
ENC-->>M : 编码潜变量z_e
M->>RQ : 残差逐层量化
RQ->>VQ1 : 第一层残差r1
VQ1-->>RQ : 量化结果z1, 指标idx1
RQ->>VQ2 : 残差r2 = r1 - z1
VQ2-->>RQ : 量化结果z2, 指标idx2
RQ->>VQ3 : 残差r3 = r2 - z2
VQ3-->>RQ : 量化结果z3, 指标idx3
RQ-->>M : 聚合量化z_q = z1+z2+z3
M->>DEC : 解码z_q
DEC-->>U : 重建输出x'
```

图表来源
- [rq/models/rqvae.py:61-66](file://MiniOneRec-main/rq/models/rqvae.py#L61-L66)
- [rq/models/rq.py:39-56](file://MiniOneRec-main/rq/models/rq.py#L39-L56)
- [rq/models/vq.py:63-99](file://MiniOneRec-main/rq/models/vq.py#L63-L99)

## 详细组件分析

### RQ-VAE模型（自编码器）
- 结构要点
  - 编码器：MLP层序列，维度由输入维度逐步压缩至潜维e_dim。
  - 残差VQ：三层向量量化器，逐层对残差进行量化，输出聚合的量化向量与平均量化损失。
  - 解码器：编码器维度的逆序MLP，将z_q还原为x'。
  - 损失函数：重建损失（MSE/L1）与量化损失加权求和。
- 关键接口
  - 前向：返回重建输出、量化损失与量化索引。
  - 获取索引：仅前向编码与量化，返回每层量化索引。
  - 计算总损失：根据选择的重建损失类型与量化权重组合。

```mermaid
classDiagram
class RQVAE {
+int in_dim
+int[] num_emb_list
+int e_dim
+int[] layers
+float dropout_prob
+bool bn
+string loss_type
+float quant_loss_weight
+float beta
+bool kmeans_init
+int kmeans_iters
+float[] sk_epsilons
+int sk_iters
+forward(x, use_sk) -> (out, rq_loss, indices)
+get_indices(xs, use_sk) -> indices
+compute_loss(out, quant_loss, xs) -> (total_loss, recon_loss)
}
class ResidualVectorQuantizer {
+int[] n_e_list
+int e_dim
+int num_quantizers
+float beta
+bool kmeans_init
+int kmeans_iters
+float[] sk_epsilons
+int sk_iters
+forward(x, use_sk) -> (x_q, mean_losses, all_indices)
+get_codebook() -> codebooks_stack
}
class VectorQuantizer {
+int n_e
+int e_dim
+float beta
+bool kmeans_init
+int kmeans_iters
+float sk_epsilon
+int sk_iters
+get_codebook() -> weight
+get_codebook_entry(indices, shape) -> z_q
+init_emb(data) -> void
+forward(x, use_sk) -> (x_q, loss, indices)
}
class MLPLayers {
+forward(input_feature) -> output
}
RQVAE --> ResidualVectorQuantizer : "包含"
ResidualVectorQuantizer --> VectorQuantizer : "包含多个"
RQVAE --> MLPLayers : "编码器/解码器"
```

图表来源
- [rq/models/rqvae.py:10-85](file://MiniOneRec-main/rq/models/rqvae.py#L10-L85)
- [rq/models/rq.py:7-56](file://MiniOneRec-main/rq/models/rq.py#L7-L56)
- [rq/models/vq.py:7-102](file://MiniOneRec-main/rq/models/vq.py#L7-L102)
- [rq/models/layers.py:7-44](file://MiniOneRec-main/rq/models/layers.py#L7-L44)

章节来源
- [rq/models/rqvae.py:10-85](file://MiniOneRec-main/rq/models/rqvae.py#L10-L85)

### 残差向量量化器（RQ）
- 设计思想
  - 将一次量化分解为多层，每层对当前残差进行量化，最终聚合得到z_q。
  - 通过逐层残差，提升对复杂分布的拟合能力，降低单层量化误差。
- 数学实现
  - 对第k层：x_k = residual_{k-1}，量化后得到z_k与indices_k，更新residual_{k} = residual_{k-1} - z_k。
  - 最终：z_q = Σ z_k，量化损失取各层损失均值。
- 关键点
  - 支持是否启用Sinkhorn软分配（use_sk）。
  - 可通过sk_epsilons为每层设置不同的epsilon。

```mermaid
flowchart TD
Start(["进入RQ.forward"]) --> Init["初始化x_q=0, residual=x"]
Init --> Loop{"遍历每层VQ"}
Loop --> |是| Quant["调用VQ.forward(residual, use_sk)"]
Quant --> Update["更新: residual = residual - z_k<br/>x_q = x_q + z_k"]
Update --> Collect["收集loss与indices"]
Collect --> Loop
Loop --> |否| MeanLoss["计算所有量化损失均值"]
MeanLoss --> Pack["打包: 返回(x_q, mean_losses, all_indices)"]
Pack --> End(["结束"])
```

图表来源
- [rq/models/rq.py:39-56](file://MiniOneRec-main/rq/models/rq.py#L39-L56)

章节来源
- [rq/models/rq.py:7-56](file://MiniOneRec-main/rq/models/rq.py#L7-L56)

### 向量量化器（VQ）
- 初始化策略
  - 随机初始化：权重在均匀分布范围内采样。
  - K-means初始化：在训练初期使用KMeans聚类中心初始化嵌入权重，加速收敛。
- 分配策略
  - 硬分配：直接选择最小距离的码本索引。
  - 软分配：使用Sinkhorn算法对距离矩阵进行归一化，得到概率分配Q，再取最大列索引。
- 损失函数
  - codebook_loss：x_q与x的梯度一致，鼓励码本更新。
  - commitment_loss：x_q与x的梯度被截断，鼓励潜变量稳定。
  - 总损失：codebook_loss + β * commitment_loss。

```mermaid
flowchart TD
Enter(["进入VQ.forward"]) --> Flatten["展平输入latent"]
Flatten --> CheckInit{"是否未初始化且处于训练态?"}
CheckInit --> |是| KMeans["KMeans初始化嵌入权重"]
CheckInit --> |否| Dist["计算距离矩阵d"]
KMeans --> Dist
Dist --> UseSK{"是否启用Sinkhorn且epsilon>0?"}
UseSK --> |否| Hard["硬分配: argmin(d)"]
UseSK --> |是| Soft["软分配: Sinkhorn(d, epsilon, iters) -> Q"]
Soft --> Argmax["indices = argmax(Q, dim=-1)"]
Hard --> Embed["查表得到x_q"]
Argmax --> Embed
Embed --> Loss["计算codebook_loss与commitment_loss"]
Loss --> Preserve["梯度保留: x_q = x + (x_q - x).detach()"]
Preserve --> Indices["重塑indices并返回"]
```

图表来源
- [rq/models/vq.py:63-99](file://MiniOneRec-main/rq/models/vq.py#L63-L99)
- [rq/models/layers.py:85-108](file://MiniOneRec-main/rq/models/layers.py#L85-L108)

章节来源
- [rq/models/vq.py:7-102](file://MiniOneRec-main/rq/models/vq.py#L7-L102)
- [rq/models/layers.py:69-108](file://MiniOneRec-main/rq/models/layers.py#L69-L108)

### 训练器（Trainer）
- 优化器与调度
  - 支持Adam/SGD/Adagrad/RMSprop/AdamW等优化器。
  - 学习率调度支持线性预热与常数预热。
- 训练循环
  - 前向：模型输出重建、量化损失与索引。
  - 损失：重建损失与量化损失加权求和。
  - 反向：梯度裁剪、优化器更新、学习率调度。
- 评估与保存
  - 定期评估碰撞率（不同样本映射到相同SID组合的比例）。
  - 保存最佳模型（按损失与碰撞率）并维护最近若干检查点。

```mermaid
sequenceDiagram
participant T as "Trainer"
participant O as "优化器"
participant S as "学习率调度"
participant M as "RQ-VAE模型"
participant D as "数据加载器"
loop 每个epoch
T->>D : 迭代批次
D-->>T : 批次张量
T->>O : 清零梯度
T->>M : 前向(out, rq_loss, indices)
T->>M : 计算总损失(loss, loss_recon)
T->>T : 检查NaN
T->>M : 反向传播
T->>O : 梯度裁剪与更新
T->>S : 步进学习率
opt T->>T : 记录统计
end
T->>M : 评估碰撞率
T->>T : 保存最佳模型
```

图表来源
- [rq/trainer.py:98-125](file://MiniOneRec-main/rq/trainer.py#L98-L125)
- [rq/trainer.py:127-152](file://MiniOneRec-main/rq/trainer.py#L127-L152)
- [rq/trainer.py:187-251](file://MiniOneRec-main/rq/trainer.py#L187-L251)

章节来源
- [rq/trainer.py:14-256](file://MiniOneRec-main/rq/trainer.py#L14-L256)

### 数据集（EmbDataset）
- 功能
  - 加载预计算的物品嵌入文件（Numpy数组）。
  - 自动检测并替换NaN/Inf为0，避免训练不稳定。
  - 提供维度信息供模型构造网络。
- 注意
  - 嵌入需为浮点型，建议预先归一化或标准化。

章节来源
- [rq/datasets.py:6-40](file://MiniOneRec-main/rq/datasets.py#L6-L40)

### 索引生成（generate_indices）
- 目的
  - 基于已训练模型，对全量物品生成SID索引文件，用于后续SFT/RL阶段。
- 流程
  - 加载模型与数据，批量获取每层量化索引。
  - 若存在冲突（同一SID组合被多个物品映射），启用Sinkhorn软分配再次量化，直至冲突消除。
  - 输出JSON格式的SID索引字典。

```mermaid
flowchart TD
Load(["加载模型与数据"]) --> Batch["批量推理获取indices"]
Batch --> Check{"是否存在冲突?"}
Check --> |否| Dump["写入JSON索引文件"]
Check --> |是| Soft["对冲突样本启用use_sk重量化"]
Soft --> ReBatch["重新批量推理更新indices"]
ReBatch --> Check
Dump --> End(["完成"])
```

图表来源
- [rq/generate_indices.py:86-151](file://MiniOneRec-main/rq/generate_indices.py#L86-L151)

章节来源
- [rq/generate_indices.py:1-151](file://MiniOneRec-main/rq/generate_indices.py#L1-L151)

## 依赖关系分析
- 组件耦合
  - RQ-VAE依赖MLPLayers构建编码器/解码器，依赖ResidualVectorQuantizer实现三层量化。
  - ResidualVectorQuantizer内部聚合多个VectorQuantizer，彼此独立但共享相同的潜维与β。
  - VectorQuantizer依赖KMeans与Sinkhorn算法实现初始化与软分配。
- 外部依赖
  - PyTorch、Scikit-learn（KMeans）、Transformers（学习率调度）。
- 潜在环依赖
  - 模块间均为单向依赖，无循环导入风险。

```mermaid
graph LR
RQVAE["RQ-VAE"] --> RQL["ResidualVectorQuantizer"]
RQL --> VQ["VectorQuantizer"]
VQ --> KMeans["KMeans(MLPLayers)"]
VQ --> Sink["Sinkhorn(MLPLayers)"]
RQVAE --> MLP["MLPLayers"]
Train["Trainer"] --> RQVAE
Train --> DS["EmbDataset"]
Gen["generate_indices"] --> RQVAE
```

图表来源
- [rq/models/rqvae.py:47-59](file://MiniOneRec-main/rq/models/rqvae.py#L47-L59)
- [rq/models/rq.py:24-30](file://MiniOneRec-main/rq/models/rq.py#L24-L30)
- [rq/models/vq.py:4-4](file://MiniOneRec-main/rq/models/vq.py#L4-L4)
- [rq/models/layers.py:69-108](file://MiniOneRec-main/rq/models/layers.py#L69-L108)
- [rq/trainer.py:16-47](file://MiniOneRec-main/rq/trainer.py#L16-L47)
- [rq/datasets.py:6-40](file://MiniOneRec-main/rq/datasets.py#L6-L40)
- [rq/generate_indices.py:61-79](file://MiniOneRec-main/rq/generate_indices.py#L61-L79)

章节来源
- [rq/models/rqvae.py:10-85](file://MiniOneRec-main/rq/models/rqvae.py#L10-L85)
- [rq/models/rq.py:7-56](file://MiniOneRec-main/rq/models/rq.py#L7-L56)
- [rq/models/vq.py:7-102](file://MiniOneRec-main/rq/models/vq.py#L7-L102)
- [rq/models/layers.py:7-108](file://MiniOneRec-main/rq/models/layers.py#L7-L108)
- [rq/trainer.py:14-256](file://MiniOneRec-main/rq/trainer.py#L14-L256)
- [rq/datasets.py:6-40](file://MiniOneRec-main/rq/datasets.py#L6-L40)
- [rq/generate_indices.py:1-151](file://MiniOneRec-main/rq/generate_indices.py#L1-L151)

## 性能与训练策略
- 初始化与收敛
  - K-means初始化可显著提升早期收敛稳定性，建议在大规模数据上开启。
  - 使用BN与Dropout有助于正则化，防止过拟合。
- 分配策略
  - Sinkhorn软分配可缓解硬分配的不连续性，提高训练稳定性；但会增加计算开销。
  - 不同层可设置不同epsilon，通常底层更严格（较小epsilon）以获得更稳定的离散表示。
- 损失平衡
  - 量化损失权重与β共同控制码本更新与潜变量稳定性之间的平衡。
  - 重建损失类型（MSE/L1）影响对异常值的敏感度，L1对异常值更鲁棒。
- 训练技巧
  - 梯度裁剪（如范数上限1.0）可抑制梯度爆炸。
  - 学习率调度结合warmup可提升前期稳定性。
  - 评估碰撞率作为离散质量指标，指导超参调整。
- 推理优化
  - 生成SID时可关闭软分配以加速推理。
  - 对冲突样本启用软分配重量化，确保全局唯一性。

章节来源
- [rq/models/vq.py:40-49](file://MiniOneRec-main/rq/models/vq.py#L40-L49)
- [rq/models/vq.py:74-84](file://MiniOneRec-main/rq/models/vq.py#L74-L84)
- [rq/trainer.py:117-121](file://MiniOneRec-main/rq/trainer.py#L117-L121)
- [rq/generate_indices.py:106-133](file://MiniOneRec-main/rq/generate_indices.py#L106-L133)

## 故障排查指南
- NaN损失
  - 训练过程中若出现NaN，应检查数据预处理（NaN/Inf替换）、学习率、梯度裁剪阈值与损失类型。
  - 参考训练器中的NaN检查逻辑。
- 冲突率过高
  - 降低量化维度e_dim或增大每层码本容量num_emb_list。
  - 调整sk_epsilons，使底层更稳定，顶层更具探索性。
  - 生成索引时启用软分配重量化，减少冲突。
- 收敛缓慢
  - 开启K-means初始化，适当提高学习率或缩短warmup步数。
  - 检查MLP层数与激活函数设置，避免过深导致梯度消失。
- 设备与内存
  - 确认GPU可用，合理设置batch_size与pin_memory。
  - 大规模数据建议分批加载与持久化中间结果。

章节来源
- [rq/trainer.py:93-96](file://MiniOneRec-main/rq/trainer.py#L93-L96)
- [rq/datasets.py:14-26](file://MiniOneRec-main/rq/datasets.py#L14-L26)
- [rq/generate_indices.py:114-133](file://MiniOneRec-main/rq/generate_indices.py#L114-L133)

## 结论
RQ-VAE通过三层残差向量量化实现了对商品嵌入的高效离散化，为生成式推荐提供了高质量的SID表示。其核心优势在于：
- 逐层残差重构提升了对复杂分布的拟合能力；
- K-means初始化与可选的Sinkhorn软分配增强了收敛稳定性与离散质量；
- 明确的损失设计平衡了重建精度与码本稳定性。

在推荐系统实践中，建议结合数据规模与资源约束，合理设置量化层级、码本容量与分配策略，并通过碰撞率等指标持续优化。

## 附录：参数与使用指南

### 模型配置参数
- 输入维度与网络
  - in_dim：输入嵌入维度
  - layers：编码器/解码器隐藏层维度列表
  - e_dim：潜空间维度
  - dropout_prob/bn：正则化与批归一化开关
- 量化相关
  - num_emb_list：每层码本容量列表（长度即层数）
  - beta：承诺损失权重
  - kmeans_init/kmeans_iters：K-means初始化开关与迭代次数
  - sk_epsilons/sk_iters：每层Sinkhorn epsilon与迭代次数
- 损失与训练
  - loss_type：重建损失类型（mse/l1）
  - quant_loss_weight：量化损失权重

章节来源
- [rq/models/rqvae.py:11-44](file://MiniOneRec-main/rq/models/rqvae.py#L11-L44)
- [rq/models/rq.py:13-23](file://MiniOneRec-main/rq/models/rq.py#L13-L23)
- [rq/models/vq.py:9-19](file://MiniOneRec-main/rq/models/vq.py#L9-L19)

### 训练与推理命令
- 训练入口
  - 命令行参数详见训练脚本与入口文件，包括学习率、批次大小、优化器、学习率调度、设备等。
- 训练脚本
  - 提供一键训练脚本，便于快速启动。
- 推理与索引生成
  - 使用generate_indices.py对全量物品生成SID索引，必要时启用软分配消除冲突。

章节来源
- [rq/rqvae.py:14-49](file://MiniOneRec-main/rq/rqvae.py#L14-L49)
- [rq/rqvae.sh:1-7](file://MiniOneRec-main/rq/rqvae.sh#L1-L7)
- [rq/generate_indices.py:44-79](file://MiniOneRec-main/rq/generate_indices.py#L44-L79)

### 依赖与环境
- Python版本与关键依赖见requirements.txt，确保安装完整以避免运行时错误。

章节来源
- [requirements.txt:1-140](file://MiniOneRec-main/requirements.txt#L1-L140)

### 在推荐系统中的应用步骤
- 数据准备：使用文本到嵌入工具生成物品嵌入，确保无NaN/Inf。
- 训练RQ-VAE：设置合理的层数、码本容量与分配策略，监控重建损失与碰撞率。
- 生成SID：对全量物品生成索引文件，解决冲突后用于下游SFT/RL。
- 下游任务：将SID作为离散动作空间，接入SFT与RL训练流程。

章节来源
- [README.md:194-246](file://MiniOneRec-main/README.md#L194-L246)
- [rq/datasets.py:6-40](file://MiniOneRec-main/rq/datasets.py#L6-L40)
- [rq/rqvae.py:69-90](file://MiniOneRec-main/rq/rqvae.py#L69-L90)
- [rq/generate_indices.py:86-151](file://MiniOneRec-main/rq/generate_indices.py#L86-L151)