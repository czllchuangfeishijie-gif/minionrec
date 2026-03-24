# 监督微调（SFT）

<cite>
**本文引用的文件列表**
- [sft.py](file://MiniOneRec-main/sft.py)
- [sft_gpr.py](file://MiniOneRec-main/sft_gpr.py)
- [data.py](file://MiniOneRec-main/data.py)
- [README.md](file://MiniOneRec-main/README.md)
- [sft.sh](file://MiniOneRec-main/sft.sh)
- [requirements.txt](file://MiniOneRec-main/requirements.txt)
- [zero2_opt.yaml](file://MiniOneRec-main/config/zero2_opt.yaml)
- [convert_dataset.py](file://MiniOneRec-main/convert_dataset.py)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能与优化](#性能与优化)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录：最佳实践与参数配置](#附录最佳实践与参数配置)

## 简介
本文件面向监督微调（Supervised Fine-Tuning, SFT）模块的技术文档，聚焦于“基于历史行为序列”的推荐模型微调流程。内容涵盖数据加载、模型初始化、训练配置与优化策略；重点解释 TokenExtender 类如何扩展词表以适配 SID 索引，以及参数冻结机制的实现；梳理不同数据集类型的组合策略（SidSFTDataset、SidItemFeatDataset、FusionSeqRecDataset 等）；分析学习率调度、梯度累积与分布式训练支持；并给出训练参数配置、早停回调机制与模型保存策略，最后总结 SFT 训练的最佳实践与性能优化建议。

## 项目结构
SFT 模块位于 MiniOneRec 主仓库中，核心入口脚本为 sft.py，配套数据管道在 data.py 中定义，另有 sft_gpr.py 提供 GPR 风格的 VAFT 训练器变体。训练脚本通过 sft.sh 启动，依赖 requirements.txt 的环境包，可选使用 Deepspeed 配置（zero2_opt.yaml）进行零冗余优化。

```mermaid
graph TB
A["sft.py<br/>SFT 训练入口"] --> B["data.py<br/>数据集与预处理"]
A --> C["transformers.Trainer<br/>训练循环"]
A --> D["TokenExtender<br/>词表扩展"]
A --> E["EarlyStoppingCallback<br/>早停回调"]
A --> F["Deepspeed 配置<br/>zero2_opt.yaml"]
G["sft.sh<br/>启动脚本"] --> A
H["requirements.txt<br/>依赖声明"] --> A
I["convert_dataset.py<br/>数据格式转换"] --> B
```

图表来源
- [sft.py:90-273](file://MiniOneRec-main/sft.py#L90-L273)
- [data.py:397-467](file://MiniOneRec-main/data.py#L397-L467)
- [sft.sh:10-26](file://MiniOneRec-main/sft.sh#L10-L26)
- [requirements.txt:1-140](file://MiniOneRec-main/requirements.txt#L1-L140)
- [zero2_opt.yaml:7-19](file://MiniOneRec-main/config/zero2_opt.yaml#L7-L19)
- [convert_dataset.py:161-234](file://MiniOneRec-main/convert_dataset.py#L161-L234)

章节来源
- [sft.py:90-273](file://MiniOneRec-main/sft.py#L90-L273)
- [data.py:397-467](file://MiniOneRec-main/data.py#L397-L467)
- [sft.sh:10-26](file://MiniOneRec-main/sft.sh#L10-L26)
- [requirements.txt:1-140](file://MiniOneRec-main/requirements.txt#L1-L140)
- [zero2_opt.yaml:7-19](file://MiniOneRec-main/config/zero2_opt.yaml#L7-L19)
- [convert_dataset.py:161-234](file://MiniOneRec-main/convert_dataset.py#L161-L234)

## 核心组件
- 训练入口与主流程：负责解析命令行参数、构建模型与分词器、加载数据集、配置 Trainer、执行训练与保存。
- 数据集族：提供多种 SFT 数据源，包括基于 SID 的序列预测、语言对齐任务（sid2title/title2sid）、融合序列推荐等。
- TokenExtender：从 SID 索引文件中提取新 token，并动态扩展分词器与嵌入矩阵。
- 参数冻结与梯度掩码：在仅训练新增 token 嵌入时，对基础 LLM 参数进行冻结并在前向传播中屏蔽旧词表梯度。
- 学习率调度：提供余弦退火带预热的学习率函数。
- 分布式与优化：支持多卡 DDP 训练、梯度累积、bf16、可选 Deepspeed 零冗余优化。

章节来源
- [sft.py:90-273](file://MiniOneRec-main/sft.py#L90-L273)
- [data.py:397-467](file://MiniOneRec-main/data.py#L397-L467)
- [data.py:678-787](file://MiniOneRec-main/data.py#L678-L787)
- [data.py:1126-1330](file://MiniOneRec-main/data.py#L1126-L1330)
- [sft.py:30-56](file://MiniOneRec-main/sft.py#L30-L56)
- [sft.py:68-87](file://MiniOneRec-main/sft.py#L68-L87)

## 架构总览
下图展示 SFT 训练从数据到模型的关键交互路径，包括数据集拼接、分词器扩展、模型初始化、Trainer 配置与训练执行。

```mermaid
sequenceDiagram
participant CLI as "命令行参数"
participant SFT as "sft.py : train()"
participant DS as "数据集集合<br/>ConcatDataset"
participant TOK as "TokenExtender"
participant M as "AutoModelForCausalLM"
participant T as "transformers.Trainer"
participant CKPT as "检查点/保存"
CLI->>SFT : 解析参数与路径
SFT->>TOK : 加载 SID 索引并扩展词表
TOK-->>SFT : 新增 tokens 与扩展后的词表
SFT->>M : 初始化模型与分词器
SFT->>DS : 组合多个数据集SFT/特征/融合
SFT->>T : 创建 Trainer 并配置优化器/调度器
T->>M : 训练循环前向/反向/更新
T-->>CKPT : 保存最佳模型与最终检查点
```

图表来源
- [sft.py:134-160](file://MiniOneRec-main/sft.py#L134-L160)
- [sft.py:191-205](file://MiniOneRec-main/sft.py#L191-L205)
- [sft.py:226-267](file://MiniOneRec-main/sft.py#L226-L267)

章节来源
- [sft.py:134-160](file://MiniOneRec-main/sft.py#L134-L160)
- [sft.py:191-205](file://MiniOneRec-main/sft.py#L191-L205)
- [sft.py:226-267](file://MiniOneRec-main/sft.py#L226-L267)

## 详细组件分析

### 数据加载与数据集组合策略
- SidSFTDataset：以用户历史 SID 序列作为输入，预测下一个 SID，用于序列推荐任务。
- SidItemFeatDataset：语言对齐任务，将 SID 映射到标题或描述，或反向映射，增强语言-语义空间对齐。
- FusionSeqRecDataset：融合序列推荐，使用历史 SID 推测目标项的标题或描述，提升跨模态一致性。
- 其他变体：TitleHistory2SidSFTDataset、PreferenceSFTDataset、UserPreference2sidSFTDataset 等，分别针对标题序列到 SID、偏好驱动的序列预测等场景。

```mermaid
classDiagram
class BaseDataset {
+__getitem__(idx)
+get_inputs()
+generate_prompt(data_point)
}
class CSVBaseDataset {
+__init__(train_file, ...)
}
class JSONBaseDataset {
+__init__(item_file, index_file, ...)
}
class SidSFTDataset
class SidItemFeatDataset
class FusionSeqRecDataset
class TitleHistory2SidSFTDataset
class PreferenceSFTDataset
class UserPreference2sidSFTDataset
BaseDataset <|-- CSVBaseDataset
BaseDataset <|-- JSONBaseDataset
CSVBaseDataset <|-- SidSFTDataset
CSVBaseDataset <|-- TitleHistory2SidSFTDataset
CSVBaseDataset <|-- PreferenceSFTDataset
CSVBaseDataset <|-- UserPreference2sidSFTDataset
JSONBaseDataset <|-- SidItemFeatDataset
JSONBaseDataset <|-- FusionSeqRecDataset
```

图表来源
- [data.py:37-79](file://MiniOneRec-main/data.py#L37-L79)
- [data.py:87-98](file://MiniOneRec-main/data.py#L87-L98)
- [data.py:97-106](file://MiniOneRec-main/data.py#L97-L106)
- [data.py:397-467](file://MiniOneRec-main/data.py#L397-L467)
- [data.py:678-787](file://MiniOneRec-main/data.py#L678-L787)
- [data.py:1126-1330](file://MiniOneRec-main/data.py#L1126-L1330)
- [data.py:1332-1445](file://MiniOneRec-main/data.py#L1332-L1445)
- [data.py:1448-1626](file://MiniOneRec-main/data.py#L1448-L1626)
- [data.py:1629-1807](file://MiniOneRec-main/data.py#L1629-L1807)

章节来源
- [data.py:397-467](file://MiniOneRec-main/data.py#L397-L467)
- [data.py:678-787](file://MiniOneRec-main/data.py#L678-L787)
- [data.py:1126-1330](file://MiniOneRec-main/data.py#L1126-L1330)
- [data.py:1332-1445](file://MiniOneRec-main/data.py#L1332-L1445)
- [data.py:1448-1626](file://MiniOneRec-main/data.py#L1448-L1626)
- [data.py:1629-1807](file://MiniOneRec-main/data.py#L1629-L1807)

### TokenExtender 与词表扩展机制
- 功能：从 SID 索引文件中读取所有 token，去重排序后加入分词器，并相应调整嵌入矩阵大小。
- 使用时机：当提供 sid_index_path 且存在时，在模型初始化后、数据集构建前执行扩展。
- 与参数冻结联动：若启用 freeze_LLM，则仅对新增 token 对应的嵌入层允许梯度更新，其余参数冻结。

```mermaid
flowchart TD
Start(["开始"]) --> CheckIndex["检查 sid_index_path 是否存在"]
CheckIndex --> |存在| LoadIdx["加载 .index.json"]
CheckIndex --> |不存在| SkipExt["跳过扩展"]
LoadIdx --> Extract["提取所有 token 并去重排序"]
Extract --> AddTokens["添加到分词器"]
AddTokens --> ResizeEmb["resize_token_embeddings()"]
ResizeEmb --> FreezeCheck{"是否 freeze_LLM ?"}
FreezeCheck --> |是| MaskGrad["对旧词表梯度置零"]
FreezeCheck --> |否| End(["结束"])
MaskGrad --> End
SkipExt --> End
```

图表来源
- [sft.py:149-184](file://MiniOneRec-main/sft.py#L149-L184)
- [sft.py:30-56](file://MiniOneRec-main/sft.py#L30-L56)

章节来源
- [sft.py:149-184](file://MiniOneRec-main/sft.py#L149-L184)
- [sft.py:30-56](file://MiniOneRec-main/sft.py#L30-L56)

### 参数冻结与梯度掩码
- 冻结策略：遍历模型参数，将 requires_grad 设为 False；仅当存在新增 token 且已扩展词表时，对输入嵌入层的权重重新允许梯度。
- 梯度掩码：注册 hook 将旧词表对应行的梯度置零，确保只有新增 token 的嵌入参与更新。
- 可视化：下图展示冻结与梯度掩码的控制流。

```mermaid
flowchart TD
Init(["初始化"]) --> FreezeAll["冻结所有参数"]
FreezeAll --> CheckNewTokens{"是否存在新增 token ?"}
CheckNewTokens --> |否| Warn["警告：未添加新 token，全部冻结"]
CheckNewTokens --> |是| UnfreezeEmb["解冻输入嵌入层"]
UnfreezeEmb --> RegisterHook["注册梯度掩码 hook"]
RegisterHook --> TrainableCount["统计可训练参数数量"]
TrainableCount --> End(["结束"])
Warn --> End
```

图表来源
- [sft.py:161-190](file://MiniOneRec-main/sft.py#L161-L190)

章节来源
- [sft.py:161-190](file://MiniOneRec-main/sft.py#L161-L190)

### 训练配置与优化策略
- 批量与梯度累积：根据 batch_size 与 micro_batch_size 自动计算 gradient_accumulation_steps；在 DDP 下按 world_size 进一步折半。
- 学习率调度：提供余弦退火带预热的 LambdaLR，warmup_steps 固定为 20。
- 优化器与混合精度：默认 optim="adamw_torch"，bf16=True；可结合 Deepspeed 零冗余优化。
- 早停与评估：使用 EarlyStoppingCallback，eval_strategy="steps"，save_strategy="steps"，load_best_model_at_end=True。
- 分词器设置：pad_token 设置为 eos_token，padding_side="left"，保证生成一致性。

章节来源
- [sft.py:125-133](file://MiniOneRec-main/sft.py#L125-L133)
- [sft.py:231-259](file://MiniOneRec-main/sft.py#L231-L259)
- [sft.py:68-87](file://MiniOneRec-main/sft.py#L68-L87)

### 不同数据集类型的组合策略
- 组合方式：将多个数据集实例加入 ConcatDataset，形成统一训练集；验证集通常采用 SidSFTDataset。
- 组合目的：
  - SidSFTDataset：序列预测，学习历史到下一 SID 的映射。
  - SidItemFeatDataset：语言-语义对齐，提升 SID 与自然语言之间的双向理解。
  - FusionSeqRecDataset：融合标题/描述信息，增强跨模态一致性与泛化能力。
- 可选组合：TitleHistory2SidSFTDataset、PreferenceSFTDataset、UserPreference2sidSFTDataset 等，用于偏好建模与推理增强。

章节来源
- [sft.py:191-205](file://MiniOneRec-main/sft.py#L191-L205)
- [data.py:397-467](file://MiniOneRec-main/data.py#L397-L467)
- [data.py:678-787](file://MiniOneRec-main/data.py#L678-L787)
- [data.py:1126-1330](file://MiniOneRec-main/data.py#L1126-L1330)
- [data.py:1332-1445](file://MiniOneRec-main/data.py#L1332-L1445)
- [data.py:1448-1626](file://MiniOneRec-main/data.py#L1448-L1626)
- [data.py:1629-1807](file://MiniOneRec-main/data.py#L1629-L1807)

### 学习率调度、梯度累积与分布式训练
- 学习率调度：余弦退火带预热，预热阶段线性上升，随后余弦下降至最低比例。
- 梯度累积：自动根据 batch_size 与 micro_batch_size 计算步数；DDP 下进一步按 world_size 折半。
- 分布式训练：支持 torchrun 多进程；DDP 模式下 device_map 与 unused 参数配置由 Trainer 自动处理。

章节来源
- [sft.py:68-87](file://MiniOneRec-main/sft.py#L68-L87)
- [sft.py:125-133](file://MiniOneRec-main/sft.py#L125-L133)
- [sft.py:226-259](file://MiniOneRec-main/sft.py#L226-L259)

### 模型保存策略与检查点恢复
- 保存位置：trainer.save_model(output_dir) 保存完整模型；另存最终检查点到 output_dir/final_checkpoint。
- 恢复：可通过 resume_from_checkpoint 指定断点目录，Trainer 自动加载 pytorch_model.bin。

章节来源
- [sft.py:262-267](file://MiniOneRec-main/sft.py#L262-L267)

## 依赖关系分析
- 外部依赖：transformers、datasets、accelerate、deepspeed、bitsandbytes、wandb 等。
- 关键耦合点：
  - sft.py 依赖 data.py 中的数据集类与 TokenExtender。
  - Trainer 依赖 transformers 的 DataCollatorForSeq2Seq 与 EarlyStoppingCallback。
  - 可选 Deepspeed 零冗余优化通过 zero2_opt.yaml 配置。

```mermaid
graph TB
SFT["sft.py"] --> DAT["data.py"]
SFT --> TR["transformers.Trainer"]
SFT --> EXT["TokenExtender"]
SFT --> DSZ["zero2_opt.yaml"]
REQ["requirements.txt"] --> SFT
```

图表来源
- [sft.py:90-273](file://MiniOneRec-main/sft.py#L90-L273)
- [data.py:397-467](file://MiniOneRec-main/data.py#L397-L467)
- [requirements.txt:1-140](file://MiniOneRec-main/requirements.txt#L1-L140)
- [zero2_opt.yaml:7-19](file://MiniOneRec-main/config/zero2_opt.yaml#L7-L19)

章节来源
- [sft.py:90-273](file://MiniOneRec-main/sft.py#L90-L273)
- [data.py:397-467](file://MiniOneRec-main/data.py#L397-L467)
- [requirements.txt:1-140](file://MiniOneRec-main/requirements.txt#L1-L140)
- [zero2_opt.yaml:7-19](file://MiniOneRec-main/config/zero2_opt.yaml#L7-L19)

## 性能与优化
- 混合精度与设备并行：bf16 与多 GPU 并行可显著降低显存占用与加速训练。
- 梯度累积：在显存受限时提高有效 batch size，稳定训练。
- Deepspeed 零冗余优化：通过 zero_stage=2 减少优化器状态与梯度冗余，适合大模型训练。
- 词表扩展与冻结：仅训练新增 token 嵌入，减少参数规模与过拟合风险。
- 数据采样与缓存：合理设置 sample_frac 与 shuffle，避免数据偏差；必要时使用 HuggingFace Dataset 缓存。

[本节为通用指导，无需特定文件引用]

## 故障排查指南
- 词表扩展失败：确认 sid_index_path 路径正确且 .index.json 文件存在；检查 TokenExtender 的加载逻辑与新增 token 列表。
- 冻结参数无效：确保 freeze_LLM=True 且已成功扩展词表；检查注册的梯度掩码 hook 是否生效。
- 分布式训练异常：核对 torchrun 启动参数与 WORLD_SIZE/LOCAL_RANK 环境变量；DDP 下注意 unused 参数配置。
- 早停不生效：确认 EarlyStoppingCallback 已正确传入 Trainer；检查 eval_strategy 与 save_strategy 步长设置。
- 检查点恢复问题：确保 resume_from_checkpoint 指向包含 pytorch_model.bin 的目录。

章节来源
- [sft.py:149-184](file://MiniOneRec-main/sft.py#L149-L184)
- [sft.py:226-259](file://MiniOneRec-main/sft.py#L226-L259)

## 结论
SFT 模块通过“历史行为序列 + SID 语义空间”的联合训练，实现了从用户历史到下一物品的精准预测，并借助语言-语义对齐任务强化了模型的知识迁移能力。TokenExtender 与参数冻结机制有效控制了参数规模与过拟合风险；多数据集组合策略提升了模型的泛化与鲁棒性。配合 bf16、梯度累积与可选 Deepspeed 零冗余优化，可在大规模数据与多 GPU 环境下高效完成训练。

[本节为总结性内容，无需特定文件引用]

## 附录：最佳实践与参数配置

### 最佳实践
- 词表扩展优先：在训练前先扩展 SID 词表，再进行参数冻结与训练，确保新增 token 嵌入得到正确初始化。
- 数据集组合：至少包含 SidSFTDataset 与 SidItemFeatDataset，融合序列推荐数据可进一步提升效果。
- 分布式与混合精度：在多 GPU 环境下启用 bf16 与梯度累积；必要时使用 Deepspeed 零冗余优化。
- 早停与评估：开启 EarlyStoppingCallback，定期评估并保存最佳模型，避免过拟合。
- 检查点管理：合理设置 save_total_limit，避免磁盘占用过大；训练完成后保存最终检查点。

### 参数配置要点
- 基础模型与输出：base_model、output_dir、train_from_scratch。
- 数据与类别：train_file、eval_file、category、sid_index_path、item_meta_path。
- 训练超参：batch_size、micro_batch_size、num_epochs、learning_rate、cutoff_len、group_by_length。
- 冻结与扩展：freeze_LLM、train_from_scratch。
- 日志与可视化：wandb_project、wandb_run_name。
- 断点恢复：resume_from_checkpoint。

章节来源
- [sft.py:90-116](file://MiniOneRec-main/sft.py#L90-L116)
- [sft.sh:10-26](file://MiniOneRec-main/sft.sh#L10-L26)
- [README.md:247-256](file://MiniOneRec-main/README.md#L247-L256)