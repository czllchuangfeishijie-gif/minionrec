# 强化学习（RL）

<cite>
**本文引用的文件**
- [rl.py](file://rl.py)
- [rl_gpr.py](file://rl_gpr.py)
- [minionerec_trainer.py](file://minionerec_trainer.py)
- [LogitProcessor.py](file://LogitProcessor.py)
- [data.py](file://data.py)
- [sasrec.py](file://sasrec.py)
- [sft.py](file://sft.py)
- [sft_gpr.py](file://sft_gpr.py)
- [zero2_opt.yaml](file://config/zero2_opt.yaml)
- [README.md](file://README.md)
</cite>

## 目录
1. [引言](#引言)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 引言
本文件面向强化学习（RL）模块，聚焦于基于GRPO（Group Relative Policy Optimization）的推荐策略优化流程。文档系统性阐述以下内容：
- 基于GRPO的推荐策略优化：如何通过多候选生成、组内归一化与KL正则稳定策略更新。
- GPR风格训练方法在推荐系统中的落地：VAFT（Value-Added Fine-Tuning）与HEPO（Human-Environment Preference Optimization）策略。
- 奖励函数设计：二值正确性、排序感知（NDCG权重）、语义相似度、协同过滤打分等。
- 策略网络训练与价值网络优化：策略损失、参考模型KL惩罚、优势估计与收敛监控。
- 训练数据准备、环境交互与策略更新机制：受限解码、动态采样、测试时指标（HR/NDCG）。
- 超参数配置、收敛监控与性能评估：学习率调度、温度、批大小、生成数量、梯度裁剪等。
- 调试技巧与常见问题：无效项生成、约束解码失败、显存与版本兼容性。

## 项目结构
本项目围绕“SID构建 → 监督微调（SFT）→ 推荐导向RL”三阶段展开，强化学习阶段位于SFT之后，使用GRPO进行策略优化。关键文件与职责如下：
- rl.py：标准GRPO RL入口，支持多种奖励函数与受限解码。
- rl_gpr.py：GPR风格RL入口，引入HEPO层级奖励与SASRec协同过滤奖励。
- minionerec_trainer.py：GRPO训练器，负责生成、奖励计算、优势估计、策略损失与日志记录。
- LogitProcessor.py：受限解码的Logits处理器，按前缀哈希限制合法token。
- data.py：数据集构造，提供RL专用的prompt/completion对与映射表。
- sasrec.py：序列推荐模型，用于CF奖励与离线评估。
- sft*.py：监督微调脚本，为RL提供基础语言模型与SID词汇扩展。
- zero2_opt.yaml：DeepSpeed ZeRO-2配置，支撑大规模分布式训练。
- README.md：框架介绍与管线说明。

```mermaid
graph TB
subgraph "数据层"
D1["D3/Sid/Title2Sid 序列数据<br/>data.py"]
D2["RL专用数据集<br/>rl.py/rl_gpr.py"]
end
subgraph "模型层"
M1["AutoModelForCausalLM<br/>基础LLM"]
M2["SASRec可选<br/>sasrec.py"]
M3["受限解码Logits处理器<br/>LogitProcessor.py"]
end
subgraph "训练器"
T1["ReReTrainerGRPO<br/>minionerec_trainer.py"]
end
subgraph "配置"
C1["DeepSpeed ZeRO-2<br/>zero2_opt.yaml"]
end
D1 --> T1
D2 --> T1
M1 --> T1
M2 --> T1
M3 --> T1
C1 --> T1
```

图示来源
- [rl.py:30-317](file://rl.py#L30-L317)
- [rl_gpr.py:31-360](file://rl_gpr.py#L31-L360)
- [minionerec_trainer.py:121-1154](file://minionerec_trainer.py#L121-L1154)
- [LogitProcessor.py:24-73](file://LogitProcessor.py#L24-L73)
- [data.py:354-1124](file://data.py#L354-L1124)
- [sasrec.py:214-276](file://sasrec.py#L214-L276)
- [zero2_opt.yaml:7-20](file://config/zero2_opt.yaml#L7-L20)

章节来源
- [README.md:44-54](file://README.md#L44-L54)
- [rl.py:30-317](file://rl.py#L30-L317)
- [rl_gpr.py:31-360](file://rl_gpr.py#L31-L360)
- [minionerec_trainer.py:121-1154](file://minionerec_trainer.py#L121-L1154)
- [data.py:354-1124](file://data.py#L354-L1124)
- [sasrec.py:214-276](file://sasrec.py#L214-L276)
- [zero2_opt.yaml:7-20](file://config/zero2_opt.yaml#L7-L20)

## 核心组件
- GRPO训练器（ReReTrainer）
  - 多候选生成：每条prompt生成num_generations个候选，组内归一化优势，提升稳定性。
  - 受限解码：通过ConstrainedLogitsProcessor按SID前缀哈希限制合法token，确保输出有效。
  - 奖励融合：支持多个奖励函数（二值、排序、语义、CF），可加权求和。
  - 策略损失：基于相对优势与参考模型KL惩罚，Beta系数控制KL强度。
  - 日志与评估：记录奖励均值/方差、多样性、HR/NDCG等指标。
- 数据集与映射
  - 提供prompt/completion对与prompt2history/history2target映射，便于奖励函数与测试指标计算。
- 奖励函数
  - 规则奖励（二值正确性）、排序奖励（NDCG加权）、语义相似度（余弦相似）、协同过滤（SASRec打分）。
- GPR风格增强
  - VAFT：SFT阶段以“价值权重”调整损失，提升高价值物品的预测重要性。
  - HEPO：RL阶段对层级匹配（如品类/品牌/属性）给予分层奖励，提升语义一致性。

章节来源
- [minionerec_trainer.py:121-1154](file://minionerec_trainer.py#L121-L1154)
- [data.py:354-1124](file://data.py#L354-L1124)
- [rl.py:144-258](file://rl.py#L144-L258)
- [rl_gpr.py:94-121](file://rl_gpr.py#L94-L121)
- [sft_gpr.py:90-131](file://sft_gpr.py#L90-L131)

## 架构总览
下图展示从数据到策略更新的端到端流程，强调GRPO在推荐场景下的关键步骤：受限生成、奖励计算、优势估计与策略更新。

```mermaid
sequenceDiagram
participant U as "用户/脚本"
participant DS as "数据集<br/>data.py"
participant TR as "ReReTrainer<br/>minionerec_trainer.py"
participant LM as "LLM模型<br/>AutoModelForCausalLM"
participant CF as "协同过滤模型<br/>SASRec"
participant LP as "受限解码处理器<br/>LogitProcessor"
U->>DS : 加载训练/验证数据
DS-->>TR : prompt/completion + 映射表
TR->>LM : 生成num_generations个候选
LM->>LP : 应用前缀哈希约束
LP-->>LM : 合法token掩码
LM-->>TR : 候选完成序列
TR->>TR : 解码候选文本
TR->>TR : 计算奖励函数列表
TR->>CF : 可选：SASRec打分
CF-->>TR : 协同过滤分数
TR->>TR : 组内奖励归一化与优势估计
TR->>TR : 计算策略损失相对优势+KL
TR-->>U : 更新后的策略参数
```

图示来源
- [minionerec_trainer.py:675-1031](file://minionerec_trainer.py#L675-L1031)
- [rl.py:256-308](file://rl.py#L256-L308)
- [rl_gpr.py:301-350](file://rl_gpr.py#L301-L350)
- [sasrec.py:259-275](file://sasrec.py#L259-L275)
- [LogitProcessor.py:44-73](file://LogitProcessor.py#L44-L73)

## 详细组件分析

### GRPO训练器（ReReTrainer）
- 生成与受限解码
  - 使用GenerationConfig生成多候选；受限解码通过ConstrainedLogitsProcessor按输入序列后缀哈希限制后续token集合。
  - 支持beam搜索与动态采样（在测试期间或开启时）。
- 奖励计算与优势估计
  - 对每个候选执行奖励函数列表，支持自定义函数与预训练分类器。
  - 按prompt分组计算均值与标准差，优势=奖励-组均值/组标准差，避免奖励尺度漂移。
- 策略损失与KL正则
  - 使用相对优势与参考模型KL惩罚，Beta控制正则强度；可切换到DAPO/GSPO变体。
- 日志与评估
  - 记录奖励、奖励标准差、类别多样性、token多样性、HR/NDCG等指标，便于收敛监控。

```mermaid
flowchart TD
Start(["开始训练步"]) --> Gen["生成候选受限/非受限"]
Gen --> Decode["解码候选文本"]
Decode --> Rewards["计算奖励函数列表"]
Rewards --> Normalize["组内归一化优势"]
Normalize --> Loss["计算策略损失相对优势+KL"]
Loss --> Log["记录指标奖励/多样性/HR/NDCG"]
Log --> End(["结束步"])
```

图示来源
- [minionerec_trainer.py:675-1031](file://minionerec_trainer.py#L675-L1031)
- [minionerec_trainer.py:1033-1071](file://minionerec_trainer.py#L1033-L1071)

章节来源
- [minionerec_trainer.py:121-1154](file://minionerec_trainer.py#L121-L1154)

### 奖励函数设计
- 规则奖励（rule）
  - 二值正确性：若候选与目标完全一致则得1，否则0。
- 排序奖励（ranking/ranking_only）
  - 使用NDCG加权的负值作为惩罚，鼓励高置信度但错误的候选获得更低回报。
- 语义奖励（semantic）
  - 基于item级语义向量的余弦相似度，衡量候选与目标的语义接近程度。
- 协同过滤奖励（sasrec）
  - 使用SASRec对历史序列与候选item的打分作为奖励；在rl_gpr中与HEPO组合。

```mermaid
flowchart TD
A["输入：prompt, completions"] --> B{"奖励类型？"}
B --> |rule| C["二值正确性"]
B --> |ranking/ranking_only| D["NDCG加权惩罚"]
B --> |semantic| E["语义向量余弦相似度"]
B --> |sasrec| F["SASRec打分"]
C --> G["返回奖励列表"]
D --> G
E --> G
F --> G
```

图示来源
- [rl.py:160-246](file://rl.py#L160-L246)
- [rl_gpr.py:199-289](file://rl_gpr.py#L199-L289)
- [sasrec.py:259-275](file://sasrec.py#L259-L275)

章节来源
- [rl.py:144-258](file://rl.py#L144-L258)
- [rl_gpr.py:292-302](file://rl_gpr.py#L292-L302)
- [sasrec.py:214-276](file://sasrec.py#L214-L276)

### GPR风格训练方法
- VAFT（Value-Added Fine-Tuning，SFT阶段）
  - 在SFT中引入“最终价值”（final_value）权重，对高价值样本施加重损失，提升对高价值物品的预测倾向。
- HEPO（Human-Environment Preference Optimization，RL阶段）
  - 在rl_gpr中，将SASRec奖励与HEPO层级奖励组合：对匹配到同一层级的候选给予更高奖励，鼓励语义一致性与层次结构对齐。

```mermaid
graph LR
subgraph "VAFTSFT"
VA1["加载final_value"]
VA2["计算逐token损失"]
VA3["按log(1+final_value)加权"]
VA1 --> VA2 --> VA3
end
subgraph "HEPORL"
H1["解析完整SID层级"]
H2["按层级匹配给予权重"]
H3["与CF奖励组合"]
H1 --> H2 --> H3
end
```

图示来源
- [sft_gpr.py:90-131](file://sft_gpr.py#L90-L131)
- [rl_gpr.py:94-121](file://rl_gpr.py#L94-L121)
- [rl_gpr.py:301-302](file://rl_gpr.py#L301-L302)

章节来源
- [sft_gpr.py:90-131](file://sft_gpr.py#L90-L131)
- [rl_gpr.py:94-121](file://rl_gpr.py#L94-L121)
- [rl_gpr.py:301-302](file://rl_gpr.py#L301-L302)

### 数据准备与环境交互
- 数据集构造
  - 提供RL专用数据集：SidDataset、RLTitle2SidDataset、RLSeqTitle2SidDataset等，统一输出prompt/completion与映射表。
- 环境交互
  - 训练器根据prompt生成候选，解码为文本，调用奖励函数计算回报，随后进行优势估计与策略更新。
- 测试评估
  - 在训练期间按beam数评估HR/NDCG，辅助收敛判断。

```mermaid
sequenceDiagram
participant DS as "RL数据集<br/>data.py"
participant TR as "ReReTrainer"
participant LM as "LLM"
DS-->>TR : prompt/completion + 映射
TR->>LM : 生成候选
LM-->>TR : 候选序列
TR->>TR : 解码文本 + 计算奖励
TR->>TR : 组内归一化 + 优势估计
TR->>TR : 策略损失含KL
```

图示来源
- [data.py:354-1124](file://data.py#L354-L1124)
- [minionerec_trainer.py:675-1031](file://minionerec_trainer.py#L675-L1031)

章节来源
- [data.py:354-1124](file://data.py#L354-L1124)
- [minionerec_trainer.py:675-1031](file://minionerec_trainer.py#L675-L1031)

## 依赖关系分析
- 训练器与模型
  - ReReTrainer依赖AutoModelForCausalLM进行生成与推理，必要时加载参考模型进行KL计算。
- 奖励函数
  - 自定义函数与预训练分类器混合使用；SASRec作为CF奖励模型。
- 解码约束
  - ConstrainedLogitsProcessor依赖前缀哈希字典，确保生成合法SID。
- 分布式与优化
  - DeepSpeed ZeRO-2配置用于大模型训练；bf16与优化器选择影响收敛速度与稳定性。

```mermaid
graph TB
TR["ReReTrainer"] --> LM["AutoModelForCausalLM"]
TR --> RF["参考模型可选"]
TR --> CF["SASRecCF奖励"]
TR --> LP["ConstrainedLogitsProcessor"]
TR --> DS["数据集RL"]
CFG["DeepSpeed ZeRO-2"] --> TR
```

图示来源
- [minionerec_trainer.py:283-292](file://minionerec_trainer.py#L283-L292)
- [rl.py:144-154](file://rl.py#L144-L154)
- [LogitProcessor.py:24-73](file://LogitProcessor.py#L24-L73)
- [zero2_opt.yaml:7-20](file://config/zero2_opt.yaml#L7-L20)

章节来源
- [minionerec_trainer.py:283-292](file://minionerec_trainer.py#L283-L292)
- [rl.py:144-154](file://rl.py#L144-L154)
- [LogitProcessor.py:24-73](file://LogitProcessor.py#L24-L73)
- [zero2_opt.yaml:7-20](file://config/zero2_opt.yaml#L7-L20)

## 性能考量
- 计算与内存
  - 多候选生成显著增加显存占用，建议合理设置num_generations与batch大小，启用bf16与ZeRO-2。
- 生成质量与多样性
  - 受限解码保证合法性，但可能降低多样性；可通过温度、动态采样与beam搜索平衡。
- 收敛与稳定性
  - 组内归一化与KL正则有助于稳定训练；Beta过大可能导致退化，需结合任务调优。
- 评估指标
  - HR@K与NDCG@K在训练期定期评估，作为收敛监控的重要信号。

## 故障排查指南
- 无效项生成与约束解码失败
  - 现象：生成大量非法SID或无法找到合法token。
  - 排查：检查info文件与前缀哈希字典构建是否正确；确认tokenizer与base_model前缀索引一致。
  - 参考路径：[minionerec_trainer.py:529-581](file://minionerec_trainer.py#L529-L581)、[LogitProcessor.py:44-73](file://LogitProcessor.py#L44-L73)
- 版本兼容与CC指标异常
  - 现象：评估日志中CC非零，提示仍存在大量无效项生成。
  - 处理：尝试切换到基础模型（如Qwen2.5-base）；检查transformers版本与依赖一致性。
  - 参考说明：[README.md:20-22](file://README.md#L20-L22)
- 显存不足与OOM
  - 处理：减小num_generations、per_device_*_batch_size；启用ZeRO-2；关闭wandb或降低日志频率。
  - 参考配置：[zero2_opt.yaml:7-20](file://config/zero2_opt.yaml#L7-L20)
- 学习率与warmup设置不当
  - 现象：训练初期不稳定或收敛缓慢。
  - 处理：调整学习率、warmup_ratio与scheduler类型；观察奖励与KL变化趋势。
  - 参考路径：[rl.py:263-287](file://rl.py#L263-L287)、[rl_gpr.py:306-330](file://rl_gpr.py#L306-L330)

章节来源
- [minionerec_trainer.py:529-581](file://minionerec_trainer.py#L529-L581)
- [LogitProcessor.py:44-73](file://LogitProcessor.py#L44-L73)
- [README.md:20-22](file://README.md#L20-L22)
- [zero2_opt.yaml:7-20](file://config/zero2_opt.yaml#L7-L20)
- [rl.py:263-287](file://rl.py#L263-L287)
- [rl_gpr.py:306-330](file://rl_gpr.py#L306-L330)

## 结论
本强化学习模块以GRPO为核心，结合受限解码、多奖励融合与KL正则，在推荐场景实现了稳定高效的策略优化。通过VAFT与HEPO，进一步提升了SFT阶段的价值敏感性与RL阶段的语义一致性。实践中应重视约束解码、奖励设计与超参数调优，以获得更佳的收敛与性能表现。

## 附录
- 关键超参数（节选）
  - num_generations：每prompt生成候选数量（需整除全局batch）。
  - temperature：采样温度，控制多样性。
  - beta：KL正则强度。
  - learning_rate、warmup_ratio、lr_scheduler_type：学习率策略。
  - bf16、optim、max_grad_norm：数值精度与优化器配置。
- 评估指标
  - HR@K、NDCG@K：离线评估常用指标；训练期也会记录以监控收敛。

章节来源
- [rl.py:30-69](file://rl.py#L30-L69)
- [rl_gpr.py:31-70](file://rl_gpr.py#L31-L70)
- [minionerec_trainer.py:1033-1071](file://minionerec_trainer.py#L1033-L1071)