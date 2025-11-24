# On-Policy Distillation (GKD) 实现

这是一个基于 ICLR 2024 论文 [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649) 的实现。

## 方法概述

**On-Policy Distillation** 是一种结合了强化学习和知识蒸馏优势的模型压缩方法。它通过让学生模型在自己生成的序列上学习，并利用教师模型对这些序列提供密集的反馈，从而解决了传统知识蒸馏中的分布不匹配问题。

### 核心思想

传统的知识蒸馏方法存在**训练-推理分布不匹配**问题：
- **训练时**：学生模型在教师生成的序列上学习
- **推理时**：学生模型需要处理自己生成的序列

这会导致**复合误差**：如果学生模型在早期犯错，它会发现自己偏离了训练时观察到的状态越来越远。

**On-Policy Distillation** 的解决方案：
1. 从**学生模型**采样轨迹（trajectories）
2. 使用**教师模型**对学生生成的**每个token**进行评分
3. 学生模型从自己的错误中学习，获得密集的监督信号

### 方法优势

| 方法 | 采样方式 | 奖励信号 |
|------|----------|----------|
| 监督微调 (SFT) | Off-Policy | 密集 |
| 强化学习 (RL) | On-Policy | 稀疏 |
| **On-Policy Distillation** | **On-Policy** | **密集** |

## 算法：Generalized Knowledge Distillation (GKD)

GKD 提供了三个关键参数来控制训练过程：

### 参数说明

1. **λ (lambda)**: 控制学生数据比例
   - `λ = 0.0`: 纯 off-policy，学生在教师生成的序列上训练
   - `λ = 1.0`: 纯 on-policy，学生在自己生成的序列上训练
   - `0 < λ < 1`: 混合模式，每个batch随机选择

2. **β (beta)**: 控制散度度量的插值
   - `β = 0.0`: 近似前向 KL 散度 (Forward KL)
   - `β = 1.0`: 近似反向 KL 散度 (Reverse KL)
   - `0 < β < 1`: 在两者之间插值

3. **seq_kd**: 是否执行序列级别的知识蒸馏
   - `seq_kd = True`: 教师生成完整序列，学生学习这些序列
   - `seq_kd = False`: 使用固定的数据集

### 损失函数

GKD 使用广义 Jensen-Shannon 散度 (Generalized JSD)：

```
L_GKD = β * KL(π_student || π_teacher) + (1-β) * KL(π_teacher || π_student)
```

其中：
- `π_student`: 学生模型的输出分布
- `π_teacher`: 教师模型的输出分布
- `KL`: Kullback-Leibler 散度

## 项目结构

```
on-policy-distillation/
├── README.md                    # 本文件
├── requirements.txt             # 依赖包
├── gkd_simple.py               # 简化版实现（教学用）
├── gkd_trainer.py              # 完整的 GKD Trainer 实现
├── train_gkd.py                # 训练脚本
├── examples/                    # 示例代码
│   ├── train_math_reasoning.py # 数学推理任务示例
│   ├── train_summarization.py  # 文本摘要任务示例
│   └── train_translation.py    # 机器翻译任务示例
└── utils/                       # 工具函数
    ├── data_utils.py           # 数据处理工具
    └── eval_utils.py           # 评估工具
```

## 安装

```bash
# 克隆仓库
git clone https://github.com/shawnli/on-policy-distillation.git
cd on-policy-distillation

# 安装依赖
pip install -r requirements.txt
```

## 快速开始

### 使用 HuggingFace TRL 库（推荐）

```python
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.experimental.gkd import GKDConfig, GKDTrainer

# 加载模型
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
student_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
teacher_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-1.5B-Instruct")

# 准备数据
train_dataset = Dataset.from_dict({
    "messages": [
        [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "2+2 equals 4."},
        ]
    ] * 100
})

# 配置训练
training_args = GKDConfig(
    output_dir="gkd-model",
    per_device_train_batch_size=1,
    lmbda=0.5,  # 50% on-policy
    beta=0.5,   # 平衡 forward 和 reverse KL
    seq_kd=True
)

# 训练
trainer = GKDTrainer(
    model=student_model,
    teacher_model=teacher_model,
    args=training_args,
    processing_class=tokenizer,
    train_dataset=train_dataset,
)
trainer.train()
```

### 使用本仓库的简化实现

```python
from gkd_simple import GKDTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型
student_model = AutoModelForCausalLM.from_pretrained("gpt2")
teacher_model = AutoModelForCausalLM.from_pretrained("gpt2-medium")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# 初始化训练器
trainer = GKDTrainer(
    student_model=student_model,
    teacher_model=teacher_model,
    tokenizer=tokenizer,
    lambda_param=0.5,
    beta=0.5
)

# 训练
trainer.train(train_dataset, num_epochs=3)
```

## 实验结果

根据原论文，GKD 在多个任务上优于传统的蒸馏方法：

| 任务 | 基线方法 | GKD | 提升 |
|------|----------|-----|------|
| 文本摘要 (CNN/DM) | 35.2 ROUGE-L | 37.8 ROUGE-L | +2.6 |
| 机器翻译 (WMT) | 28.5 BLEU | 29.7 BLEU | +1.2 |
| 算术推理 (GSM8K) | 42.3% | 48.7% | +6.4% |

## 应用场景

1. **模型压缩**: 将大型语言模型压缩到小型模型，降低推理成本
2. **领域适应**: 在特定领域数据上微调小模型
3. **个性化**: 训练个性化的助手模型
4. **边缘部署**: 创建可以在本地设备上运行的模型

## 相关资源

- **原始论文**: [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)
- **HuggingFace TRL**: [GKD Trainer 文档](https://huggingface.co/docs/trl/main/en/gkd_trainer)
- **Thinking Machines Lab**: [On-Policy Distillation 博客](https://thinkingmachines.ai/blog/on-policy-distillation/)
- **OpenReview**: [ICLR 2024 讨论](https://openreview.net/forum?id=3zKtaqxLhW)

## 引用

如果你使用了这个实现，请引用原始论文：

```bibtex
@inproceedings{agarwal2024onpolicy,
  title={On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes},
  author={Agarwal, Rishabh and Vieillard, Nino and Zhou, Yongchao and Stanczyk, Piotr and Ramos, Sabela and Geist, Matthieu and Bachem, Olivier},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024}
}
```

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题，请通过 GitHub Issues 联系。
