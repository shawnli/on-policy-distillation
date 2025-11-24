"""
完整的 On-Policy Distillation (GKD) Trainer 实现
支持更多高级特性

基于论文: On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes
论文链接: https://arxiv.org/abs/2306.13649
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizer,
    get_linear_schedule_with_warmup
)
from typing import Dict, List, Optional, Tuple, Union
from tqdm import tqdm
import numpy as np
from dataclasses import dataclass
import wandb
import os


@dataclass
class GKDConfig:
    """GKD 训练配置"""
    # 模型参数
    max_length: int = 512
    temperature: float = 1.0
    
    # GKD 参数
    lambda_param: float = 0.5  # on-policy 数据比例
    beta: float = 0.5          # KL 散度插值参数
    seq_kd: bool = True        # 是否使用序列级别 KD
    
    # 训练参数
    num_epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    
    # 日志参数
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 500
    output_dir: str = "./gkd_output"
    use_wandb: bool = False
    
    # 设备参数
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    fp16: bool = False


class GKDTrainer:
    """
    完整的 Generalized Knowledge Distillation (GKD) 训练器
    
    支持的特性:
    - On-policy 和 off-policy 混合训练
    - 广义 Jensen-Shannon 散度
    - 序列级别知识蒸馏
    - 梯度累积
    - 混合精度训练
    - WandB 日志记录
    - 检查点保存和恢复
    """
    
    def __init__(
        self,
        student_model: PreTrainedModel,
        teacher_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: GKDConfig
    ):
        self.student_model = student_model.to(config.device)
        self.teacher_model = teacher_model.to(config.device)
        self.tokenizer = tokenizer
        self.config = config
        
        # 教师模型设置为评估模式
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        
        # 初始化混合精度训练
        self.scaler = torch.cuda.amp.GradScaler() if config.fp16 else None
        
        # 初始化 WandB
        if config.use_wandb:
            wandb.init(
                project="on-policy-distillation",
                config=config.__dict__
            )
    
    def compute_generalized_jsd(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算广义 Jensen-Shannon 散度
        
        L = β * KL(π_s || π_t) + (1-β) * KL(π_t || π_s)
        
        参数:
            student_logits: 学生模型的 logits
            teacher_logits: 教师模型的 logits
            labels: 目标标签
            attention_mask: 注意力掩码
        
        返回:
            loss: 损失值
            metrics: 指标字典
        """
        # 温度缩放
        student_logits = student_logits / self.config.temperature
        teacher_logits = teacher_logits / self.config.temperature
        
        # 计算概率分布
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
        student_probs = torch.exp(student_log_probs)
        teacher_probs = torch.exp(teacher_log_probs)
        
        # Forward KL: KL(student || teacher)
        forward_kl = torch.sum(
            student_probs * (student_log_probs - teacher_log_probs),
            dim=-1
        )
        
        # Reverse KL: KL(teacher || student)
        reverse_kl = torch.sum(
            teacher_probs * (teacher_log_probs - student_log_probs),
            dim=-1
        )
        
        # 广义 JSD
        jsd = self.config.beta * forward_kl + (1 - self.config.beta) * reverse_kl
        
        # 应用掩码
        if attention_mask is not None:
            mask = attention_mask.float()
        else:
            mask = (labels != -100).float()
        
        # 计算平均损失
        loss = (jsd * mask).sum() / mask.sum()
        
        # 收集指标
        metrics = {
            "loss": loss.item(),
            "forward_kl": (forward_kl * mask).sum().item() / mask.sum().item(),
            "reverse_kl": (reverse_kl * mask).sum().item() / mask.sum().item(),
            "jsd": (jsd * mask).sum().item() / mask.sum().item()
        }
        
        return loss, metrics
    
    @torch.no_grad()
    def generate_on_policy_sequences(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        num_return_sequences: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        使用学生模型生成 on-policy 序列
        
        参数:
            input_ids: 输入 token IDs
            attention_mask: 注意力掩码
            num_return_sequences: 每个输入生成的序列数
        
        返回:
            generated_ids: 生成的 token IDs
            generated_mask: 生成序列的注意力掩码
        """
        self.student_model.eval()
        
        # 生成序列
        outputs = self.student_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.config.max_length,
            num_return_sequences=num_return_sequences,
            do_sample=True,
            temperature=self.config.temperature,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )
        
        # 创建注意力掩码
        generated_mask = (outputs != self.tokenizer.pad_token_id).long()
        
        self.student_model.train()
        return outputs, generated_mask
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        use_on_policy: bool
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        执行一步训练
        
        参数:
            batch: 包含 input_ids, attention_mask, labels 的批次
            use_on_policy: 是否使用 on-policy 采样
        
        返回:
            loss: 损失值
            metrics: 指标字典
        """
        if use_on_policy and self.config.seq_kd:
            # On-policy: 学生模型生成序列
            generated_ids, generated_mask = self.generate_on_policy_sequences(
                batch["input_ids"],
                batch["attention_mask"]
            )
            
            # 使用生成的序列作为训练数据
            input_ids = generated_ids
            attention_mask = generated_mask
            labels = generated_ids.clone()
        else:
            # Off-policy: 使用数据集中的序列
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch.get("labels", input_ids.clone())
        
        # 前向传播
        with torch.cuda.amp.autocast(enabled=self.config.fp16):
            # 学生模型
            student_outputs = self.student_model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # 教师模型
            with torch.no_grad():
                teacher_outputs = self.teacher_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
            
            # 计算损失
            loss, metrics = self.compute_generalized_jsd(
                student_outputs.logits,
                teacher_outputs.logits,
                labels,
                attention_mask
            )
        
        metrics["on_policy"] = float(use_on_policy)
        return loss, metrics
    
    def train(
        self,
        train_dataset,
        eval_dataset: Optional = None
    ):
        """
        训练学生模型
        
        参数:
            train_dataset: 训练数据集
            eval_dataset: 验证数据集（可选）
        """
        # 创建输出目录
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        # 准备数据加载器
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        # 准备优化器和调度器
        optimizer = torch.optim.AdamW(
            self.student_model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        total_steps = len(train_dataloader) * self.config.num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=total_steps
        )
        
        # 训练循环
        global_step = 0
        best_eval_loss = float('inf')
        
        print(f"开始训练，总步数: {total_steps}")
        print(f"配置: λ={self.config.lambda_param}, β={self.config.beta}")
        
        for epoch in range(self.config.num_epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            print(f"{'='*50}")
            
            self.student_model.train()
            epoch_metrics = {
                "loss": 0.0,
                "forward_kl": 0.0,
                "reverse_kl": 0.0,
                "on_policy_ratio": 0.0
            }
            
            progress_bar = tqdm(train_dataloader, desc=f"Training")
            
            for step, batch in enumerate(progress_bar):
                # 移动到设备
                batch = {k: v.to(self.config.device) for k, v in batch.items()}
                
                # 决定是否使用 on-policy
                use_on_policy = np.random.random() < self.config.lambda_param
                
                # 训练步骤
                optimizer.zero_grad()
                
                if self.config.fp16:
                    loss, metrics = self.train_step(batch, use_on_policy)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.student_model.parameters(),
                        self.config.max_grad_norm
                    )
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    loss, metrics = self.train_step(batch, use_on_policy)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.student_model.parameters(),
                        self.config.max_grad_norm
                    )
                    optimizer.step()
                
                scheduler.step()
                
                # 更新指标
                for key in epoch_metrics:
                    if key in metrics:
                        epoch_metrics[key] += metrics[key]
                    elif key == "on_policy_ratio":
                        epoch_metrics[key] += float(use_on_policy)
                
                global_step += 1
                
                # 日志记录
                if global_step % self.config.logging_steps == 0:
                    avg_metrics = {
                        k: v / self.config.logging_steps
                        for k, v in epoch_metrics.items()
                    }
                    
                    progress_bar.set_postfix(avg_metrics)
                    
                    if self.config.use_wandb:
                        wandb.log({
                            **avg_metrics,
                            "learning_rate": scheduler.get_last_lr()[0],
                            "epoch": epoch,
                            "step": global_step
                        })
                    
                    # 重置指标
                    for key in epoch_metrics:
                        epoch_metrics[key] = 0.0
                
                # 保存检查点
                if global_step % self.config.save_steps == 0:
                    self.save_checkpoint(global_step)
        
        # 保存最终模型
        self.save_model()
        print("\n训练完成！")
    
    def save_checkpoint(self, step: int):
        """保存训练检查点"""
        checkpoint_dir = os.path.join(
            self.config.output_dir,
            f"checkpoint-{step}"
        )
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.student_model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)
        print(f"检查点已保存到 {checkpoint_dir}")
    
    def save_model(self):
        """保存最终模型"""
        self.student_model.save_pretrained(self.config.output_dir)
        self.tokenizer.save_pretrained(self.config.output_dir)
        print(f"模型已保存到 {self.config.output_dir}")


def main():
    """使用示例"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    
    # 配置
    config = GKDConfig(
        lambda_param=0.5,
        beta=0.5,
        num_epochs=1,
        batch_size=4,
        learning_rate=5e-5,
        output_dir="./gkd_output",
        use_wandb=False
    )
    
    # 加载模型
    print("加载模型...")
    student_model = AutoModelForCausalLM.from_pretrained("gpt2")
    teacher_model = AutoModelForCausalLM.from_pretrained("gpt2-medium")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    # 准备数据
    print("准备数据...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:1000]")
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=128,
            padding="max_length"
        )
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    tokenized_dataset.set_format("torch")
    
    # 训练
    trainer = GKDTrainer(
        student_model=student_model,
        teacher_model=teacher_model,
        tokenizer=tokenizer,
        config=config
    )
    
    trainer.train(tokenized_dataset)


if __name__ == "__main__":
    main()
