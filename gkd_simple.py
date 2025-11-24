"""
简化版 On-Policy Distillation (GKD) 实现
用于教学和理解核心算法

基于论文: On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes
论文链接: https://arxiv.org/abs/2306.13649
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizer
from typing import Dict, List, Optional
from tqdm import tqdm
import numpy as np


class GKDTrainer:
    """
    简化版 Generalized Knowledge Distillation (GKD) 训练器
    
    参数:
        student_model: 学生模型（要训练的小模型）
        teacher_model: 教师模型（提供监督信号的大模型）
        tokenizer: 分词器
        lambda_param: 控制 on-policy 数据的比例 (0.0 = 纯 off-policy, 1.0 = 纯 on-policy)
        beta: 控制 KL 散度的插值 (0.0 = forward KL, 1.0 = reverse KL)
        temperature: 采样温度
        max_length: 生成序列的最大长度
        device: 训练设备
    """
    
    def __init__(
        self,
        student_model: PreTrainedModel,
        teacher_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        lambda_param: float = 0.5,
        beta: float = 0.5,
        temperature: float = 1.0,
        max_length: int = 512,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.student_model = student_model.to(device)
        self.teacher_model = teacher_model.to(device)
        self.tokenizer = tokenizer
        self.lambda_param = lambda_param
        self.beta = beta
        self.temperature = temperature
        self.max_length = max_length
        self.device = device
        
        # 教师模型不需要梯度
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False
    
    def compute_gkd_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算 GKD 损失函数
        
        使用广义 Jensen-Shannon 散度:
        L = β * KL(student || teacher) + (1-β) * KL(teacher || student)
        
        参数:
            student_logits: 学生模型的 logits [batch_size, seq_len, vocab_size]
            teacher_logits: 教师模型的 logits [batch_size, seq_len, vocab_size]
            labels: 目标 token IDs [batch_size, seq_len]
        
        返回:
            loss: 标量损失值
        """
        # 应用温度缩放
        student_logits = student_logits / self.temperature
        teacher_logits = teacher_logits / self.temperature
        
        # 计算概率分布
        student_probs = F.softmax(student_logits, dim=-1)
        teacher_probs = F.softmax(teacher_logits, dim=-1)
        
        # 计算 log 概率
        student_log_probs = F.log_softmax(student_logits, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
        
        # Forward KL: KL(student || teacher)
        forward_kl = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='none'
        ).sum(dim=-1)
        
        # Reverse KL: KL(teacher || student)
        reverse_kl = F.kl_div(
            teacher_log_probs,
            student_probs,
            reduction='none'
        ).sum(dim=-1)
        
        # 广义 JSD
        loss = self.beta * forward_kl + (1 - self.beta) * reverse_kl
        
        # 只计算非 padding token 的损失
        mask = (labels != -100).float()
        loss = (loss * mask).sum() / mask.sum()
        
        return loss
    
    def generate_student_sequences(
        self,
        prompts: List[str],
        num_return_sequences: int = 1
    ) -> List[str]:
        """
        使用学生模型生成序列（on-policy 采样）
        
        参数:
            prompts: 输入提示列表
            num_return_sequences: 每个提示生成的序列数量
        
        返回:
            generated_texts: 生成的文本列表
        """
        self.student_model.eval()
        
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.student_model.generate(
                **inputs,
                max_length=self.max_length,
                num_return_sequences=num_return_sequences,
                do_sample=True,
                temperature=self.temperature,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        generated_texts = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True
        )
        
        self.student_model.train()
        return generated_texts
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        use_on_policy: bool
    ) -> float:
        """
        执行一步训练
        
        参数:
            batch: 包含 input_ids, attention_mask, labels 的字典
            use_on_policy: 是否使用 on-policy 数据
        
        返回:
            loss: 损失值
        """
        if use_on_policy:
            # On-policy: 使用学生模型生成序列
            prompts = self.tokenizer.batch_decode(
                batch["input_ids"],
                skip_special_tokens=True
            )
            generated_texts = self.generate_student_sequences(prompts)
            
            # 重新编码生成的序列
            batch = self.tokenizer(
                generated_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            batch["labels"] = batch["input_ids"].clone()
        
        # 前向传播
        student_outputs = self.student_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )
        
        with torch.no_grad():
            teacher_outputs = self.teacher_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )
        
        # 计算损失
        loss = self.compute_gkd_loss(
            student_outputs.logits,
            teacher_outputs.logits,
            batch["labels"]
        )
        
        return loss
    
    def train(
        self,
        train_dataset,
        num_epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        warmup_steps: int = 100,
        logging_steps: int = 10
    ):
        """
        训练学生模型
        
        参数:
            train_dataset: 训练数据集
            num_epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            warmup_steps: 预热步数
            logging_steps: 日志记录间隔
        """
        # 准备数据加载器
        dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        # 准备优化器
        optimizer = torch.optim.AdamW(
            self.student_model.parameters(),
            lr=learning_rate
        )
        
        # 训练循环
        global_step = 0
        total_loss = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            progress_bar = tqdm(dataloader, desc="Training")
            
            for batch in progress_bar:
                # 移动到设备
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # 决定是否使用 on-policy 数据
                use_on_policy = np.random.random() < self.lambda_param
                
                # 训练步骤
                optimizer.zero_grad()
                loss = self.train_step(batch, use_on_policy)
                loss.backward()
                optimizer.step()
                
                # 记录
                total_loss += loss.item()
                global_step += 1
                
                if global_step % logging_steps == 0:
                    avg_loss = total_loss / logging_steps
                    progress_bar.set_postfix({
                        "loss": f"{avg_loss:.4f}",
                        "on_policy": use_on_policy
                    })
                    total_loss = 0.0
        
        print("\n训练完成！")
    
    def save_model(self, output_dir: str):
        """保存学生模型"""
        self.student_model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"模型已保存到 {output_dir}")


def main():
    """示例：如何使用 GKDTrainer"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    
    # 加载模型和分词器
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
    
    # 初始化训练器
    print("初始化训练器...")
    trainer = GKDTrainer(
        student_model=student_model,
        teacher_model=teacher_model,
        tokenizer=tokenizer,
        lambda_param=0.5,  # 50% on-policy
        beta=0.5           # 平衡 forward 和 reverse KL
    )
    
    # 训练
    print("开始训练...")
    trainer.train(
        train_dataset=tokenized_dataset,
        num_epochs=1,
        batch_size=4,
        learning_rate=5e-5
    )
    
    # 保存模型
    trainer.save_model("./gkd_student_model")


if __name__ == "__main__":
    main()
