"""
GKD 训练脚本
支持命令行参数配置
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from gkd_trainer import GKDTrainer, GKDConfig


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Train a student model using On-Policy Distillation (GKD)")
    
    # 模型参数
    parser.add_argument("--student_model", type=str, default="gpt2", help="学生模型名称或路径")
    parser.add_argument("--teacher_model", type=str, default="gpt2-medium", help="教师模型名称或路径")
    parser.add_argument("--tokenizer", type=str, default=None, help="分词器名称或路径（默认使用学生模型的分词器）")
    
    # 数据参数
    parser.add_argument("--dataset_name", type=str, default="wikitext", help="数据集名称")
    parser.add_argument("--dataset_config", type=str, default="wikitext-2-raw-v1", help="数据集配置")
    parser.add_argument("--train_split", type=str, default="train", help="训练集划分")
    parser.add_argument("--max_samples", type=int, default=None, help="最大样本数（用于快速测试）")
    
    # GKD 参数
    parser.add_argument("--lambda_param", type=float, default=0.5, help="On-policy 数据比例 (0.0-1.0)")
    parser.add_argument("--beta", type=float, default=0.5, help="KL 散度插值参数 (0.0-1.0)")
    parser.add_argument("--seq_kd", action="store_true", help="是否使用序列级别 KD")
    parser.add_argument("--temperature", type=float, default=1.0, help="采样温度")
    parser.add_argument("--max_length", type=int, default=512, help="最大序列长度")
    
    # 训练参数
    parser.add_argument("--num_epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=8, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--warmup_steps", type=int, default=100, help="预热步数")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="梯度裁剪阈值")
    
    # 日志和保存参数
    parser.add_argument("--output_dir", type=str, default="./gkd_output", help="输出目录")
    parser.add_argument("--logging_steps", type=int, default=10, help="日志记录间隔")
    parser.add_argument("--save_steps", type=int, default=500, help="保存检查点间隔")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用 WandB 记录")
    
    # 其他参数
    parser.add_argument("--fp16", action="store_true", help="是否使用混合精度训练")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    return parser.parse_args()


def set_seed(seed: int):
    """设置随机种子"""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_dataset(args, tokenizer):
    """准备数据集"""
    print(f"加载数据集: {args.dataset_name} ({args.dataset_config})")
    
    # 加载数据集
    if args.max_samples:
        split = f"{args.train_split}[:{args.max_samples}]"
    else:
        split = args.train_split
    
    dataset = load_dataset(
        args.dataset_name,
        args.dataset_config,
        split=split
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    # 分词
    def tokenize_function(examples):
        # 假设数据集有 "text" 字段
        text_column = "text" if "text" in examples else list(examples.keys())[0]
        
        return tokenizer(
            examples[text_column],
            truncation=True,
            max_length=args.max_length,
            padding="max_length"
        )
    
    print("分词中...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing"
    )
    
    tokenized_dataset.set_format("torch")
    return tokenized_dataset


def main():
    """主函数"""
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 打印配置
    print("=" * 60)
    print("On-Policy Distillation (GKD) 训练")
    print("=" * 60)
    print(f"学生模型: {args.student_model}")
    print(f"教师模型: {args.teacher_model}")
    print(f"λ (lambda): {args.lambda_param}")
    print(f"β (beta): {args.beta}")
    print(f"序列级别 KD: {args.seq_kd}")
    print(f"批次大小: {args.batch_size}")
    print(f"学习率: {args.learning_rate}")
    print(f"训练轮数: {args.num_epochs}")
    print("=" * 60)
    
    # 加载模型和分词器
    print("\n加载模型...")
    student_model = AutoModelForCausalLM.from_pretrained(args.student_model)
    teacher_model = AutoModelForCausalLM.from_pretrained(args.teacher_model)
    
    tokenizer_name = args.tokenizer or args.student_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    # 设置 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"学生模型参数量: {sum(p.numel() for p in student_model.parameters()) / 1e6:.2f}M")
    print(f"教师模型参数量: {sum(p.numel() for p in teacher_model.parameters()) / 1e6:.2f}M")
    
    # 准备数据集
    train_dataset = prepare_dataset(args, tokenizer)
    
    # 创建配置
    config = GKDConfig(
        # GKD 参数
        lambda_param=args.lambda_param,
        beta=args.beta,
        seq_kd=args.seq_kd,
        temperature=args.temperature,
        max_length=args.max_length,
        
        # 训练参数
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        
        # 日志参数
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        output_dir=args.output_dir,
        use_wandb=args.use_wandb,
        
        # 其他参数
        fp16=args.fp16
    )
    
    # 初始化训练器
    print("\n初始化训练器...")
    trainer = GKDTrainer(
        student_model=student_model,
        teacher_model=teacher_model,
        tokenizer=tokenizer,
        config=config
    )
    
    # 开始训练
    print("\n开始训练...")
    trainer.train(train_dataset)
    
    print("\n训练完成！")
    print(f"模型已保存到: {args.output_dir}")


if __name__ == "__main__":
    main()
