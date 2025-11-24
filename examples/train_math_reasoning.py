"""
使用 GKD 训练数学推理模型的示例

这个示例展示如何使用 On-Policy Distillation 来训练一个小型模型
在数学推理任务上达到接近大型教师模型的性能
"""

import sys
sys.path.append('..')

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from gkd_trainer import GKDTrainer, GKDConfig


def prepare_math_dataset(tokenizer, max_samples=1000):
    """
    准备数学推理数据集
    
    使用 GSM8K 数据集作为示例
    """
    print("加载 GSM8K 数学推理数据集...")
    
    # 加载数据集
    try:
        dataset = load_dataset("gsm8k", "main", split=f"train[:{max_samples}]")
    except:
        print("无法加载 GSM8K，使用模拟数据...")
        # 创建模拟数据
        from datasets import Dataset
        dataset = Dataset.from_dict({
            "question": [
                "What is 2 + 2?",
                "If John has 5 apples and gives 2 to Mary, how many does he have left?",
                "Calculate 15 * 3",
            ] * (max_samples // 3),
            "answer": [
                "2 + 2 = 4",
                "5 - 2 = 3. John has 3 apples left.",
                "15 * 3 = 45",
            ] * (max_samples // 3)
        })
    
    # 格式化为对话格式
    def format_example(example):
        question = example["question"]
        answer = example.get("answer", "")
        
        # 构建提示
        prompt = f"Question: {question}\nAnswer: Let me solve this step by step.\n"
        completion = f"{answer}"
        
        # 组合
        text = prompt + completion
        
        return {"text": text}
    
    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
    
    # 分词
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,
            padding="max_length"
        )
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    tokenized_dataset.set_format("torch")
    return tokenized_dataset


def main():
    """主函数"""
    print("=" * 60)
    print("GKD 数学推理任务训练示例")
    print("=" * 60)
    
    # 配置
    config = GKDConfig(
        # GKD 参数 - 对于推理任务，使用较高的 on-policy 比例
        lambda_param=0.8,  # 80% on-policy
        beta=0.5,          # 平衡 forward 和 reverse KL
        seq_kd=True,       # 使用序列级别 KD
        temperature=0.7,   # 较低的温度以获得更确定的输出
        max_length=256,
        
        # 训练参数
        num_epochs=3,
        batch_size=4,
        learning_rate=3e-5,
        warmup_steps=50,
        
        # 日志参数
        logging_steps=10,
        save_steps=100,
        output_dir="./gkd_math_model",
        use_wandb=False,
        
        # 其他
        fp16=True
    )
    
    # 加载模型
    print("\n加载模型...")
    print("学生模型: Qwen/Qwen2-0.5B-Instruct")
    print("教师模型: Qwen/Qwen2-1.5B-Instruct")
    
    student_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
    teacher_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-1.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 准备数据
    train_dataset = prepare_math_dataset(tokenizer, max_samples=500)
    print(f"\n训练样本数: {len(train_dataset)}")
    
    # 初始化训练器
    print("\n初始化 GKD 训练器...")
    trainer = GKDTrainer(
        student_model=student_model,
        teacher_model=teacher_model,
        tokenizer=tokenizer,
        config=config
    )
    
    # 训练
    print("\n开始训练...")
    trainer.train(train_dataset)
    
    print("\n训练完成！")
    print(f"模型已保存到: {config.output_dir}")
    
    # 测试生成
    print("\n测试生成:")
    test_question = "What is 7 + 8?"
    test_prompt = f"Question: {test_question}\nAnswer: Let me solve this step by step.\n"
    
    inputs = tokenizer(test_prompt, return_tensors="pt").to(config.device)
    outputs = student_model.generate(
        **inputs,
        max_length=128,
        temperature=0.7,
        do_sample=True
    )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"问题: {test_question}")
    print(f"生成的回答:\n{generated_text}")


if __name__ == "__main__":
    main()
