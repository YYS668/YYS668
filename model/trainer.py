import torch
import yaml
from typing import Dict, List
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import TrainingArguments, Trainer, AutoTokenizer
from accelerate import Accelerator
from .architecture import DialogueModel
from utils.logger import logger
from utils.common import read_jsonl


# 自定义数据集
class DialogueDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.data = read_jsonl(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # 编码输入
        encoding = self.tokenizer(
            item["question"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        # 简化版：将answer转为标签（实际场景需调整）
        label = torch.tensor(0)  # 示例标签，需根据实际任务修改

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": label
        }


def load_train_config(config_path: str = "./configs/train.yaml") -> Dict:
    """加载训练配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def train_model(config_path: str = "./configs/train.yaml"):
    """模型训练主函数：支持混合精度、分布式"""
    # 1. 加载配置
    config = load_train_config(config_path)
    logger.info(f"加载训练配置：{config}")

    # 2. 初始化加速器（支持分布式/混合精度）
    accelerator = Accelerator(fp16=config["fp16"])

    # 3. 加载模型和tokenizer
    model = DialogueModel()
    tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")

    # 4. 加载并处理数据
    dataset = DialogueDataset(
        data_path=config["train_data_path"],
        tokenizer=tokenizer,
        max_length=512
    )

    # 划分训练集/验证集
    val_size = int(len(dataset) * config["val_split"])
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # 5. 训练参数
    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        num_train_epochs=config["epochs"],
        learning_rate=config["learning_rate"],
        gradient_accumulation_steps=config["grad_accum"],
        fp16=config["fp16"],
        ddp_find_unused_parameters=config.get("ddp", False),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir="./logs/training",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        greater_is_better=False
    )

    # 6. 初始化Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    # 7. 开始训练
    logger.info("开始模型训练...")
    trainer.train()

    # 8. 保存模型
    model.save_pretrained(config["save_path"])
    tokenizer.save_pretrained(config["save_path"])
    logger.info(f"模型保存完成：{config['save_path']}")

    # 9. 验证模型
    eval_results = trainer.evaluate()
    logger.info(f"验证结果：{eval_results}")


if __name__ == "__main__":
    train_model()