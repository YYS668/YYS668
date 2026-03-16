import json
import random
from typing import List, Dict
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet
from utils.logger import logger
from utils.common import read_jsonl, write_jsonl
import nltk

# 下载nltk依赖（首次运行需要）
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('wordnet')

# 同义词替换词典（中文示例）
CHINESE_SYNONYMS = {
    "学习": ["研习", "进修", "求学"],
    "编程": ["编码", "程序设计"],
    "Python": ["python"],
    "教程": ["指南", "教程文档"],
    "例子": ["示例", "实例"]
}


def clean_training_data(input_path: str, output_path: str) -> List[Dict]:
    """
    清洗训练数据：
    1. 过滤空值/无效数据
    2. 去重
    3. 清理特殊字符
    """
    raw_data = read_jsonl(input_path)
    if not raw_data:
        logger.warning("原始数据为空，无需清洗")
        return []

    cleaned_data = []
    seen = set()  # 去重集合

    for item in raw_data:
        # 1. 检查关键字段
        question = item.get("question", "").strip()
        answer = item.get("answer", "").strip()
        if not question or not answer:
            logger.warning(f"过滤空数据：{item}")
            continue

        # 2. 清理特殊字符
        question = question.replace("\n", " ").replace("\r", " ").replace("\t", " ")
        answer = answer.replace("\n", " ").replace("\r", " ").replace("\t", " ")

        # 3. 去重（基于问答组合）
        unique_key = f"{question}_{answer}"
        if unique_key in seen:
            logger.debug(f"过滤重复数据：{question[:20]}...")
            continue
        seen.add(unique_key)

        # 4. 过滤过短数据
        if len(question) < 2 or len(answer) < 5:
            logger.warning(f"过滤过短数据：{question} -> {answer}")
            continue

        cleaned_data.append({
            "question": question,
            "answer": answer,
            "source": item.get("source", "runoob"),
            "clean_time": item.get("crawl_time", "")
        })

    # 保存清洗后数据
    write_jsonl(output_path, cleaned_data)
    logger.info(f"数据清洗完成：原始{len(raw_data)}条，清洗后{len(cleaned_data)}条")
    return cleaned_data


def synonym_replacement(text: str, lang: str = "zh") -> str:
    """同义词替换：数据增强"""
    if lang == "zh":
        words = text.split()
        new_words = []
        for word in words:
            if word in CHINESE_SYNONYMS and random.random() < 0.3:
                # 30%概率替换为同义词
                new_word = random.choice(CHINESE_SYNONYMS[word])
                new_words.append(new_word)
            else:
                new_words.append(word)
        return " ".join(new_words)
    else:
        # 英文同义词替换
        words = word_tokenize(text)
        new_words = []
        for word in words:
            synonyms = wordnet.synsets(word)
            if synonyms and random.random() < 0.3:
                synonym = synonyms[0].lemmas()[0].name()
                new_words.append(synonym)
            else:
                new_words.append(word)
        return " ".join(new_words)


def augment_training_data(input_path: str, output_path: str, augment_ratio: float = 0.5) -> List[Dict]:
    """
    数据增强：
    1. 同义词替换
    2. 随机插入/删除（简化版）
    """
    clean_data = read_jsonl(input_path)
    if not clean_data:
        logger.warning("清洗后数据为空，无需增强")
        return []

    augmented_data = clean_data.copy()
    augment_count = int(len(clean_data) * augment_ratio)

    # 随机选择部分数据进行增强
    for item in random.sample(clean_data, augment_count):
        augmented_item = item.copy()
        # 对问题进行同义词替换
        augmented_item["question"] = synonym_replacement(item["question"])
        augmented_data.append(augmented_item)

    # 打乱数据顺序
    random.shuffle(augmented_data)

    # 保存增强后数据
    write_jsonl(output_path, augmented_data)
    logger.info(f"数据增强完成：原始{len(clean_data)}条，增强后{len(augmented_data)}条")
    return augmented_data


def convert_to_model_format(input_path: str, output_path: str):
    """转换为模型训练格式（适配transformers）"""
    data = read_jsonl(input_path)
    formatted_data = []

    for item in data:
        formatted_data.append({
            "input_ids": item["question"],
            "labels": item["answer"]
        })

    write_jsonl(output_path, formatted_data)
    logger.info(f"转换模型格式完成：{output_path}")


# 测试用例
if __name__ == "__main__":
    # 示例：清洗并增强数据
    clean_training_data(
        input_path="./data/training_data/raw_data.jsonl",
        output_path="./data/training_data/clean_data.jsonl"
    )
    augment_training_data(
        input_path="./data/training_data/clean_data.jsonl",
        output_path="./data/training_data/augmented_data.jsonl",
        augment_ratio=0.5
    )