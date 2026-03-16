import pytest
import json
from pathlib import Path
from data.processor import clean_training_data, synonym_replacement


def test_clean_training_data(tmp_path):
    """测试数据清洗功能"""
    # 构造测试数据
    input_file = tmp_path / "raw_data.jsonl"
    test_data = [
        {"question": "什么是Python？", "answer": "Python是编程语言"},
        {"question": "什么是Python？", "answer": "Python是编程语言"},  # 重复
        {"question": "", "answer": "空问题"},  # 空问题
        {"question": "短", "answer": "短回答"},  # 过短
        {"question": "如何学习编程？", "answer": ""}  # 空回答
    ]
    input_file.write_text("\n".join([json.dumps(item, ensure_ascii=False) for item in test_data]), encoding="utf-8")

    # 执行清洗
    output_file = tmp_path / "clean_data.jsonl"
    cleaned_data = clean_training_data(str(input_file), str(output_file))

    # 验证结果
    assert len(cleaned_data) == 1  # 仅保留1条有效数据
    assert cleaned_data[0]["question"] == "什么是Python？"
    assert cleaned_data[0]["answer"] == "Python是编程语言"


def test_synonym_replacement():
    """测试同义词替换"""
    text = "学习Python编程"
    augmented_text = synonym_replacement(text)
    assert augmented_text != text  # 应该被替换
    assert "Python" in augmented_text  # 保留核心词