import json
from typing import List, Any
from .logger import logger

def read_txt(file_path: str) -> List[str]:
    """读取txt文件，返回每行内容的列表"""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        logger.warning(f"文件不存在：{file_path}，返回空列表")
        return []
    except Exception as e:
        logger.error(f"读取txt失败：{file_path}，错误：{str(e)}")
        return []

def write_txt(file_path: str, content: List[str]):
    """写入txt文件，每行一个元素"""
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(content))
        logger.info(f"写入txt成功：{file_path}，共{len(content)}行")
    except Exception as e:
        logger.error(f"写入txt失败：{file_path}，错误：{str(e)}")

def read_jsonl(file_path: str) -> List[dict]:
    """读取jsonl文件，返回字典列表"""
    data = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        logger.info(f"读取jsonl成功：{file_path}，共{len(data)}条")
        return data
    except FileNotFoundError:
        logger.warning(f"文件不存在：{file_path}，返回空列表")
        return []
    except Exception as e:
        logger.error(f"读取jsonl失败：{file_path}，错误：{str(e)}")
        return []

def write_jsonl(file_path: str, data: List[dict]):
    """写入jsonl文件，每行一个json对象"""
    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        logger.info(f"写入jsonl成功：{file_path}，共{len(data)}条")
    except Exception as e:
        logger.error(f"写入jsonl失败：{file_path}，错误：{str(e)}")