from loguru import logger
import os
from dotenv import load_dotenv

load_dotenv()


def init_logger():
    """初始化日志配置：按天分割、保留7天、分级输出"""
    log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)

    # 移除默认日志输出
    logger.remove()

    # 控制台输出
    logger.add(
        sink=lambda msg: print(msg, end=""),
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    )

    # 文件输出（按天分割）
    logger.add(
        sink=os.path.join(log_dir, "app_{time:YYYY-MM-DD}.log"),
        rotation="00:00",
        retention="7 days",
        encoding="utf-8",
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
    )
    return logger


# 全局日志实例
logger = init_logger()