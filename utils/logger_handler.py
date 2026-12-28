import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler

from path_tool import get_abs_path


# 日志根目录；进程启动前设置环境变量 AGENT_LOG_SUBDIR（如 qq）可把日志整体放到 logs/<subdir>/ 下
LOG_DIR = get_abs_path("logs")
_log_subdir = os.getenv("AGENT_LOG_SUBDIR", "").strip()
if _log_subdir:
    LOG_DIR = os.path.join(LOG_DIR, _log_subdir)

os.makedirs(LOG_DIR, exist_ok=True)

# 滚动策略：单文件上限 5MB，最多保留 5 个历史文件
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 5

# 日志的格式配置
DEFAULT_LOG_FORMAT = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'    #(时间 - 名字 - 级别 - 文件名：对应行 - 日志正文)
)


def get_logger(
        name="agent",
        console_level=logging.INFO,
        file_level=logging.DEBUG,
        log_file=None
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    # 控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)
    logger.addHandler(console_handler)

    # 文件 handler（按大小滚动，避免无限增长）
    if not log_file:
        log_file = os.path.join(LOG_DIR, f"{name}_{datetime.now().strftime('%Y%m%d')}.log")

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)
    logger.addHandler(file_handler)

    return logger


# 快捷获取日志器
logger = get_logger()
