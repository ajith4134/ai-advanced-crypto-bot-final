import logging
import sys
from datetime import datetime
from pathlib import Path
from logging.handlers import TimedRotatingFileHandler

from colorama import Fore, Style, init as colorama_init

colorama_init(autoreset=True)

_LOG_DIR = Path(__file__).parent.parent / "storage" / "logs" / "daily"
_LOG_DIR.mkdir(parents=True, exist_ok=True)

_COLORS = {
    "DEBUG":    Fore.CYAN,
    "INFO":     Fore.GREEN,
    "WARNING":  Fore.YELLOW,
    "ERROR":    Fore.RED,
    "CRITICAL": Fore.MAGENTA,
}


class _ColorFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        color = _COLORS.get(record.levelname, "")
        record.levelname = f"{color}{record.levelname:<8}{Style.RESET_ALL}"
        return super().format(record)


def get_logger(name: str = "bot") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    try:
        from core import config_manager as cfg
        level_str = cfg.get("bot.log_level", "INFO")
    except Exception:
        level_str = "INFO"

    level = getattr(logging, level_str.upper(), logging.INFO)
    logger.setLevel(level)

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(_ColorFormatter(
        fmt="%(asctime)s | %(levelname)s | %(name)-20s | %(message)s",
        datefmt="%H:%M:%S"
    ))
    logger.addHandler(console)

    # File handler — rotates daily, keeps 30 days
    log_file = _LOG_DIR / f"bot_{datetime.utcnow().strftime('%Y-%m-%d')}.log"
    file_handler = TimedRotatingFileHandler(
        log_file, when="midnight", interval=1, backupCount=30, utc=True
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger
