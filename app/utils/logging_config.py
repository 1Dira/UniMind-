"""Reusable logging setup for UniMind."""

import logging
from logging.handlers import RotatingFileHandler

from app.utils.config import LOGS_DIR


LOG_FILE = LOGS_DIR / "unimind.log"


def get_logger(name: str = "unimind") -> logging.Logger:
    """Return a configured logger without duplicating handlers on reruns."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers):
        file_handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
