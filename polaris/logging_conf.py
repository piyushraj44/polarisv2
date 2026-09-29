"""Logging setup. One call, idempotent, used by both the API and the CLIs."""

from __future__ import annotations

import logging
import sys
from typing import Any

_CONFIGURED = False

_LEVEL_COLOURS = {
    "DEBUG": "\033[36m",
    "INFO": "\033[32m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[35m",
}
_RESET = "\033[0m"


class _Formatter(logging.Formatter):
    def __init__(self, colour: bool) -> None:
        super().__init__("%(asctime)s %(levelname)-8s %(name)-28s %(message)s",
                         datefmt="%H:%M:%S")
        self.colour = colour

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if self.colour:
            c = _LEVEL_COLOURS.get(record.levelname)
            if c:
                text = text.replace(record.levelname, f"{c}{record.levelname}{_RESET}", 1)
        return text


def setup_logging(level: str | int = "INFO", **_: Any) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_Formatter(colour=sys.stdout.isatty()))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # These are chatty and add nothing during a demo.
    for noisy in ("urllib3", "botocore", "matplotlib", "asyncio",
                  "earthaccess", "fiona", "rasterio", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
