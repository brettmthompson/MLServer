# Copyright Seldon Technologies Ltd.
# Copyright 2026 The KServe Authors.
#
# Modified from MLServer by The KServe Authors in 2026.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import json
import logging
import sys

from logging import StreamHandler
from pathlib import Path
import logging.config

from .context import model_name_var, model_version_var
from .settings import Settings

LoggerName = "kserve_predictive_server"

logger = logging.getLogger(LoggerName)

_STREAM_HANDLER_NAME = "stdout_stream_handler"


def get_logger():
    return logger


def get_log_level() -> int:
    """Return the effective log level of the KServe Predictive Server logger.

    Runtimes can use this to propagate KServe Predictive Server's log verbosity
    to their underlying framework-specific logging systems.
    """
    return logger.getEffectiveLevel()


def apply_logging_file(logging_settings: str | dict):
    if isinstance(logging_settings, str) and Path(logging_settings).is_file():
        if "json" in Path(logging_settings).suffix:
            with open(logging_settings) as settings_file:
                config = json.load(settings_file)
            config.setdefault("disable_existing_loggers", False)
            logging.config.dictConfig(config)
        else:
            logging.config.fileConfig(
                fname=logging_settings, disable_existing_loggers=False
            )
    elif isinstance(logging_settings, dict):
        logging_settings = {**logging_settings}
        logging_settings.setdefault("disable_existing_loggers", False)
        logging.config.dictConfig(logging_settings)
    else:
        logger.warning("Unable to parse logging_settings.")


class ModelLoggerFormatter(logging.Formatter):
    """Log formatter incorporating model details, e.g. name and version."""

    _UNSTRUCTURED_FORMAT = "%(asctime)s [%(name)s]%(model)s %(levelname)s - %(message)s"
    _STRUCTURED_FORMAT = (
        '{"time": "%(asctime)s", "name": "%(name)s", "level": "%(levelname)s", '
        '"message": %(json_message)s %(model)s}'
    )

    def __init__(self, settings: Settings | None):
        self.use_structured_logging = (
            settings is not None and settings.use_structured_logging
        )
        super().__init__(
            self._STRUCTURED_FORMAT
            if self.use_structured_logging
            else self._UNSTRUCTURED_FORMAT
        )

    @staticmethod
    def _format_unstructured_model_details(name: str, version: str) -> str:
        if not name:
            return ""
        elif not version:
            return f"[{name}]"
        else:
            return f"[{name}:{version}]"

    @staticmethod
    def _format_structured_model_details(name: str, version: str) -> str:
        if not name:
            return ""
        model_details = f', "model_name": {json.dumps(name)}'
        if version:
            model_details += f', "model_version": {json.dumps(version)}'
        return model_details

    def formatMessage(self, record: logging.LogRecord) -> str:
        if self.use_structured_logging:
            record.json_message = json.dumps(record.message)
        return super().formatMessage(record)

    def format(self, record: logging.LogRecord) -> str:
        model_name = model_name_var.get("")
        model_version = model_version_var.get("")

        record.model = (
            self._format_structured_model_details(model_name, model_version)
            if self.use_structured_logging
            else self._format_unstructured_model_details(model_name, model_version)
        )

        return super().format(record)


def _find_handler(logger: logging.Logger, handler_name: str) -> logging.Handler | None:
    for h in logger.handlers:
        if h.get_name() == handler_name:
            return h
    return None


def configure_logger(settings: Settings | None = None):
    logger = get_logger()

    # Don't add handler twice
    handler = _find_handler(logger, _STREAM_HANDLER_NAME)
    if handler is None:
        handler = StreamHandler(sys.stdout)
        handler.set_name(_STREAM_HANDLER_NAME)
        logger.addHandler(handler)

    handler.setFormatter(ModelLoggerFormatter(settings))

    if settings and settings.debug:
        logger.setLevel(logging.DEBUG)
    elif settings:
        logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    else:
        logger.setLevel(logging.INFO)

    if settings and settings.logging_settings:
        apply_logging_file(settings.logging_settings)

    return logger
