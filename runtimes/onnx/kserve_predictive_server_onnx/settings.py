# Copyright 2026 The KServe Authors.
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
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_core import ValidationError

from kserve_predictive_server.errors import ModelValidationError
from kserve_predictive_server.settings import ModelSettings

ENV_PREFIX_ONNX_SETTINGS = "KSERVE_PREDICTIVE_SERVER_MODEL_ONNX_"


class OnnxSettings(BaseSettings):
    """Settings for the ONNX runtime (parameters.extra / env)."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX_ONNX_SETTINGS,
        extra="ignore",
        protected_namespaces=(),
    )

    providers: list[str] | None = None
    """Ordered list of execution providers; tried in this order."""

    provider_options: dict[str, Any] | list[dict[str, Any]] | None = None
    """Provider-specific options, aligned with the providers list."""

    session_options: dict[str, Any] | None = None
    """ONNX Runtime SessionOptions attributes applied at load."""

    session_config_entries: dict[str, Any] | None = None
    """Key/value entries applied via SessionOptions.add_session_config_entry."""

    run_options: dict[str, Any] | None = None
    """ONNX Runtime RunOptions attributes applied per inference."""

    cuda_graph: bool = False
    """Replay CUDA Graphs using fixed FP32 tensors and persistent device buffers."""

    cuda_blocking_sync: bool = False
    """Use blocking host synchronization on the process's CUDA device context."""


def _get_env_settings() -> dict[str, Any]:
    """Read ONNX settings from ``KSERVE_PREDICTIVE_SERVER_MODEL_ONNX_*``."""
    env_settings = OnnxSettings()
    return env_settings.model_dump(exclude_defaults=True, exclude_none=True)


def _merge_onnx_settings_extra(model_settings: ModelSettings) -> dict[str, Any]:
    """
    Merge parameters.extra with env; file overrides env for conflicting keys.
    """
    extra_params = (
        model_settings.parameters.extra
        if model_settings.parameters is not None
        else None
    )
    if extra_params is None:
        extra_params = {}

    if not isinstance(extra_params, dict):
        raise ModelValidationError("OnnxModel parameters.extra must be a dict")

    env_params = _get_env_settings()
    settings_params = dict(env_params)
    settings_params.update(extra_params)
    return settings_params


def get_onnx_settings(model_settings: ModelSettings) -> OnnxSettings:
    """Parse ONNX settings from model parameters and environment."""
    extra = _merge_onnx_settings_extra(model_settings)
    try:
        return OnnxSettings(**extra)
    except ValidationError as exc:
        raise ModelValidationError(
            f"OnnxModel parameters.extra is invalid: {exc}"
        ) from exc
