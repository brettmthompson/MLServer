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
import pytest
import asyncio
import random

from collections.abc import Generator
from prometheus_client import Histogram

from kserve_predictive_server.settings import ModelSettings, ModelParameters
from kserve_predictive_server.metrics.registry import MetricsRegistry
from kserve_predictive_server.metrics.errors import InvalidModelContext
from kserve_predictive_server.metrics.context import (
    MODEL_NAME_LABEL,
    MODEL_VERSION_LABEL,
    register,
    log,
    _get_labels_from_context,
)
from kserve_predictive_server.context import model_context

from ..fixtures import SumModel


@pytest.fixture
def sum_model_context(
    sum_model_settings: ModelSettings,
) -> Generator[ModelSettings, None, None]:
    with model_context(sum_model_settings):
        yield sum_model_settings


@pytest.mark.parametrize(
    "name, version, expected",
    [
        (
            "foo",
            "v1.0",
            {MODEL_NAME_LABEL: "foo", MODEL_VERSION_LABEL: "v1.0"},
        ),
        ("foo", None, {MODEL_NAME_LABEL: "foo", MODEL_VERSION_LABEL: ""}),
    ],
)
def test_model_context(name: str, version: str | None, expected: dict):
    model_settings = ModelSettings(
        name=name, implementation=SumModel, parameters=ModelParameters(version=version)
    )
    with pytest.raises(InvalidModelContext):
        _get_labels_from_context()

    with model_context(model_settings):
        labels = _get_labels_from_context()
        assert labels == expected

    with pytest.raises(InvalidModelContext):
        _get_labels_from_context()


async def test_model_context_multiple():
    async def _get_labels(model_settings: ModelSettings) -> dict:
        with model_context(model_settings):
            # Force contexts to be overlapped by introducing a random wait
            secs_to_wait = random.random()
            await asyncio.sleep(secs_to_wait)
            return _get_labels_from_context()

    models_settings = [
        ModelSettings(name=f"model-{idx}", implementation=SumModel) for idx in range(10)
    ]

    models_labels = await asyncio.gather(
        *[_get_labels(model_settings) for model_settings in models_settings]
    )

    assert len(models_labels) == len(models_settings)
    for model_settings, model_labels in zip(models_settings, models_labels):
        assert model_labels[MODEL_NAME_LABEL] == model_settings.name
        assert model_labels[MODEL_VERSION_LABEL] == ""


def test_register(metrics_registry: MetricsRegistry, sum_model_context: ModelSettings):
    register("foo", "My custom description")

    assert "foo" in metrics_registry

    metric = metrics_registry["foo"]
    assert isinstance(metric, Histogram)
    assert metric._documentation == "My custom description"


def test_log(metrics_registry: MetricsRegistry, sum_model_context: ModelSettings):
    log(foo=3.2)

    assert "foo" in metrics_registry

    metric = metrics_registry["foo"]
    assert isinstance(metric, Histogram)
    assert len(metric._metrics) == 1
    version = sum_model_context.version or ""
    labeled_metric = metric._metrics[  # type: ignore[index]
        (sum_model_context.name, version)
    ]
    assert labeled_metric._sum._value == 3.2  # type: ignore[attr-defined]
