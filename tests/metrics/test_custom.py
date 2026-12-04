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
import os

from aiofiles.os import path

from kserve_predictive_server import metrics
from kserve_predictive_server.server import KServePredictiveServer
from kserve_predictive_server.model import MLModel
from kserve_predictive_server.settings import ModelSettings
from kserve_predictive_server.types import InferenceRequest, InferenceResponse
from kserve_predictive_server.metrics.context import MODEL_NAME_LABEL

from ..utils import RESTClient
from .utils import MetricsClient, find_metric

CUSTOM_METRIC_NAME = "my_custom_metric"


class CustomMetricsModel(MLModel):
    async def load(self) -> bool:
        metrics.register(CUSTOM_METRIC_NAME, "Test custom counter")
        self.reqs = 0
        return True

    async def predict(self, req: InferenceRequest) -> InferenceResponse:
        self.reqs += 1
        metrics.log(my_custom_metric=self.reqs)
        return InferenceResponse(model_name=self.name, outputs=[])


@pytest.fixture
async def custom_metrics_model(
    kserve_predictive_server: KServePredictiveServer,
) -> MLModel:
    model_settings = ModelSettings(
        name="custom-metrics-model", implementation=CustomMetricsModel
    )
    return await kserve_predictive_server._model_registry.load(model_settings)


async def test_db_files(
    custom_metrics_model: MLModel,
    rest_client: RESTClient,
    kserve_predictive_server: KServePredictiveServer,
    inference_request: InferenceRequest,
):
    # Ensure each worker gets a request / response so that it can create the
    # relevant metric files
    await rest_client.wait_until_ready()
    await asyncio.gather(
        *[
            rest_client.infer(custom_metrics_model.name, inference_request)
            for _ in range(kserve_predictive_server._settings.parallel_workers)
        ]
    )

    assert kserve_predictive_server._settings.parallel_workers > 0
    ipr = kserve_predictive_server._inference_pool_registry
    assert ipr is not None
    default_pool = ipr._default_pool
    assert default_pool is not None
    for pid in default_pool._workers:
        db_file = os.path.join(
            kserve_predictive_server._settings.metrics_dir, f"histogram_{pid}.db"
        )
        assert await path.isfile(db_file)


async def test_custom_metrics(
    custom_metrics_model: MLModel,
    inference_request: InferenceRequest,
    metrics_client: MetricsClient,
    rest_client: RESTClient,
):
    await rest_client.wait_until_ready()

    metrics = await metrics_client.metrics()
    custom_counter = find_metric(metrics, CUSTOM_METRIC_NAME)
    assert custom_counter is None

    expected_value = 5
    await asyncio.gather(
        *[
            rest_client.infer(custom_metrics_model.name, inference_request)
            for _ in range(expected_value)
        ]
    )

    metrics = await metrics_client.metrics()
    custom_metric = find_metric(metrics, CUSTOM_METRIC_NAME)
    assert custom_metric is not None

    last_bucket = custom_metric.samples[-1]
    assert last_bucket.value == expected_value
    assert MODEL_NAME_LABEL in last_bucket.labels
    assert last_bucket.labels[MODEL_NAME_LABEL] == custom_metrics_model.name
