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

from kserve_predictive_server.model import MLModel
from kserve_predictive_server.types import InferenceRequest
from kserve_predictive_server.server import KServePredictiveServer
from kserve_predictive_server.settings import Settings
from kserve_predictive_server.metrics.context import MODEL_NAME_LABEL

from ..utils import RESTClient
from .utils import MetricsClient, find_metric


@pytest.fixture
async def rest_client(
    kserve_predictive_server: KServePredictiveServer, settings: Settings
):
    http_server = f"{settings.host}:{settings.http_port}"
    return RESTClient(http_server)


async def test_parallel_queue_metrics(
    metrics_client: MetricsClient,
    rest_client: RESTClient,
    inference_request: InferenceRequest,
    sum_model: MLModel,
):
    await rest_client.wait_until_ready()
    metric_name = "parallel_request_queue"

    expected_handled = 5
    await asyncio.gather(
        *[
            rest_client.infer(sum_model.name, inference_request)
            for _ in range(expected_handled)
        ]
    )

    metrics = await metrics_client.metrics()
    parallel_request_queue = find_metric(metrics, metric_name)
    assert parallel_request_queue is not None
    assert len(parallel_request_queue.samples) != 0


async def test_batch_queue_metrics(
    metrics_client: MetricsClient,
    rest_client: RESTClient,
    inference_request: InferenceRequest,
    sum_model: MLModel,
):
    await rest_client.wait_until_ready()
    metric_name = "batch_request_queue"

    expected_handled = 5
    await asyncio.gather(
        *[
            rest_client.infer(sum_model.name, inference_request)
            for _ in range(expected_handled)
        ]
    )

    metrics = await metrics_client.metrics()
    batch_request_queue = find_metric(metrics, metric_name)
    assert batch_request_queue is not None
    assert len(batch_request_queue.samples) != 0

    last_bucket = batch_request_queue.samples[-1]
    assert MODEL_NAME_LABEL in last_bucket.labels
    assert last_bucket.labels[MODEL_NAME_LABEL] == sum_model.name
