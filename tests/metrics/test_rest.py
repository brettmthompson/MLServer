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
import asyncio

from kserve_predictive_server.model import MLModel
from kserve_predictive_server.types import InferenceRequest

from ..utils import RESTClient
from .utils import MetricsClient, find_metric


async def test_rest_metrics(
    metrics_client: MetricsClient,
    rest_client: RESTClient,
    inference_request: InferenceRequest,
    sum_model: MLModel,
):
    await rest_client.wait_until_ready()
    metric_name = "rest_server_requests"

    # Get metrics for REST server before sending any requests
    metrics = await metrics_client.metrics()
    rest_server_requests = find_metric(metrics, metric_name)
    assert rest_server_requests is None

    expected_handled = 5
    await asyncio.gather(
        *[
            rest_client.infer(sum_model.name, inference_request)
            for _ in range(expected_handled)
        ]
    )

    metrics = await metrics_client.metrics()
    rest_server_requests = find_metric(metrics, metric_name)
    assert rest_server_requests is not None
    assert len(rest_server_requests.samples) == 1
    assert rest_server_requests.samples[0].value == expected_handled
