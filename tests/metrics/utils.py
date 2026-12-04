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
from prometheus_client import Metric, CollectorRegistry
from prometheus_client.parser import text_string_to_metric_families

from ..utils import RESTClient


class MetricsClient(RESTClient):
    def __init__(self, *args, metrics_endpoint: str = "/metrics", **kwargs):
        super().__init__(*args, **kwargs)
        self._metrics_endpoint = metrics_endpoint

    async def wait_until_ready(self) -> None:
        endpoint = f"http://{self._http_server}{self._metrics_endpoint}"
        await self._retry_get(endpoint)

    async def metrics(self) -> list[Metric]:
        endpoint = f"http://{self._http_server}{self._metrics_endpoint}"
        response = await self._session.get(endpoint)

        raw_metrics = await response.text()
        return list(text_string_to_metric_families(raw_metrics))


def find_metric(metrics: list[Metric], name: str) -> Metric | None:
    for metric in metrics:
        if metric.name == name:
            return metric

    return None


def unregister_metrics(registry: CollectorRegistry):
    # NOTE: Since `REGISTRY` objects are usually global, this method is NOT
    # thread-safe!!
    collectors = list(registry._collector_to_names.keys())
    for collector in collectors:
        registry.unregister(collector)
