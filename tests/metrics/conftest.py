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

from kserve_predictive_server.server import KServePredictiveServer
from kserve_predictive_server.settings import Settings
from kserve_predictive_server.metrics.prometheus import PrometheusEndpoint

from .utils import MetricsClient


@pytest.fixture
def prometheus_endpoint(settings: Settings) -> PrometheusEndpoint:
    return PrometheusEndpoint(settings)


@pytest.fixture
async def metrics_client(
    kserve_predictive_server: KServePredictiveServer, settings: Settings
):
    http_server = f"{settings.host}:{settings.metrics_port}"
    client = MetricsClient(
        http_server,
        metrics_endpoint=settings.metrics_endpoint,  # type: ignore[arg-type]
    )

    yield client

    await client.close()
