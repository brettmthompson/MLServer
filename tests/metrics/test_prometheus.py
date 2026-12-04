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
from prometheus_client import REGISTRY
from prometheus_client.multiprocess import MultiProcessCollector

from kserve_predictive_server.settings import Settings

from kserve_predictive_server.metrics.prometheus import PrometheusEndpoint


def test_get_registry(prometheus_endpoint: PrometheusEndpoint, settings: Settings):
    collectors = [c for c in prometheus_endpoint._registry._collector_to_names.keys()]

    assert len(collectors) == 1
    assert isinstance(collectors[0], MultiProcessCollector)
    assert collectors[0]._path == settings.metrics_dir


def test_get_registry_no_parallel(settings: Settings):
    settings.parallel_workers = 0
    endpoint = PrometheusEndpoint(settings)

    assert endpoint._registry == REGISTRY
