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

from prometheus_client import Histogram

from kserve_predictive_server.metrics.errors import MetricNotFound
from kserve_predictive_server.metrics.registry import MetricsRegistry


@pytest.fixture
def metrics_registry() -> MetricsRegistry:
    return MetricsRegistry()


@pytest.fixture
def metric(metrics_registry: MetricsRegistry) -> Histogram:
    return Histogram("foo", "bar bar2 bar3", registry=metrics_registry)


@pytest.mark.parametrize(
    "metric_name, expected", [("foo", True), ("something_else", False)]
)
def test_exists(
    metrics_registry: MetricsRegistry,
    metric: Histogram,
    metric_name: str,
    expected: bool,
):
    assert (metric_name in metrics_registry) == expected


def test_get(metrics_registry: MetricsRegistry, metric: Histogram):
    assert metrics_registry[metric._name] == metric


def test_get_error(metrics_registry: MetricsRegistry, metric: Histogram):
    with pytest.raises(MetricNotFound):
        metrics_registry["something_else"]
