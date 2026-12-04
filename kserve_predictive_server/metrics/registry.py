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
from prometheus_client import CollectorRegistry
from prometheus_client.metrics import MetricWrapperBase

from .errors import MetricNotFound


class MetricsRegistry(CollectorRegistry):
    """
    Keep track of registered metrics to allow reusing them.
    """

    def exists(self, metric_name: str) -> bool:
        return metric_name in self._names_to_collectors

    def get(self, metric_name: str) -> MetricWrapperBase:
        if metric_name not in self._names_to_collectors:
            raise MetricNotFound(metric_name)

        collector = self._names_to_collectors[metric_name]
        if not isinstance(collector, MetricWrapperBase):
            raise MetricNotFound(metric_name, collector)

        return collector

    def __getitem__(self, metric_name: str) -> MetricWrapperBase:
        return self.get(metric_name)

    def __contains__(self, metric_name: str) -> bool:
        return self.exists(metric_name)


REGISTRY = MetricsRegistry(auto_describe=True)
