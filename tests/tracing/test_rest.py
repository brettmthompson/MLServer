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
import json

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kserve_predictive_server.model import MLModel
from kserve_predictive_server.types import InferenceRequest

from ..utils import RESTClient


async def test_tracing(
    span_exporter: InMemorySpanExporter,
    rest_client: RESTClient,
    inference_request: InferenceRequest,
    sum_model: MLModel,
):
    await rest_client.wait_until_ready()

    _ = await rest_client.infer(sum_model.name, inference_request)

    spans = [json.loads(span.to_json()) for span in span_exporter.get_finished_spans()]
    assert len(spans) > 0

    trace_ids = set()
    for s in spans:
        assert "/v2/models/{model_name}/infer" in s["name"]
        assert (
            "service.name.testing" in s["resource"]["attributes"]
            and s["resource"]["attributes"]["service.name.testing"]
            == "kserve-predictive-server-testing"
        )
        trace_ids.add(s["context"]["trace_id"])
    assert len(trace_ids) == 1

    server_spans = [s for s in spans if s["kind"] == "SpanKind.SERVER"]
    assert len(server_spans) == 1
    assert server_spans[0]["parent_id"] is None
