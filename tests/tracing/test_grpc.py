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

from kserve_predictive_server.grpc import dataplane_pb2 as pb
from kserve_predictive_server.grpc.dataplane_pb2_grpc import GRPCInferenceServiceStub


# Import fixture from `grpc` module
from ..grpc.conftest import model_infer_request  # noqa: F401


async def test_grpc_metrics(
    span_exporter: InMemorySpanExporter,
    inference_service_stub: GRPCInferenceServiceStub,
    model_infer_request: pb.ModelInferRequest,  # noqa: F811
):
    _ = await inference_service_stub.ModelInfer(model_infer_request)

    spans = [json.loads(span.to_json()) for span in span_exporter.get_finished_spans()]
    assert len(spans) == 1

    span = spans[0]
    assert span["name"] == "/inference.GRPCInferenceService/ModelInfer"
    assert (
        "service.name.testing" in span["resource"]["attributes"]
        and span["resource"]["attributes"]["service.name.testing"]
        == "kserve-predictive-server-testing"
    )
    assert span["kind"] == "SpanKind.SERVER"
    assert span["parent_id"] is None
