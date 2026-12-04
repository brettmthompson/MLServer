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
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kserve_predictive_server import Settings, KServePredictiveServer
from pytest import fixture
from collections.abc import AsyncGenerator, Generator
from kserve_predictive_server.grpc.dataplane_pb2_grpc import GRPCInferenceServiceStub
from grpc import aio


@fixture
def settings(settings: Settings) -> Settings:
    settings.tracing_server = "something:port"
    return settings


@fixture
def span_exporter(mocker) -> Generator[SpanExporter, None, None]:
    span_exporter = InMemorySpanExporter()
    mocker.patch(
        "kserve_predictive_server.tracing._create_span_exporter",
        return_value=span_exporter,
    )
    yield span_exporter
    span_exporter.clear()


@fixture(autouse=True)
def tracer_provider(
    mocker, span_exporter, settings
) -> Generator[TracerProvider, None, None]:
    resource = Resource(
        attributes={"service.name.testing": "kserve-predictive-server-testing"}
    )
    tracer_provider = TracerProvider(resource=resource)
    span_processor = SimpleSpanProcessor(span_exporter)
    tracer_provider.add_span_processor(span_processor)

    mocker.patch(
        "kserve_predictive_server.rest.app.get_tracer_provider",
        return_value=tracer_provider,
    )
    mocker.patch(
        "kserve_predictive_server.grpc.server.get_tracer_provider",
        return_value=tracer_provider,
    )
    yield tracer_provider
    tracer_provider.shutdown()


@fixture
async def inference_service_stub(
    kserve_predictive_server: KServePredictiveServer, settings: Settings
) -> AsyncGenerator[GRPCInferenceServiceStub, None]:
    async with aio.insecure_channel(f"{settings.host}:{settings.grpc_port}") as channel:
        yield GRPCInferenceServiceStub(channel)
