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
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from kserve_predictive_server.settings import Settings


_TRACER_PROVIDER: TracerProvider | None = None


def _create_resource(settings: Settings) -> Resource:
    return Resource(
        attributes={
            SERVICE_NAME: settings.server_name,
            SERVICE_VERSION: settings.server_version,
        }
    )


def _create_span_exporter(settings: Settings) -> SpanExporter:
    return OTLPSpanExporter(insecure=True, endpoint=settings.tracing_server)


def get_tracer_provider(settings: Settings) -> TracerProvider:
    global _TRACER_PROVIDER
    if _TRACER_PROVIDER is not None:
        return _TRACER_PROVIDER

    resource = _create_resource(settings)
    tracer_provider = TracerProvider(resource=resource)
    span_exporter = _create_span_exporter(settings)
    span_processor = BatchSpanProcessor(span_exporter)
    tracer_provider.add_span_processor(span_processor)

    _TRACER_PROVIDER = tracer_provider
    return _TRACER_PROVIDER
