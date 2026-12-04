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

from kserve_predictive_server.settings import Settings, ModelSettings
from kserve_predictive_server.types import InferenceRequest, InferenceResponse
from kserve_predictive_server.cloudevents import (
    CloudEventsMiddleware,
    CloudEventsTypes,
    CLOUDEVENTS_HEADER_MODEL_ID,
    CLOUDEVENTS_HEADER_TYPE,
)


@pytest.fixture
def cloudevents_middleware(settings: Settings) -> CloudEventsMiddleware:
    return CloudEventsMiddleware(settings=settings)


def test_request_headers(
    cloudevents_middleware: CloudEventsMiddleware,
    inference_request: InferenceRequest,
    sum_model_settings: ModelSettings,
):
    request_with_headers = cloudevents_middleware.request_middleware(
        inference_request, sum_model_settings
    )

    assert request_with_headers.parameters is not None
    assert request_with_headers.parameters.headers is not None

    headers = request_with_headers.parameters.headers
    assert CLOUDEVENTS_HEADER_MODEL_ID in headers
    assert headers[CLOUDEVENTS_HEADER_MODEL_ID] == sum_model_settings.name
    assert CLOUDEVENTS_HEADER_TYPE in headers
    assert headers[CLOUDEVENTS_HEADER_TYPE] == CloudEventsTypes.Request.value


def test_response_headers(
    cloudevents_middleware: CloudEventsMiddleware,
    inference_response: InferenceResponse,
    sum_model_settings: ModelSettings,
):
    response_with_headers = cloudevents_middleware.response_middleware(
        inference_response, sum_model_settings
    )

    assert response_with_headers.parameters is not None
    assert response_with_headers.parameters.headers is not None

    headers = response_with_headers.parameters.headers
    assert CLOUDEVENTS_HEADER_MODEL_ID in headers
    assert headers[CLOUDEVENTS_HEADER_MODEL_ID] == sum_model_settings.name
    assert CLOUDEVENTS_HEADER_TYPE in headers
    assert headers[CLOUDEVENTS_HEADER_TYPE] == CloudEventsTypes.Response.value
