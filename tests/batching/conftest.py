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
import os
import pytest
import random

from collections.abc import Awaitable, Callable, Generator

from kserve_predictive_server.utils import generate_uuid
from kserve_predictive_server.types import InferenceRequest, TensorData
from kserve_predictive_server.model import MLModel
from kserve_predictive_server.context import model_context
from kserve_predictive_server.batching.adaptive import AdaptiveBatcher
from kserve_predictive_server.settings import ModelSettings

from ..conftest import TESTDATA_PATH

RequestSender = Callable[[], Awaitable[tuple[str, InferenceRequest]]]


@pytest.fixture(autouse=True)
def sum_model_context(
    sum_model_settings: ModelSettings,
) -> Generator[ModelSettings, None, None]:
    with model_context(sum_model_settings):
        yield sum_model_settings


@pytest.fixture(params=["inference-request.json", "inference-request-with-output.json"])
def inference_request(request) -> InferenceRequest:
    payload_path = os.path.join(TESTDATA_PATH, request.param)
    return InferenceRequest.parse_file(payload_path)


@pytest.fixture
def adaptive_batcher(sum_model: MLModel) -> AdaptiveBatcher:
    return AdaptiveBatcher(sum_model)


@pytest.fixture
def send_request(
    adaptive_batcher: AdaptiveBatcher, inference_request: InferenceRequest
) -> RequestSender:
    async def _send_request():
        # Change the UUID so that it's a new one
        pred_id = generate_uuid()

        # Generate random data to ensure we catch any out-of-order issues
        request_input = inference_request.inputs[0]
        request_input.data = TensorData(root=[random.randint(1, 100) for _ in range(3)])
        new_req = InferenceRequest(id=pred_id, inputs=[request_input])
        internal_id, _ = await adaptive_batcher._queue_request(new_req)

        return internal_id, new_req

    return _send_request
