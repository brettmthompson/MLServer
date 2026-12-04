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
from kserve_predictive_server.types import InferenceRequest

from kserve_predictive_server.rest.responses import ServerSentEvent


def test_sse_encode(inference_request: InferenceRequest):
    sse = ServerSentEvent(inference_request)
    encoded = sse.encode()
    as_string = encoded.decode("utf-8")

    expected_json = inference_request.model_dump_json().replace(" ", "")
    expected = f"data: {expected_json}\n\n"
    assert as_string == expected
