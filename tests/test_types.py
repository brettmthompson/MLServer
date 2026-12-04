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
import json
from kserve_predictive_server.types import InferenceRequest
from pydantic import ValidationError

from kserve_predictive_server import types


@pytest.mark.parametrize(
    "data",
    [
        [1, 2, 3],
        [1.0, 2.0, 3.0],
        [[1.0, 2.0, 3.0]],
        [34.5, 8.4],
        [True, False, True],
        ["one", "two", "three"],
    ],
)
def test_tensor_data(data):
    raw = json.dumps(data)
    tensor_data = types.TensorData.parse_raw(raw)

    assert tensor_data == types.TensorData(root=data)
    for tensor_elem, elem in zip(tensor_data, data):
        assert isinstance(tensor_elem, type(elem))


async def test_request_invalid_datatype(
    inference_request_invalid_datatype, datatype_error_message
):
    with pytest.raises(ValidationError) as excinfo:
        InferenceRequest.model_validate(inference_request_invalid_datatype)

    assert excinfo.value.errors()[0]["msg"] == datatype_error_message
