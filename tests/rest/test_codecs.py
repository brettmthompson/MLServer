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
import numpy as np
import json

from typing import Any

from kserve_predictive_server.codecs import (
    NumpyCodec,
    StringCodec,
    InputCodec,
    Base64Codec,
)
from kserve_predictive_server.rest.responses import Response


@pytest.mark.parametrize(
    "decoded, codec, expected",
    [
        (
            np.array([21.0]),
            NumpyCodec,
            {
                "name": "output-0",
                "datatype": "FP64",
                "shape": [1, 1],
                "data": [21.0],
                "parameters": {
                    "content_type": NumpyCodec.ContentType,
                },
            },
        ),
        (
            np.array([[b"\x01"], [b"\x02"]], dtype=bytes),
            NumpyCodec,
            {
                "name": "output-0",
                "datatype": "BYTES",
                "shape": [2, 1],
                "data": ["\x01\x02"],
                "parameters": {
                    "content_type": NumpyCodec.ContentType,
                },
            },
        ),
        (
            ["hey", "what's", "up"],
            StringCodec,
            {
                "name": "output-0",
                "datatype": "BYTES",
                "shape": [3, 1],
                "data": ["hey", "what's", "up"],
                "parameters": {
                    "content_type": StringCodec.ContentType,
                },
            },
        ),
        (
            [b"Python is fun"],
            Base64Codec,
            {
                "name": "output-0",
                "shape": [1, 1],
                "datatype": "BYTES",
                "data": ["UHl0aG9uIGlzIGZ1bg=="],
                "parameters": {
                    "content_type": Base64Codec.ContentType,
                },
            },
        ),
    ],
)
def test_encode_output_tensor(decoded: Any, codec: InputCodec, expected: dict):
    # Serialise response into final output bytes
    payload = codec.encode_output(name="output-0", payload=decoded)
    response = Response(content=None)
    rendered_as_bytes = response.render(payload.model_dump())

    # Decode response back into JSON and check if it matches the expected one
    rendered = rendered_as_bytes.decode("utf8")
    loaded_back = json.loads(rendered)
    assert loaded_back == expected
