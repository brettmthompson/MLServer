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
# seperate file to side step circular dependency on the decode_str function

import json
import numpy as np
from typing import Any

try:
    import orjson
except ImportError:
    orjson = None  # type: ignore

from .string import decode_str
from .lists import as_list
from .utils import InputOrOutput


# originally taken from: kserve_predictive_server/rest/responses.py
class _BytesJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, bytes):
            # If we get a bytes payload, try to decode it back to a string on a
            # "best effort" basis
            return decode_str(obj)

        return super().default(self, obj)


def _encode_object_to_bytes(obj: Any) -> str:
    """
    Add compatibility with `bytes` payloads to `orjson`
    """
    if isinstance(obj, bytes):
        # If we get a bytes payload, try to decode it back to a string on a
        # "best effort" basis
        return decode_str(obj)

    raise TypeError


def encode_to_json_bytes(v: Any) -> bytes:
    """encodes a dict into json bytes, can deal with byte like values gracefully"""
    if orjson is None:
        # Original implementation of starlette's JSONResponse, using our
        # custom encoder (capable of "encoding" bytes).
        # Original implementation can be seen here:
        # https://github.com/encode/starlette/blob/
        # f53faba229e3fa2844bc3753e233d9c1f54cca52/starlette/responses.py#L173-L180
        return json.dumps(
            v,
            ensure_ascii=False,
            allow_nan=False,
            indent=None,
            separators=(",", ":"),
            cls=_BytesJSONEncoder,
        ).encode("utf-8")

    return orjson.dumps(v, default=_encode_object_to_bytes)


def decode_from_bytelike_json_to_dict(v: bytes | str) -> dict:
    if orjson is None:
        return json.loads(v)
    return orjson.loads(v)


class JSONEncoderWithArray(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        else:
            return json.JSONEncoder.default(self, obj)


def encode_to_json(v: Any, use_bytes: bool = True) -> str | bytes:
    enc_v = json.dumps(
        v,
        ensure_ascii=False,
        allow_nan=False,
        indent=None,
        separators=(",", ":"),
        cls=JSONEncoderWithArray,
    )
    if use_bytes:
        enc_v = enc_v.encode("utf-8")  # type: ignore[assignment]
    return enc_v


def decode_json_input_or_output(input_or_output: InputOrOutput) -> list[Any]:
    packed = input_or_output.data.root
    unpacked = map(json.loads, as_list(packed))
    return list(unpacked)
