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
from typing import Any

from ..types import RequestInput
from ..errors import KServePredictiveServerError


class CodecNotFound(KServePredictiveServerError):
    def __init__(
        self,
        name: str | None = None,
        payload_type: str | None = None,
        is_input: bool = False,
        is_request: bool = False,
    ):
        msg = ""
        if name:
            msg = f"with name '{name}'"

            if payload_type:
                msg = f"{msg} and type {payload_type}"
        elif payload_type:
            msg = f"with type {payload_type}"

        field_category = ""
        if is_input:
            if is_request:
                field_category = "input request"
            else:
                field_category = "input field"
        else:
            if is_request:
                field_category = "output response"
            else:
                field_category = "output field"

        msg = f"Codec not found for {field_category} {msg}"
        super().__init__(msg)


class CodecError(KServePredictiveServerError):
    def __init__(self, msg: str):
        msg = f"There was an error encoding / decoding the payload: {msg}"
        super().__init__(msg)


class OutputNotFound(KServePredictiveServerError):
    def __init__(
        self, output_idx: int, output_type: type[Any], output_hints: list[type[Any]]
    ):
        expected_outputs = [f"'{output_hint}'" for output_hint in output_hints]
        msg = (
            f"Unexpected output value at position '{output_idx}' ({output_type}). "
            f"Expected outputs are {', '.join(expected_outputs)} outputs."
        )
        super().__init__(msg)


class InputsNotFound(KServePredictiveServerError):
    def __init__(self, inputs: list[RequestInput], input_hints: dict[str, Any]):
        input_names = [f"'{inp.name}'" for inp in inputs]
        available_inputs = [f"'{input_name}'" for input_name in input_hints.keys()]
        msg = (
            f"Input {', '.join(input_names)} was not found. "
            f"Available inputs are {', '.join(available_inputs)}."
        )
        super().__init__(msg)
