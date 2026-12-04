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


from kserve_predictive_server.types import InferenceRequest
from kserve_predictive_server.batching.shape import Shape


@pytest.fixture
def shape(inference_request: InferenceRequest) -> Shape:
    shape = inference_request.inputs[0].shape
    return Shape(shape)


def test_to_list(shape: Shape):
    shape_list = shape.to_list()
    assert shape_list == shape._shape

    shape_list[0] = 23
    assert shape_list != shape._shape


def test_batch_axis(shape: Shape):
    assert shape.batch_axis == 0


def test_batch_size(shape: Shape):
    assert shape.batch_size == 1

    shape.batch_size = 12
    assert shape.batch_size == 12
    assert shape.to_list() == [12, 3]


@pytest.mark.parametrize(
    "shape, expected",
    [
        (Shape([5, 2, 3]), 6),
        (Shape([5, 4]), 4),
        (Shape([5, 2, 3, 4]), 24),
    ],
)
def test_elem_size(shape: Shape, expected: int):
    assert shape.elem_size == expected
