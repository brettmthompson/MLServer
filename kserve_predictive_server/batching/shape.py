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
from functools import reduce
from operator import mul
from typing_extensions import Self


class Shape:
    """
    Helper class to manipulate shapes.
    """

    def __init__(self, shape: list[int]):
        self._shape = shape.copy()

    def to_list(self) -> list[int]:
        return self._shape.copy()

    def copy(self) -> Self:
        return self.__class__(self.to_list())

    @property
    def batch_axis(self) -> int:
        return 0

    @property
    def batch_size(self) -> int:
        return self._shape[self.batch_axis]

    @batch_size.setter
    def batch_size(self, new_size: int) -> int:
        self._shape.pop(self.batch_axis)
        self._shape.insert(self.batch_axis, new_size)

        return new_size

    @property
    def elem_size(self) -> int:
        shape_without_batch = self._shape.copy()
        shape_without_batch.pop(self.batch_axis)
        return reduce(mul, shape_without_batch, 1)
