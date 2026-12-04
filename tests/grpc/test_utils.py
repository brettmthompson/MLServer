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

from kserve_predictive_server.grpc.utils import to_metadata


@pytest.mark.parametrize(
    "headers, expected",
    [
        ({"foo": "bar"}, (("foo", "bar"),)),
        ({"foo": "bar", "foo2": "bar2"}, (("foo", "bar"), ("foo2", "bar2"))),
        ({"foo": "bar", "X-Foo": "bar2"}, (("foo", "bar"), ("x-foo", "bar2"))),
    ],
)
def test_to_metadata(headers: dict[str, str], expected: tuple[tuple[str, str], ...]):
    metadata = to_metadata(headers)

    assert metadata == expected
