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

from fastapi import status
from kserve_predictive_server.rest.utils import to_status_code


@pytest.mark.parametrize(
    "flag,expected", [(True, status.HTTP_200_OK), (False, status.HTTP_400_BAD_REQUEST)]
)
def test_to_status_code(flag: bool, expected: int):
    status_code = to_status_code(flag)
    assert status_code == expected
