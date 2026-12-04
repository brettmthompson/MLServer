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
from asyncio import CancelledError

from kserve_predictive_server.errors import KServePredictiveServerError, ModelNotFound
from kserve_predictive_server.parallel.errors import WorkerError


class CustomError(KServePredictiveServerError):
    def __init__(self):
        super().__init__("foo")


@pytest.mark.parametrize(
    "exc, message, status_code",
    [
        (
            CustomError(),
            "tests.parallel.test_errors.CustomError: foo",
            status.HTTP_400_BAD_REQUEST,
        ),
        (
            ModelNotFound("sum-model"),
            "kserve_predictive_server.errors.ModelNotFound: Model sum-model not found",
            status.HTTP_404_NOT_FOUND,
        ),
        (
            Exception("bar"),
            "builtins.Exception: bar",
            status.HTTP_500_INTERNAL_SERVER_ERROR,
        ),
        (
            CancelledError("bad error"),
            "asyncio.exceptions.CancelledError: bad error",
            status.HTTP_500_INTERNAL_SERVER_ERROR,
        ),
    ],
)
def test_worker_error(exc, message, status_code):
    err = WorkerError(exc)

    assert str(err) == message
    assert err.status_code == status_code
