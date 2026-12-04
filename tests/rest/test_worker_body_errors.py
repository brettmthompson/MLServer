# Copyright 2026 The KServe Authors.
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
"""Body-read errors must retain FastAPI's response on every model path."""

from collections.abc import Callable, Generator
from gzip import compress
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from httpx import AsyncClient
import pytest

from kserve_predictive_server.handlers import DataPlane, ModelRepositoryHandlers
from kserve_predictive_server.model import MLModel
from kserve_predictive_server.parallel.model import ParallelModel
from kserve_predictive_server.rest.app import create_app

AppFactory = Callable[[bool], FastAPI]


@pytest.fixture(params=[False, True], ids=["nonparallel", "parallel"])
def body_error_app(
    request: pytest.FixtureRequest,
    data_plane: DataPlane,
    model_repository_handlers: ModelRepositoryHandlers,
    sum_model: MLModel,
) -> Generator[AppFactory, None, None]:
    model = ParallelModel(sum_model, Mock()) if request.param else sum_model
    lookup = AsyncMock(return_value=model)

    def factory(enabled: bool) -> FastAPI:
        data_plane._settings.rest_worker_json = enabled
        return create_app(data_plane._settings, data_plane, model_repository_handlers)

    with patch.object(data_plane._model_registry, "get_model", lookup):
        yield factory
    lookup.assert_not_called()


@pytest.mark.parametrize("body", [b"not gzip", compress(b"{}", mtime=0)[:-4]])
@pytest.mark.parametrize(
    "path", ["/v2/models/sum-model/infer", "/v2/models/sum-model/versions/v1.2.3/infer"]
)
async def test_malformed_gzip_preserves_status_and_json_error(
    body_error_app: AppFactory, body: bytes, path: str
):
    for enabled in (False, True):
        app = body_error_app(enabled)
        async with AsyncClient(app=app, base_url="http://test") as client:
            response = await client.post(
                path,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
            )
        assert response.status_code == 400
        assert response.headers["content-type"] == "application/json"
        assert response.json() == {"detail": "There was an error parsing the body"}
