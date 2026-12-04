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

from collections.abc import AsyncGenerator
from fastapi import FastAPI
from httpx import AsyncClient

from kserve_predictive_server.handlers import DataPlane, ModelRepositoryHandlers
from kserve_predictive_server.model import MLModel
from kserve_predictive_server.parallel import InferencePoolRegistry
from kserve_predictive_server.batching import load_batching, unload_batching
from kserve_predictive_server.rest import RESTServer
from kserve_predictive_server.registry import MultiModelRegistry
from kserve_predictive_server import Settings, ModelSettings
from prometheus_client.registry import CollectorRegistry


@pytest.fixture
async def model_registry(
    sum_model_settings: ModelSettings, inference_pool_registry: InferencePoolRegistry
) -> AsyncGenerator[MultiModelRegistry, None]:
    model_registry = MultiModelRegistry(
        on_model_load=[
            inference_pool_registry.load_model,
            load_batching,
        ],
        on_model_unload=[
            unload_batching,
            inference_pool_registry.unload_model,
        ],
        model_initialiser=inference_pool_registry.model_initialiser,
    )

    model_name = sum_model_settings.name
    await model_registry.load(sum_model_settings)

    yield model_registry

    try:
        # It could be that the model is not present anymore
        await model_registry.unload(model_name)
    except Exception:
        pass


@pytest.fixture
async def rest_server(
    settings: Settings,
    data_plane: DataPlane,
    model_repository_handlers: ModelRepositoryHandlers,
    sum_model: MLModel,
    prometheus_registry: CollectorRegistry,
) -> AsyncGenerator[RESTServer, None]:
    server = RESTServer(
        settings,
        data_plane=data_plane,
        model_repository_handlers=model_repository_handlers,
    )

    sum_model = await server.add_custom_handlers(sum_model)

    yield server

    await server.delete_custom_handlers(sum_model)


@pytest.fixture
def rest_app(rest_server: RESTServer) -> FastAPI:
    return rest_server._app


@pytest.fixture
async def rest_client(rest_app: FastAPI) -> AsyncGenerator[AsyncClient, None]:
    async with AsyncClient(app=rest_app, base_url="http://test") as ac:
        yield ac
