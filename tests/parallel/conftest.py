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
import asyncio
import pytest

from collections.abc import AsyncGenerator
from multiprocessing import Queue

from kserve_predictive_server.settings import Settings, ModelSettings, ModelParameters
from kserve_predictive_server.types import InferenceRequest
from kserve_predictive_server.utils import generate_uuid
from kserve_predictive_server.model import MLModel
from kserve_predictive_server.env import Environment
from kserve_predictive_server.parallel.dispatcher import Dispatcher
from kserve_predictive_server.parallel.model import ModelMethods
from kserve_predictive_server.parallel.pool import InferencePool
from kserve_predictive_server.parallel.worker import Worker
from kserve_predictive_server.parallel.utils import (
    configure_inference_pool,
    cancel_task,
)
from kserve_predictive_server.parallel.messages import (
    ModelUpdateMessage,
    ModelUpdateType,
    ModelRequestMessage,
)

from ..fixtures import ErrorModel, EnvModel


@pytest.fixture
async def inference_pool(settings: Settings) -> AsyncGenerator[InferencePool, None]:
    pool = InferencePool(settings)
    await pool.start()
    yield pool

    await pool.close()


@pytest.fixture
async def dispatcher(inference_pool) -> Dispatcher:
    return inference_pool._dispatcher


@pytest.fixture
async def error_model(
    inference_pool: InferencePool, error_model: MLModel
) -> AsyncGenerator[MLModel, None]:
    model = await inference_pool.load_model(error_model)

    yield model

    await inference_pool.unload_model(error_model)


@pytest.fixture
async def load_error_model() -> AsyncGenerator[MLModel, None]:
    error_model_settings = ModelSettings(
        name="foo",
        implementation=ErrorModel,
        parameters=ModelParameters(load_error=True),
    )
    error_model = ErrorModel(error_model_settings)

    yield error_model


@pytest.fixture
def settings(settings: Settings, tmp_path: str) -> Settings:
    settings.parallel_workers = 2
    settings.environments_dir = str(tmp_path)

    configure_inference_pool(settings)
    return settings


@pytest.fixture
async def responses(  # type: ignore[type-arg]
    settings: Settings,
) -> AsyncGenerator[Queue, None]:
    # NOTE: This fixture depends on settings to ensure the multiprocessing
    # context has been set ahead of time to `spawn` (handled in the
    # configure_inference_pool method)
    q: Queue = Queue()  # type: ignore[type-arg]
    yield q

    q.close()
    q.join_thread()


@pytest.fixture
async def worker(
    settings: Settings,
    event_loop: asyncio.AbstractEventLoop,
    responses: Queue,  # type: ignore[type-arg]
    load_message: ModelUpdateMessage,
) -> AsyncGenerator[Worker, None]:
    worker = Worker(settings, responses)
    worker._prepare_queues()

    # Simulate the worker running on a different process, but keep it to a
    # thread to simplify debugging.
    # Note that we call `worker.coro_run` instead of `worker.run` to avoid also
    # triggering the other set up methods of `worker.run`.
    worker_task = event_loop.run_in_executor(
        None, lambda: asyncio.run(worker.coro_run())
    )

    # Send an update and wait for its response (although we ignore it)
    worker.send_update(load_message)
    responses.get()

    yield worker

    try:
        await worker.stop()
    finally:
        await cancel_task(worker_task)  # type: ignore[arg-type]


@pytest.fixture
def load_message(sum_model_settings: ModelSettings) -> ModelUpdateMessage:
    return ModelUpdateMessage(
        update_type=ModelUpdateType.Load, model_settings=sum_model_settings
    )


@pytest.fixture
def unload_message(sum_model_settings: ModelSettings) -> ModelUpdateMessage:
    return ModelUpdateMessage(
        update_type=ModelUpdateType.Unload, model_settings=sum_model_settings
    )


@pytest.fixture
def inference_request_message(
    sum_model_settings: ModelSettings, inference_request: InferenceRequest
) -> ModelRequestMessage:
    assert sum_model_settings.parameters is not None
    return ModelRequestMessage(
        id=generate_uuid(),
        model_name=sum_model_settings.name,
        model_version=sum_model_settings.parameters.version,
        method_name=ModelMethods.Predict.value,
        method_args=[inference_request],
    )


@pytest.fixture
def metadata_request_message(sum_model_settings: ModelSettings) -> ModelRequestMessage:
    assert sum_model_settings.parameters is not None
    return ModelRequestMessage(
        id=generate_uuid(),
        model_name=sum_model_settings.name,
        model_version=sum_model_settings.parameters.version,
        method_name=ModelMethods.Metadata.value,
    )


@pytest.fixture
def custom_request_message(sum_model_settings: ModelSettings) -> ModelRequestMessage:
    assert sum_model_settings.parameters is not None
    return ModelRequestMessage(
        id=generate_uuid(),
        model_name=sum_model_settings.name,
        model_version=sum_model_settings.parameters.version,
        # From `SumModel` class in tests/fixtures.py
        method_name="my_payload",
        method_kwargs={"payload": [1, 2, 3]},
    )


@pytest.fixture
def env_model_settings(development_mode, env_tarball: str) -> ModelSettings:
    """Model settings with environment_tarball (requires DEVELOPMENT mode)."""
    return ModelSettings(
        name="env-model",
        implementation=EnvModel,
        parameters=ModelParameters(environment_tarball=env_tarball),
    )


@pytest.fixture
def existing_env_model_settings(
    development_mode, env_tarball: str, tmp_path
) -> ModelSettings:
    """Model settings with environment_path (requires DEVELOPMENT mode)."""
    from kserve_predictive_server.env import _extract_env

    env_path = str(tmp_path)
    _extract_env(env_tarball, env_path)

    return ModelSettings(
        name="exising_env_model",
        implementation=EnvModel,
        parameters=ModelParameters(environment_path=env_path),
    )


@pytest.fixture
async def worker_with_env(
    settings: Settings,
    responses: Queue,
    env: Environment,
    env_model_settings: ModelSettings,
):
    # NOTE: This fixture will start an actual worker running on a separate
    # process.
    worker = Worker(settings, responses, env, [], [])
    with env:
        worker.start()

    load_message = ModelUpdateMessage(
        update_type=ModelUpdateType.Load, model_settings=env_model_settings
    )
    worker.send_update(load_message)
    responses.get()

    yield worker

    try:
        await worker.stop()
        worker.join(settings.parallel_workers_timeout)
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
