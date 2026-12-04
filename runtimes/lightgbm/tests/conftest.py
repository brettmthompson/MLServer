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
import os
import asyncio
import numpy as np
import lightgbm as lgb

from kserve_predictive_server.settings import ModelSettings, ModelParameters
from kserve_predictive_server.types import InferenceRequest
from kserve_predictive_server.utils import install_uvloop_event_loop

from kserve_predictive_server_lightgbm import LightGBMModel

TESTS_PATH = os.path.dirname(__file__)
TESTDATA_PATH = os.path.join(TESTS_PATH, "testdata")


@pytest.fixture
def event_loop():
    # By default use uvloop for tests
    install_uvloop_event_loop()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No event loop running yet, create a new one
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    yield loop
    loop.close()


@pytest.fixture
def model_uri(tmp_path) -> str:
    n = 4
    d = 3

    train = lgb.Dataset(data=np.random.rand(n, d), label=np.random.rand(n))
    print(train)
    bst = lgb.train(params={}, train_set=train)

    model_uri = os.path.join(tmp_path, "lightgbm-model.bst")
    bst.save_model(model_uri)

    return model_uri


@pytest.fixture
def model_settings(model_uri: str) -> ModelSettings:
    return ModelSettings(
        name="lightgbm-model",
        implementation=LightGBMModel,
        parameters=ModelParameters(uri=model_uri, version="v1.2.3"),
    )


@pytest.fixture
async def model(model_settings: ModelSettings) -> LightGBMModel:
    model = LightGBMModel(model_settings)
    model.ready = await model.load()

    return model


@pytest.fixture
def inference_request() -> InferenceRequest:
    payload_path = os.path.join(TESTDATA_PATH, "inference-request.json")
    return InferenceRequest.parse_file(payload_path)
