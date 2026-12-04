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
import xgboost as xgb

from kserve_predictive_server.settings import ModelSettings, ModelParameters
from kserve_predictive_server.types import InferenceRequest
from kserve_predictive_server.utils import install_uvloop_event_loop

from kserve_predictive_server_xgboost import XGBoostModel
from kserve_predictive_server_xgboost.xgboost import WELLKNOWN_MODEL_FILENAMES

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


@pytest.fixture(params=WELLKNOWN_MODEL_FILENAMES)
def model_uri(request, tmp_path) -> str:
    n = 4
    d = 3

    dtrain = xgb.DMatrix(data=np.random.rand(n, d), label=np.random.rand(n))
    bst = xgb.train(params={}, dtrain=dtrain)

    _, ext = os.path.splitext(request.param)
    model_uri = os.path.join(tmp_path, f"xgboost-model{ext}")
    bst.save_model(model_uri)

    return model_uri


@pytest.fixture
def classifier_uri(tmp_path) -> str:
    n = 5
    d = 3
    c = 5

    X_train = np.random.rand(n, d)
    y_train = [label for label in range(0, c)]
    clf = xgb.XGBClassifier(
        num_class=c, use_label_encoder=False, objective="multi:softprob"
    )
    clf.fit(X_train, y_train, eval_set=[(X_train, y_train)])

    model_uri = os.path.join(tmp_path, "xgboost-model.json")
    clf.save_model(model_uri)

    return model_uri


@pytest.fixture
def model_settings(model_uri: str) -> ModelSettings:
    return ModelSettings(
        name="xgboost-model",
        implementation=XGBoostModel,
        parameters=ModelParameters(uri=model_uri, version="v1.2.3"),
    )


@pytest.fixture
async def model(model_settings: ModelSettings) -> XGBoostModel:
    model = XGBoostModel(model_settings)
    model.ready = await model.load()

    return model


@pytest.fixture
async def classifier(classifier_uri: str) -> XGBoostModel:
    model_settings = ModelSettings(
        name="xgboost-model",
        implementation=XGBoostModel,
        parameters=ModelParameters(uri=classifier_uri, version="v1.2.3"),
    )
    model = XGBoostModel(model_settings)
    model.ready = await model.load()

    return model


@pytest.fixture
def inference_request() -> InferenceRequest:
    payload_path = os.path.join(TESTDATA_PATH, "inference-request.json")
    return InferenceRequest.parse_file(payload_path)
