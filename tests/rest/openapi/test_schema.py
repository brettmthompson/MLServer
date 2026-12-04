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

from kserve_predictive_server.rest.openapi.schema import (
    get_openapi_schema,
    get_model_schema,
    MODEL_VERSION_PARAMETER,
)


def test_get_openapi_schema():
    openapi_schema = get_openapi_schema()

    assert isinstance(openapi_schema, dict)
    assert "openapi" in openapi_schema


@pytest.mark.parametrize(
    "model_name, model_version",
    [
        ("sum-model", "v1.2.3"),
        ("sum-model", None),
    ],
)
def test_get_model_schema(model_name: str, model_version: str | None):
    model_schema = get_model_schema(model_name, model_version)

    paths = model_schema["paths"]
    model_endpoint = f"/v2/models/{model_name}"
    if model_version:
        assert model_endpoint not in model_schema["paths"]
        assert f"{model_endpoint}/versions/{model_version}" in paths
    else:
        assert model_endpoint in model_schema["paths"]
        assert f"{model_endpoint}/versions/{{{MODEL_VERSION_PARAMETER}}}" in paths
