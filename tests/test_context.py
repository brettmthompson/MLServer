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

from kserve_predictive_server.settings import ModelSettings, ModelParameters
from kserve_predictive_server.context import (
    model_context,
    model_name_var,
    model_version_var,
)
from .fixtures import SumModel


@pytest.mark.parametrize(
    "name, version, expected_version",
    [
        (
            "foo",
            "v1.0",
            "v1.0",
        ),
        (
            "foo",
            "",
            "",
        ),
        ("foo", None, ""),
    ],
)
def test_model_context(name: str, version: str | None, expected_version: str):
    model_settings = ModelSettings(
        name=name, implementation=SumModel, parameters=ModelParameters(version=version)
    )

    with pytest.raises(LookupError):
        _ = model_name_var.get()

    with pytest.raises(LookupError):
        _ = model_version_var.get()

    with model_context(model_settings):
        var_name = model_name_var.get()
        var_version = model_version_var.get()
        assert var_name == name
        assert var_version == expected_version

    with pytest.raises(LookupError):
        _ = model_name_var.get()

    with pytest.raises(LookupError):
        _ = model_version_var.get()
