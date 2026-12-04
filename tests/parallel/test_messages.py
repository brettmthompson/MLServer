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
import json

from kserve_predictive_server.settings import ModelSettings
from kserve_predictive_server.parallel.messages import (
    ModelUpdateMessage,
    ModelUpdateType,
)

from ..fixtures import SumModel

# Used to fill in all the default values
_dummy_model_settings = ModelSettings(name="foo", implementation=SumModel).model_dump(
    by_alias=True
)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (
            {
                "id": "foo",
                "update_type": ModelUpdateType.Load,
                "model_settings": ModelSettings(name="foo", implementation=SumModel),
            },
            ModelUpdateMessage(
                id="foo",
                update_type=ModelUpdateType.Load,
                serialised_model_settings=json.dumps(
                    {
                        **_dummy_model_settings,
                        **{
                            "name": "foo",
                            "implementation": "tests.fixtures.SumModel",
                        },
                    }
                ),
            ),
        ),
        (
            {
                "id": "foo",
                "update_type": ModelUpdateType.Load,
                "serialised_model_settings": (
                    '{"name":"foo","implementation":"tests.fixtures.SumModel"}'
                ),
            },
            ModelUpdateMessage(
                id="foo",
                update_type=ModelUpdateType.Load,
                serialised_model_settings=(
                    '{"name":"foo","implementation":"tests.fixtures.SumModel"}'
                ),
            ),
        ),
    ],
)
def test_model_update_message(kwargs: dict, expected: ModelUpdateMessage):
    model_update_message = ModelUpdateMessage(**kwargs)
    assert model_update_message == expected


@pytest.mark.parametrize(
    "model_update_message, expected",
    [
        (
            ModelUpdateMessage(
                update_type=ModelUpdateType.Load,
                model_settings=ModelSettings(name="foo", implementation=SumModel),
            ),
            ModelSettings(name="foo", implementation=SumModel),
        ),
        (
            ModelUpdateMessage(
                update_type=ModelUpdateType.Load,
                serialised_model_settings=(
                    '{"name":"foo","implementation":"tests.fixtures.SumModel"}'
                ),
            ),
            ModelSettings(name="foo", implementation=SumModel),
        ),
    ],
)
def test_model_settings(
    model_update_message: ModelUpdateMessage, expected: ModelSettings
):
    model_settings = model_update_message.model_settings
    import_path = model_settings.implementation_
    expected_path = expected.implementation_
    assert import_path == expected_path

    assert model_settings.name == expected.name
