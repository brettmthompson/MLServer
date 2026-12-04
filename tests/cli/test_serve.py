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
import os
import sys

from kserve_predictive_server.cli.serve import DEFAULT_SETTINGS_FILENAME, load_settings
from kserve_predictive_server.settings import Settings, ModelSettings


async def _load_settings_without_sys_path_mutation(model_folder: str):
    original_sys_path_obj = sys.path
    original_sys_path_entries = original_sys_path_obj[:]
    observed_sys_path_obj = original_sys_path_obj
    observed_sys_path_entries = original_sys_path_entries
    try:
        result = await load_settings(model_folder)
    finally:
        observed_sys_path_obj = sys.path
        observed_sys_path_entries = sys.path[:]
        sys.path = original_sys_path_obj
        original_sys_path_obj[:] = original_sys_path_entries
    assert observed_sys_path_obj is original_sys_path_obj
    assert observed_sys_path_entries == original_sys_path_entries
    return result


async def test_load_models(sum_model_settings: ModelSettings, model_folder: str):
    _, models_settings = await _load_settings_without_sys_path_mutation(model_folder)

    assert len(models_settings) == 1

    model_settings = models_settings[0]
    parameters = models_settings[0].parameters
    assert model_settings.name == sum_model_settings.name
    assert parameters is not None
    assert sum_model_settings.parameters is not None
    assert parameters.version == sum_model_settings.parameters.version


async def test_disable_load_models(settings: Settings, model_folder: str):
    settings.load_models_at_startup = False

    settings_path = os.path.join(model_folder, DEFAULT_SETTINGS_FILENAME)
    with open(settings_path, "w") as settings_file:
        settings_file.write(settings.model_dump_json())

    _, models_settings = await _load_settings_without_sys_path_mutation(model_folder)

    assert len(models_settings) == 0
