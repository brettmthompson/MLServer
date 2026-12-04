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

from ..settings import ModelParameters, ModelSettings
from ..logging import logger


def load_model_settings(model_settings_path: str) -> ModelSettings:
    model_settings = ModelSettings.parse_file(model_settings_path)

    # Raise warning if name is different than folder's name
    model_settings_folder = os.path.dirname(os.path.abspath(model_settings_path))
    folder_name = os.path.basename(model_settings_folder)
    if not _folder_matches(folder_name, model_settings):
        logger.warning(
            f"Model name '{model_settings.name}' is different than "
            f"model's folder name '{folder_name}'."
        )

    if not model_settings.parameters:
        model_settings.parameters = ModelParameters()

    if not model_settings.parameters.uri:
        # If not specified, default to its own folder
        default_model_uri = model_settings_folder
        model_settings.parameters.uri = default_model_uri

    return model_settings


def _folder_matches(folder_name: str, model_settings: ModelSettings) -> bool:
    if model_settings.name == folder_name:
        return True

    # To be compatible with Triton, check whether the folder name matches
    # with the model's version
    if model_settings.parameters and model_settings.parameters.version:
        model_version = model_settings.parameters.version
        if model_version == folder_name:
            return True

    return False
