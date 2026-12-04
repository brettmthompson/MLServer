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
import builtins

from kserve_predictive_server.repository.repository import ModelRepository
from kserve_predictive_server.settings import ModelSettings
from kserve_predictive_server.errors import ModelNotFound


class DummyModelRepository(ModelRepository):
    def __init__(self, root: str, files: builtins.list[str]) -> None:
        self._model_settings = []

        if files:
            model_settings_files = files
            for model_settings_file in model_settings_files:
                model_settings_path = model_settings_file
                model_settings = ModelSettings.parse_file(model_settings_path)
                self._model_settings.append(model_settings)

    async def list(self) -> builtins.list[ModelSettings]:
        return self._model_settings

    async def find(self, name: str) -> builtins.list[ModelSettings]:
        all_settings = await self.list()
        result: builtins.list[ModelSettings] = []
        for model_settings in all_settings:
            if model_settings.name == name:
                result.append(model_settings)

        if len(result) == 0:
            raise ModelNotFound(name)

        return result
