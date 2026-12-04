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
import pydantic
from pydantic import ConfigDict


class BaseModel(pydantic.BaseModel):
    """
    Override Pydantic's BaseModel class to ensure all payloads exclude unset
    fields by default.

    From:
        https://github.com/pydantic/pydantic/issues/1387#issuecomment-612901525
    """

    model_config = ConfigDict(
        protected_namespaces=(),
        use_enum_values=True,
    )

    def model_dump(self, exclude_unset=True, exclude_none=True, **kwargs):
        return super().model_dump(
            exclude_unset=exclude_unset, exclude_none=exclude_none, **kwargs
        )

    def model_dump_json(self, exclude_unset=True, exclude_none=True, **kwargs):
        return super().model_dump_json(
            exclude_unset=exclude_unset, exclude_none=exclude_none, **kwargs
        )
