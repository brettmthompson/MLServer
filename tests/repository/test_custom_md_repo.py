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
from kserve_predictive_server.settings import Settings

from ..utils import RESTClient


async def test_custom_model_repo_by_settings(
    rest_client: RESTClient,
    settings: Settings,
):
    await rest_client.wait_until_model_ready("sum-model")

    result = await rest_client.list_models()

    assert len(result) == 1
