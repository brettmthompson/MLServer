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
from kserve_predictive_server.handlers.custom import (
    _CustomHandlerAttr,
    CustomHandler,
    get_custom_handlers,
)

from ..fixtures import SumModel


def test_custom_handler(sum_model: SumModel, custom_handler: CustomHandler):
    assert hasattr(sum_model.my_payload, _CustomHandlerAttr)
    assert getattr(sum_model.my_payload, _CustomHandlerAttr) == custom_handler


def test_get_custom_handlers(sum_model: SumModel, custom_handler: CustomHandler):
    handlers = get_custom_handlers(sum_model)

    # NOTE: The first handler is the "test" handler used to test large response
    # payloads (e.g. to validate compression is working as expected)
    assert len(handlers) == 2
    assert handlers[1] == (custom_handler, sum_model.my_payload)
