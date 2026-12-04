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
import inspect

from typing import Any
from collections.abc import Callable
from pydantic import BaseModel

from ..model import MLModel

_CustomHandlerAttr = "__custom_handler__"
_HandlerMethod = Callable[..., Any]


class CustomHandler(BaseModel):
    rest_path: str
    rest_method: str = "POST"


def custom_handler(rest_path: str, rest_method: str = "POST"):
    def _wraps(f):
        handler = CustomHandler(rest_path=rest_path, rest_method=rest_method)
        register_custom_handler(handler, f)
        return f

    return _wraps


def register_custom_handler(handler: CustomHandler, method: _HandlerMethod):
    setattr(method, _CustomHandlerAttr, handler)


def get_custom_handlers(model: MLModel) -> list[tuple[CustomHandler, _HandlerMethod]]:
    handlers = []
    members = inspect.getmembers(model)

    for _, member in members:
        if not hasattr(member, _CustomHandlerAttr):
            continue

        custom_handler = getattr(member, _CustomHandlerAttr)
        handlers.append((custom_handler, member))

    return handlers
