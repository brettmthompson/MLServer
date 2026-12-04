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
from fastapi import Request
from pydantic import BaseModel

from .responses import Response
from ..errors import KServePredictiveServerError


class APIErrorResponse(BaseModel):
    error: str | None = None


async def handle_kserve_predictive_server_error(
    request: Request, exc: KServePredictiveServerError
) -> Response:
    err_res = APIErrorResponse(error=str(exc))
    return Response(status_code=exc.status_code, content=err_res.model_dump())


_EXCEPTION_HANDLERS = {
    KServePredictiveServerError: handle_kserve_predictive_server_error
}
