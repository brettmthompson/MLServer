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
import grpc

from collections.abc import Callable
from fastapi import status

from grpc import ServicerContext

from .logging import logger
from ..errors import KServePredictiveServerError


STATUS_CODE_MAPPING = {
    status.HTTP_400_BAD_REQUEST: grpc.StatusCode.INVALID_ARGUMENT,
    status.HTTP_404_NOT_FOUND: grpc.StatusCode.NOT_FOUND,
    status.HTTP_422_UNPROCESSABLE_ENTITY: grpc.StatusCode.FAILED_PRECONDITION,
    status.HTTP_500_INTERNAL_SERVER_ERROR: grpc.StatusCode.INTERNAL,
}


def to_headers(context: ServicerContext) -> dict[str, str]:
    metadata = context.invocation_metadata()
    if hasattr(context, "trailing_metadata"):
        # NOTE: Older versions of `grpcio` (e.g. `grpcio==1.34.0`) don't expose
        # access to the trailing metadata on the service side
        metadata += context.trailing_metadata()
    headers = {}
    for metadatum in metadata:
        headers[metadatum.key] = metadatum.value

    return headers


def to_metadata(headers: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple((key.lower(), value) for key, value in headers.items())


def _grpc_status_code(err: KServePredictiveServerError):
    return STATUS_CODE_MAPPING.get(err.status_code, grpc.StatusCode.UNKNOWN)


def handle_kserve_predictive_server_error(f: Callable):
    async def _inner(self, request, context):
        try:
            return await f(self, request, context)
        except KServePredictiveServerError as err:
            logger.exception(err)
            await context.abort(code=_grpc_status_code(err), details=str(err))
        except Exception as err:
            logger.exception(err)
            await context.abort(code=grpc.StatusCode.INTERNAL, details=str(err))

    return _inner


def handle_kserve_predictive_server_stream_error(f: Callable):
    async def _inner(self, request_stream, context):
        try:
            async for response in f(self, request_stream, context):
                yield response
        except KServePredictiveServerError as err:
            logger.exception(err)
            await context.abort(code=_grpc_status_code(err), details=str(err))
        except Exception as err:
            logger.exception(err)
            await context.abort(code=grpc.StatusCode.INTERNAL, details=str(err))

    return _inner
