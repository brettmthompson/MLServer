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
from asyncio import CancelledError

from fastapi import status

from ..model import MLModel
from ..errors import KServePredictiveServerError


class EnvironmentNotFound(KServePredictiveServerError):
    def __init__(self, model: MLModel, env_hash: str):
        msg = (
            f"Environment with hash '{env_hash}' was not found for model '{model.name}'"
        )

        if model.version:
            msg += f" with version '{model.version}'"

        super().__init__(msg, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)


class WorkerStop(KServePredictiveServerError):
    def __init__(self, exit_code: int):
        msg = f"Worker process stopped unexpectedly with exit code {exit_code}."
        super().__init__(msg, status.HTTP_500_INTERNAL_SERVER_ERROR)


class NoWorkersAvailable(KServePredictiveServerError):
    def __init__(self):
        msg = "No workers are currently available to handle requests."
        super().__init__(msg, status.HTTP_503_SERVICE_UNAVAILABLE)


class InferencePoolUnavailable(KServePredictiveServerError):
    """Raised when an inference pool or pool registry is shutting down."""

    def __init__(self, pool_name: str | None = None):
        if pool_name is None:
            msg = "All inference pools are shutting down"
        else:
            msg = f"The {pool_name} is shutting down"

        super().__init__(msg, status.HTTP_503_SERVICE_UNAVAILABLE)


class WorkerError(KServePredictiveServerError):
    """
    Class used to wrap exceptions raised from the workers.

    All stacktrace details will be hidden, and the original class won't be
    returned. This prevents callers from depending on worker-side exception
    classes.
    """

    def __init__(
        self,
        exc: BaseException,
        *,
        deadline_expired: bool = False,
        settlement_pending: bool = False,
    ):
        # The parent receives this wrapper across IPC, without the original type.
        self._interrupted = isinstance(exc, CancelledError) or deadline_expired
        self._settlement_pending = settlement_pending
        msg = str(exc)
        if isinstance(exc, BaseException):
            exc_class = exc.__class__
            import_path = f"{exc_class.__module__}.{exc_class.__name__}"
            msg = f"{import_path}: {exc}"

        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        if isinstance(exc, KServePredictiveServerError):
            status_code = exc.status_code

        super().__init__(msg, status_code)
