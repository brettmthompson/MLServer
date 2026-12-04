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
from fastapi import status


class KServePredictiveServerError(Exception):
    def __init__(self, msg: str, status_code: int = status.HTTP_400_BAD_REQUEST):
        super().__init__(msg)
        self.status_code = status_code


class InvalidModelURI(KServePredictiveServerError):
    def __init__(self, name: str, model_uri: str | None = None):
        msg = f"Invalid URI specified for model {name}"
        if model_uri:
            msg += f" ({model_uri})"

        super().__init__(msg, status.HTTP_422_UNPROCESSABLE_ENTITY)


class ModelNotFound(KServePredictiveServerError):
    def __init__(self, name: str, version: str | None = None):
        msg = f"Model {name} not found"
        if version is not None:
            msg = f"Model {name} with version {version} not found"

        super().__init__(msg, status.HTTP_404_NOT_FOUND)


class ModelNotReady(KServePredictiveServerError):
    def __init__(self, name: str, version: str | None = None):
        msg = f"Model {name} is not ready yet."
        if version is not None:
            msg = f"Model {name} with version {version} is not ready yet."

        super().__init__(msg, status.HTTP_400_BAD_REQUEST)


class ModelLoadError(KServePredictiveServerError):
    """Raised when model loading or validation fails (e.g. invalid artifact)."""

    cleanup_error: BaseException | None = None

    def __init__(self, msg: str):
        super().__init__(msg, status.HTTP_422_UNPROCESSABLE_ENTITY)


class ModelUnloadError(KServePredictiveServerError):
    """Raised when model unloading fails."""

    def __init__(self, msg: str):
        super().__init__(msg, status.HTTP_500_INTERNAL_SERVER_ERROR)


class ModelValidationError(KServePredictiveServerError):
    """Raised when model configuration or options are invalid (e.g. at load time)."""

    def __init__(self, msg: str):
        super().__init__(msg, status.HTTP_422_UNPROCESSABLE_ENTITY)


class InferenceError(KServePredictiveServerError):
    def __init__(self, msg: str):
        super().__init__(msg, status.HTTP_400_BAD_REQUEST)


class ModelParametersMissing(KServePredictiveServerError):
    def __init__(self, model_name: str):
        super().__init__(
            f"Parameters missing for model {model_name}", status.HTTP_400_BAD_REQUEST
        )
