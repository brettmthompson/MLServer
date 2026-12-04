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

from ..errors import KServePredictiveServerError


class InvalidModelContext(KServePredictiveServerError):
    def __init__(self):
        msg = (
            "Contextual method (e.g. "
            "kserve_predictive_server.log() or "
            "kserve_predictive_server.register())"
            " was called outside of a model context. "
        )
        super().__init__(msg, status.HTTP_500_INTERNAL_SERVER_ERROR)


class MetricNotFound(KServePredictiveServerError):
    def __init__(self, metric_name: str, collector=None):
        msg = f"No metric found with name '{metric_name}'"
        if collector:
            msg = (
                f"Invalid metric found with name '{metric_name}'."
                f" Object is of type '{type(collector)}' instead of"
                " 'MetricWrapperBase'."
            )

        # NOTE: Most likely, this is an issue with the inference runtime's
        # code, therefore it makes sense to raise an internal `500` error (i.e.
        # instead of `404` - common for not found errors).
        super().__init__(msg, status.HTTP_500_INTERNAL_SERVER_ERROR)
