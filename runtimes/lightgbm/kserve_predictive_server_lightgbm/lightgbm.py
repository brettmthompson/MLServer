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
import logging

import lightgbm as lgb

from kserve_predictive_server import types
from kserve_predictive_server.model import MLModel
from kserve_predictive_server.logging import logger
from kserve_predictive_server.utils import get_model_uri
from kserve_predictive_server.codecs import NumpyCodec, NumpyRequestCodec

WELLKNOWN_MODEL_FILENAMES = ["model.bst"]


class LightGBMModel(MLModel):
    """
    Implementation of the MLModel interface to load and serve `lightgbm` models.
    """

    def _configure_framework_logger(self) -> None:
        """Register a child logger with LightGBM for clear source identification."""
        level = self._kserve_predictive_server_log_level
        lgb_logger = logging.getLogger("kserve_predictive_server.lightgbm")
        lgb_logger.setLevel(level)
        lgb.register_logger(lgb_logger)
        logger.debug(
            "Configured %s framework logger to %s",
            "lightgbm",
            logging.getLevelName(level),
        )

    async def load(self) -> bool:
        model_uri = await get_model_uri(
            self._settings, wellknown_filenames=WELLKNOWN_MODEL_FILENAMES
        )

        self._model = lgb.Booster(model_file=model_uri)

        return True

    async def predict(self, payload: types.InferenceRequest) -> types.InferenceResponse:
        decoded = self.decode_request(payload, default_codec=NumpyRequestCodec)
        prediction = self._model.predict(decoded)

        return types.InferenceResponse(
            model_name=self.name,
            model_version=self.version,
            outputs=[
                NumpyCodec.encode_output(
                    name="predict", payload=prediction  # type: ignore
                )
            ],
        )
