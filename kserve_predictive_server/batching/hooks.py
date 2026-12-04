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
from ..model import MLModel
from .adaptive import AdaptiveBatcher
from ..logging import logger


async def load_batching(model: MLModel) -> MLModel:
    if model.settings.max_batch_size > 1 and model.settings.max_batch_time <= 0:
        logger.warning(
            "Setting max_batch_time equal to zero will result"
            " in batching having no effect, if you intend to "
            "use batching try setting it to a value > 0 for"
            " batching to take effect"
        )

    if model.settings.max_batch_size <= 1:
        return model

    if model.settings.max_batch_time <= 0:
        return model

    batcher = AdaptiveBatcher(model)
    batcher.setup()

    return model


async def unload_batching(model: MLModel) -> MLModel:
    """Clean up batching resources when unloading a model."""
    batcher = AdaptiveBatcher.get_batcher(model)
    if not batcher:
        return model

    await batcher.teardown()

    return model
