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
import asyncio
import multiprocessing

from asyncio import Task
from multiprocessing import Queue

from ..settings import Settings

from .logging import logger

END_OF_QUEUE = None


def configure_inference_pool(settings: Settings):
    if not settings.parallel_workers:
        return

    # Set MP method
    try:
        # force set to True to override the "fork" setting used in pytest
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        # TODO: Log warning saying that mp start method couldn't be set
        method = multiprocessing.get_start_method()
        logger.exception(
            "Failed to set multiprocessing's start method. "
            f"Current method is '{method}'"
        )


async def terminate_queue(queue: Queue):
    try:
        # Send sentinel value to terminate queue
        queue.put(END_OF_QUEUE)
    except (ValueError, AssertionError):
        # Most likely, queue is already closed
        return


async def cancel_task(task: Task):
    try:
        task.cancel()
        await task
    except asyncio.CancelledError:
        pass
