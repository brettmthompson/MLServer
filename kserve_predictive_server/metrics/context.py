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
from prometheus_client import Histogram

from .registry import REGISTRY
from .errors import InvalidModelContext
from ..context import model_name_var, model_version_var

MODEL_NAME_LABEL = "model_name"
MODEL_VERSION_LABEL = "model_version"


def register(name: str, description: str) -> Histogram:
    """
    Registers a new metric with its description.
    If the metric already exists, it will just return the existing one.
    """
    if name in REGISTRY:
        # TODO: Check if metric is a Histogram?
        return REGISTRY[name]  # type: ignore

    # TODO: How to enable multiple metric types?
    return Histogram(
        name,
        description,
        labelnames=[MODEL_NAME_LABEL, MODEL_VERSION_LABEL],
        registry=REGISTRY,
    )


def _get_labels_from_context() -> dict:
    try:
        model_name = model_name_var.get()
        model_version = model_version_var.get()
        return {
            MODEL_NAME_LABEL: model_name,
            MODEL_VERSION_LABEL: model_version,
        }
    except LookupError:
        raise InvalidModelContext()


def log(**metrics):
    """
    Logs a new set of metric values.
    Each kwarg of this method will be treated as a separate metric / value
    pair.
    If any of the metrics does not exist, a new one will be created with a
    default description.
    """
    labels = _get_labels_from_context()
    for metric_name, metric_value in metrics.items():
        metric = register(metric_name, "TODO: Default description?")
        with_labels = metric.labels(**labels)
        with_labels.observe(metric_value, labels)
