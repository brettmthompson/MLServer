<!--
Copyright Seldon Technologies Ltd.
Copyright 2026 The KServe Authors.

Modified from MLServer by The KServe Authors in 2026.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Metrics

Out-of-the-box, KServe Predictive Server exposes a set of metrics that help you monitor your
machine learning workloads in production.
These include standard metrics like number of requests and latency.

On top of these, you can also register and track your own [custom
metrics](#custom-metrics) as part of your [custom inference
runtimes](./custom).

## Default Metrics

KServe Predictive Server exposes metrics for inference outcomes, cleanup failures,
[adaptive batching](./adaptive-batching), and requests awaiting
[worker responses](./parallel-inference).

| Metric Name                     | Description                                                         |
| ------------------------------- | ------------------------------------------------------------------- |
| `model_infer_request_success`   | Number of successful inference requests.                            |
| `model_infer_request_failure`   | Number of failed inference requests.                                |
| `model_cleanup_failures_total`  | Number of failed model cleanup operations.                          |
| `pool_cleanup_failures_total`   | Number of failed inference pool cleanup operations.                 |
| `batch_request_queue`           | Queue size for the [adaptive batching](./adaptive-batching) queue.  |
| `parallel_request_queue`        | Histogram of callers waiting for [worker](./parallel-inference) responses when a message is scheduled, including model updates. |

### REST Server Metrics

On top of the default set of metrics, KServe Predictive Server's REST server will also expose a
set of metrics specific to REST.

```{note}
The prefix for the REST-specific metrics will be dependent on the
`metrics_rest_server_prefix` flag from the [KServe Predictive Server settings](#settings).
```

| Metric Name                               | Description                                                    |
| ----------------------------------------- | -------------------------------------------------------------- |
| `[rest_server]_requests`                  | Number of REST requests, labelled by endpoint and status code. |
| `[rest_server]_requests_duration_seconds` | Latency of REST requests.                                      |
| `[rest_server]_requests_in_progress`      | Number of in-flight REST requests.                             |

### gRPC Server Metrics

On top of the default set of metrics, KServe Predictive Server's gRPC server will also expose a
set of metrics specific to gRPC.

| Metric Name           | Description                                                |
| --------------------- | ---------------------------------------------------------- |
| `grpc_server_handled` | Number of gRPC requests, labelled by gRPC code and method. |
| `grpc_server_started` | Number of in-flight gRPC requests.                         |

## Custom Metrics

KServe Predictive Server allows you to register custom metrics within your custom inference
runtimes.
This can be done through the `kserve_predictive_server.register()` and `kserve_predictive_server.log()`
methods.

- {func}`kserve_predictive_server.register`: Register a new metric.
- {func}`kserve_predictive_server.log`:
  Log a new set of metric / value pairs.
  If there's any unregistered metric, it will get registered on-the-fly.

```{note}
Under the hood, metrics logged through the {func}`kserve_predictive_server.log` method will get
exposed to Prometheus as a Histogram.
```

Custom metrics will generally be registered in the {func}`load()
<kserve_predictive_server.MLModel.load>` method and then used in the {func}`predict()
<kserve_predictive_server.MLModel.predict>` method of your [custom runtime](./custom).

```{code-block} python
---
emphasize-lines: 1, 8, 12
---
import kserve_predictive_server

from kserve_predictive_server.types import InferenceRequest, InferenceResponse

class MyCustomRuntime(kserve_predictive_server.MLModel):
  async def load(self) -> bool:
    self._model = load_my_custom_model()
    kserve_predictive_server.register("my_custom_metric", "This is a custom metric example")
    return True

  async def predict(self, payload: InferenceRequest) -> InferenceResponse:
    kserve_predictive_server.log(my_custom_metric=34)
    # TODO: Replace for custom logic to run inference
    return self._model.predict(payload)
```

## Metrics Labelling

For metrics specific to a model (e.g. [custom metrics](#custom-metrics),
request counts, etc), KServe Predictive Server will always label these with the **model name**
and **model version**.
Downstream, this will allow to aggregate and query metrics per model.

```{note}
If these labels are not present on a specific metric, this means that those
metrics can't be sliced at the model level.
```

Below, you can find the list of standardised labels that you will be able to
find on model-specific metrics:

| Label Name      | Description                         |
| --------------- | ----------------------------------- |
| `model_name`    | Model Name (e.g. `my-custom-model`) |
| `model_version` | Model Version (e.g. `v1.2.3`)       |

## Settings

KServe Predictive Server will expose metric values through a metrics endpoint exposed on its
own metric server.
This endpoint can be polled by [Prometheus](https://prometheus.io/) or other
[OpenMetrics](https://openmetrics.io/)-compatible backends.

Below you can find the [settings](../reference/settings) available to control
the behaviour of the metrics server:

| Label Name                   | Description                                                                                                                                                                                                                                                                                       | Default                                            |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `metrics_endpoint`           | Path under which the metrics endpoint will be exposed.                                                                                                                                                                                                                                            | `/metrics`                                         |
| `metrics_port`               | Port used to serve the metrics server.                                                                                                                                                                                                                                                            | `8082`                                             |
| `metrics_rest_server_prefix` | Prefix used for metric names specific to KServe Predictive Server's REST inference interface.                                                                                                                                                                                                                     | `rest_server`                                      |
| `metrics_dir`                | Directory used to store internal metric files (used to support metrics sharing across [inference workers](./parallel-inference)). This is equivalent to Prometheus' [`$PROMETHEUS_MULTIPROC_DIR`](https://github.com/prometheus/client_python/tree/master#multiprocess-mode-eg-gunicorn) env var. | KServe Predictive Server's current working directory (i.e. `$PWD`) |
