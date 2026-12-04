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

# KServe Predictive Server Settings

KServe Predictive Server can be configured through a `settings.json` file on the root folder
from where KServe Predictive Server is started.
Note that these are server-wide settings (e.g. gRPC or HTTP port) which are
separate from the [invidual model settings](./model-settings).
Alternatively, this configuration can also be passed through **environment
variables** prefixed with `KSERVE_PREDICTIVE_SERVER_` (e.g. `KSERVE_PREDICTIVE_SERVER_GRPC_PORT`).
By default, debug logging is disabled (`"debug": false`) and can be enabled with
`KSERVE_PREDICTIVE_SERVER_DEBUG=1` or by setting `"debug": true` in `settings.json`.
The application log level defaults to `INFO` and can be changed with
`KSERVE_PREDICTIVE_SERVER_LOG_LEVEL` (e.g. `KSERVE_PREDICTIVE_SERVER_LOG_LEVEL=WARNING`).
Valid values are `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL` (case-insensitive).
Unrecognised values are normalised to `INFO` with a Python `UserWarning` at startup.
When `debug` is enabled the log level is always `DEBUG`, FastAPI debug mode is
enabled on the inference and metrics servers, and health-check endpoints are
included in access logs.
Access logging for REST and gRPC requests is enabled by default (`"access_log": true`)
and can be disabled with `KSERVE_PREDICTIVE_SERVER_ACCESS_LOG=0` or by setting `"access_log": false`
in `settings.json`. Access logging is independent of `debug`. When enabled,
successful health-check GETs are filtered unless `debug` is also enabled; failed
health-check responses are always logged.

The [Inference Performance Options guide](../user-guide/performance.md) explains
how to enable worker REST JSON, compact raw FP32 gRPC inputs, REST binary
tensor data and the optional ZeroMQ inference transport, including their
requirements and defaults.

## Settings

```{eval-rst}

.. autopydantic_settings:: kserve_predictive_server.settings.Settings
```
