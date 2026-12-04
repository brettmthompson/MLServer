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

# Model Settings

In KServe Predictive Server, each loaded model can be configured separately. Model settings
include metadata about accepted inputs and options such as adaptive batching.

Set the number of [parallel workers](../user-guide/parallel-inference) in the
server's `settings.json` or through `KSERVE_PREDICTIVE_SERVER_PARALLEL_WORKERS`. Setting a worker
count per model is deprecated. You can still set model-level `parallel_workers`
to `0` or less to opt that model out of parallel inference and run it in the main
server process. Positive values and omission use the server setting.

For example, set `"parallel_workers": 0` in the `model-settings.json` of a model
that needs its own `predict_stream()` implementation. This lets that model
stream in the server process while other models use the worker pool.

This configuration will usually be provided through a `model-settings.json`
file which **sits next to the model artifacts**.
However, it's also possible to provide this through environment variables
prefixed with `KSERVE_PREDICTIVE_SERVER_MODEL_` (e.g. `KSERVE_PREDICTIVE_SERVER_MODEL_IMPLEMENTATION`). Note
that, in the latter case, this environment variables will be shared across all
loaded models (unless they get overriden by a `model-settings.json` file).
Additionally, if no `model-settings.json` file is found, KServe Predictive Server will also try
to load a _"default"_ model from these environment variables.

## Runtime Implementation Security

KServe Predictive Server operates in one of two security modes when loading custom runtimes:

**PRODUCTION Mode (Production):**
- Active when a trusted runtimes allowlist file exists in the image
- KServe Predictive Server validates `implementation` against this allowlist before importing
- Images built via `kserve-predictive-server build` or `kserve_predictive_server dockerfile` automatically include
  built-in runtimes (e.g., `kserve_predictive_server_sklearn.SKLearnModel`,
  `kserve_predictive_server_xgboost.XGBoostModel`, `kserve_predictive_server_lightgbm.LightGBMModel`,
  `kserve_predictive_server_onnx.OnnxModel`) in the allowlist
- Custom runtimes require `--allow-runtime module.ClassName` and matching
  `--runtime-path` during image build
- Directory paths must point to importable Python packages with `__init__.py`
- The dotted `module.ClassName` format keeps declarations explicit

**DEVELOPMENT Mode (Development):**
- Active when no allowlist file exists (e.g., running `kserve-predictive-server start` directly)
- Custom runtimes are dynamically loaded from model folders at runtime
- Simply place your custom runtime `.py` file next to `model-settings.json`
- KServe Predictive Server automatically discovers and imports the runtime class
- **Warning:** Only use for local development - not for production

The validation applies regardless of whether `implementation` comes from
`model-settings.json` or `KSERVE_PREDICTIVE_SERVER_MODEL_IMPLEMENTATION`.

### Troubleshooting trusted runtime validation

If startup or model loading fails with:

`Model implementation 'module.ClassName' is not included in the trusted runtimes allowlist configuration.`

check the following:

- The value is a dotted import path in `module.ClassName` format.
- The runtime package and module are importable in the serving image.
- For custom runtimes in built images, include each runtime with
  `kserve-predictive-server build --allow-runtime module.ClassName` and a matching
  `--runtime-path`.
- If both environment variables and `model-settings.json` are present, remember
  `model-settings.json` values take precedence per model.

### Migration note for existing custom runtimes

If you previously relied on dynamically importable runtime paths without an
explicit allowlist entry, update your image build pipeline to pass all served
custom runtimes through `--allow-runtime` and include corresponding
`--runtime-path` values. This keeps runtime loading explicit and prevents
accidental execution of unexpected classes.

### Querying runtime security configuration

You can inspect the current runtime security configuration through the
`/v2/runtimes` REST endpoint or the `RuntimeSecurity` gRPC method. This returns
the security mode (`PRODUCTION` or `DEVELOPMENT`) and, when in `PRODUCTION` mode, the
list of allowed model implementations.

**REST Example:**

```bash
curl http://localhost:8080/v2/runtimes
```

**Response (PRODUCTION mode):**

```json
{
  "mode": "PRODUCTION",
  "allowed_model_implementations": [
    "kserve_predictive_server_sklearn.SKLearnModel",
    "kserve_predictive_server_xgboost.XGBoostModel",
    "kserve_predictive_server_lightgbm.LightGBMModel",
    "kserve_predictive_server_onnx.OnnxModel",
    "models.MyCustomRuntime"
  ]
}
```

**Response (DEVELOPMENT mode):**

```json
{
  "mode": "DEVELOPMENT"
}
```

## Settings

```{eval-rst}

.. autopydantic_settings:: kserve_predictive_server.settings.ModelSettings
```

## Extra Model Parameters

```{eval-rst}

.. autopydantic_settings:: kserve_predictive_server.settings.ModelParameters
```
