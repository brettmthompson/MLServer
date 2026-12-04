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

# Inference Runtimes

Inference runtimes allow you to define how your model should be used within
KServe Predictive Server.
You can think of them as the **backend glue** between KServe Predictive Server and your machine
learning framework of choice.

![](../assets/architecture.svg)

Out of the box, KServe Predictive Server comes with a set of pre-packaged runtimes which let
you interact with a subset of common ML frameworks.
This allows you to start serving models saved in these frameworks straight
away.
To avoid bringing in dependencies for frameworks that you don't need to use,
these runtimes are implemented as independent (and optional) Python packages.
This mechanism also allows you to **rollout your [own custom runtimes](./custom.md)
very easily**.

To pick which runtime you want to use for your model, you just need to make
sure that the right package is installed, and then point to the correct runtime
class in your `model-settings.json` file.

## Included Inference Runtimes

| Framework    | Package Name            | Implementation Class                       | Example                                                    | Documentation                                                    |
| ------------ | ----------------------- | ------------------------------------------ | ---------------------------------------------------------- | ---------------------------------------------------------------- |
| Scikit-Learn | `kserve-predictive-server-sklearn`      | `kserve_predictive_server_sklearn.SKLearnModel`            | [Scikit-Learn example](../examples/sklearn/README.md)      | [KServe Predictive Server SKLearn](./sklearn)                                    |
| XGBoost      | `kserve-predictive-server-xgboost`      | `kserve_predictive_server_xgboost.XGBoostModel`            | [XGBoost example](../examples/xgboost/README.md)           | [KServe Predictive Server XGBoost](./xgboost)                                    |
| LightGBM     | `kserve-predictive-server-lightgbm`     | `kserve_predictive_server_lightgbm.LightGBMModel`          | [LightGBM example](../examples/lightgbm/README.md)         | [KServe Predictive Server LightGBM](./lightgbm)                                  |
| ONNX         | `kserve-predictive-server-onnx[cpu]` or `kserve-predictive-server-onnx[cuda]` | `kserve_predictive_server_onnx.OnnxModel`                  | [ONNX example](../examples/onnx/README.md)                 | [KServe Predictive Server ONNX](./onnx)                                  |

```{toctree}
:hidden:
:titlesonly:

SKLearn <./sklearn>
XGBoost <./xgboost>
LightGBM <./lightgbm>
ONNX <./onnx>
Custom <./custom>
```
