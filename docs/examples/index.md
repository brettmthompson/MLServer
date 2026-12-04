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

# Examples

To see KServe Predictive Server in action you can check out the examples below.
These are end-to-end notebooks, showing how to serve models with KServe Predictive Server.

## Inference Runtimes

If you are interested in how KServe Predictive Server interacts with particular model
frameworks, you can check the following examples.
These focus on showcasing the different [inference
runtimes](../runtimes/index.md) that ship with KServe Predictive Server out of the box.
Note that, for **advanced use cases**, you can also write your own custom
inference runtime (see the [example below on custom
models](./custom/README.md)).

- [Serving Scikit-Learn models](./sklearn/README.md)
- [Serving XGBoost models](./xgboost/README.md)
- [Serving LightGBM models](./lightgbm/README.md)
- [Serving ONNX models](./onnx/README.md)
- [Serving custom models](./custom/README.md)

```{toctree}
:caption: Inference Runtimes
:titlesonly:
:hidden:

./sklearn/README.md
./xgboost/README.md
./lightgbm/README.md
./onnx/README.md
./custom/README.md
```

## KServe Predictive Server Features

To see some of the advanced features included in KServe Predictive Server (e.g. multi-model
serving), check out the examples below.

- [Multi-model serving and the Model Repository API](./model-repository/README.md)
- [Content-Type Decoding](./content-type/README.md)
- [Serving custom models requiring JSON inputs or outputs](./custom-json/README.md)

```{toctree}
:caption: KServe Predictive Server Features
:titlesonly:
:hidden:

./model-repository/README.md
./content-type/README.md
./custom-json/README.md
```
