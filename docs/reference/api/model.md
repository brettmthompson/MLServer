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

# MLModel

The `MLModel` class is the base class for all [custom inference
runtimes](../../user-guide/custom).
It exposes the main interface that KServe Predictive Server will use to interact with ML
models.

The bulk of its public interface are the {func}`load()
<kserve_predictive_server.MLModel.load>`, {func}`unload() <kserve_predictive_server.MLModel.unload>` and
{func}`predict() <kserve_predictive_server.MLModel.predict>` methods.
However, it also contains helpers with encoding / decoding of requests and
responses, as well as properties to access the most common bits of the model's
metadata.

When writing [custom runtimes](../../user-guide/custom), **this class should be
extended to implement your own load and predict logic**.

```{eval-rst}
.. autoclass:: kserve_predictive_server.MLModel
   :members:
   :member-order: bysource
```
