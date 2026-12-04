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

The KServe Predictive Server package exposes a set of methods that let you register and track
custom metrics.
This can be used within your own [custom inference
runtimes](../../user-guide/custom).
To learn more about how to expose custom metrics, check out the [metrics usage
guide](../../user-guide/metrics).

```{eval-rst}
.. automodule:: kserve_predictive_server
   :members: register, log
```
