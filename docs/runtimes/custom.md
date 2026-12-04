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

# Custom Inference Runtimes

There may be cases where the [inference runtimes](./index) offered
out-of-the-box by KServe Predictive Server may not be enough, or where you may need **extra
custom functionality** which is not included in KServe Predictive Server (e.g. custom codecs).
To cover these cases, KServe Predictive Server lets you create custom runtimes very easily.

To learn more about how you can write custom runtimes with KServe Predictive Server, check out
the [Custom Runtimes user guide](../user-guide/custom).
Alternatively, you can also see this [end-to-end
example](../examples/custom/README) which walks through the process of writing
a custom runtime.
