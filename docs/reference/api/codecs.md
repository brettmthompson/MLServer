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

# Codecs

Codecs are used to encapsulate the logic required to encode / decode payloads
following the [Open Inference
Protocol](https://kserve.github.io/website/docs/concepts/architecture/data-plane/v2-protocol)
into high-level Python types.
You can read more about the high-level concepts behind codecs in the
[](../../user-guide/content-type) section of the docs, as well as how to use
them.

## Base Codecs

All the codecs within KServe Predictive Server extend from either the {class}`InputCodec <kserve_predictive_server.codecs.base.InputCodec>`
or the {class}`RequestCodec <kserve_predictive_server.codecs.base.RequestCodec>` base classes.
These define the interface to deal with input (outputs) and request (responses)
respectively.

```{eval-rst}
.. automodule:: kserve_predictive_server.codecs
   :members: InputCodec, RequestCodec
```

## Built-in Codecs

The `kserve_predictive_server` package will include a set of built-in codecs to cover common
conversions.
You can learn more about these in the [](../../user-guide/content-type.md#available-content-types) section of
the docs.

```{eval-rst}
.. automodule:: kserve_predictive_server.codecs
   :members: NumpyCodec, NumpyRequestCodec, StringCodec, StringRequestCodec, Base64Codec, DatetimeCodec, PandasCodec
```
