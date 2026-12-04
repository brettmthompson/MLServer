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

# KServe Predictive Server CLI

The `kserve-predictive-server` Python distribution includes a CLI designed to help with some of
the common tasks involved with a model's lifecycle.
Below, you can find the full list of supported subcommands.
Note that you can also get a similar high-level outline at any time by running:

```bash
kserve-predictive-server --help
```

## Commands

```{eval-rst}

.. click:: kserve_predictive_server.cli.main:root
  :prog: kserve-predictive-server
  :nested: full
```
