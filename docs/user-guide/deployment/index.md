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

# Deployment

KServe Predictive Server is used as a Python inference server in [KServe (formerly known
as
KFServing)](https://kserve.github.io/website/).
This allows KServe Predictive Server users to leverage the usability and maturity of KServe to
take their model deployments to the next level of their MLOps journey,
ensuring that they are served in a robust and scalable infrastructure.

```{note}
In general, it should be possible to deploy models using KServe Predictive Server into **any
serving engine compatible with the V2 protocol**.
Alternatively, it's also possible to manage KServe Predictive Server deployments manually as
regular processes (i.e. in a non-Kubernetes-native way).
However, this may be more involved and highly dependant on the deployment
infrastructure.
```

`````{grid} 1
````{grid-item-card}
:class-card: sd-px-5 sd-pt-2
:link: ./kserve
:link-type: doc
:img-top: ../../assets/kserve-logo.png

+++

```{button-ref} ./kserve
:ref-type: doc
:align: center
:class: stretched-link

Deploy with KServe
```
````
`````

```{toctree}
:hidden:
:titlesonly:
:maxdepth: 1

./kserve.md
```
