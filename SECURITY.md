<!--
Copyright 2026 The KServe Authors.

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

# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in KServe Predictive Server, please report it
responsibly. **Do not open a public GitHub issue.**

Instead, please report vulnerabilities through one of the following channels:

- **GitHub Security Advisories:** Use the
  [private vulnerability reporting](https://github.com/kserve/predictive-server/security/advisories/new)
  feature on this repository.

Please include:

- A description of the vulnerability
- Steps to reproduce the issue
- The potential impact
- Any suggested remediation

We will acknowledge receipt within 3 business days and aim to provide an
initial assessment within 10 business days.

## Supported Versions

Security fixes are applied to the latest release branch. Older versions
may receive backports on a case-by-case basis.

## Security Model

KServe Predictive Server operates in one of two security modes:

- **PRODUCTION** — enforced when a trusted runtimes allowlist file exists
  at `/etc/kserve_predictive_server/trusted-runtimes.json`. Only explicitly allowlisted
  model implementations can be loaded.

- **DEVELOPMENT** — active when no allowlist file exists. Allows dynamic
  loading of arbitrary model implementations. Should never be used in
  production environments.

For full details, see the [Security Guide](./docs/engineering/security.md).
