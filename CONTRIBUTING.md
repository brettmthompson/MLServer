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

# Contributing to KServe Predictive Server

Thank you for your interest in contributing to KServe Predictive Server. This guide covers the
development setup, coding conventions, and PR process.

## Development Setup

### Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11–3.12 | Runtime |
| Poetry | 2.5.1 | Dependency management |
| Make | any | Task runner |
| Docker | 20+ | Container builds and integration tests |

### Clone and Install

```bash
git clone https://github.com/kserve/predictive-server.git
cd KServe Predictive Server
poetry install
```

To work on a specific runtime plugin:

```bash
cd runtimes/sklearn
poetry install
```

### Running Locally

```bash
# Start the server (looks for models in current directory)
poetry run kserve-predictive-server start .
```

## Code Style

- **Python** — follow PEP 8. The codebase uses type annotations throughout.
- **Docstrings** — use triple-quoted docstrings on all public classes,
  methods, and functions. Keep them concise — explain *why*, not *what*,
  unless the behaviour is non-obvious.
- **Imports** — group into stdlib, third-party, and local. Use relative
  imports within the `kserve_predictive_server` package.
- **Settings** — all configuration uses Pydantic Settings classes in
  `kserve_predictive_server/settings.py`. New settings should include a docstring and
  support environment variable override via the `KSERVE_PREDICTIVE_SERVER_` prefix.

## Commit Message Convention

Format: `type(scope): description`

| Type | When to use |
|------|-------------|
| `feat` | New feature or capability |
| `fix` | Bug fix |
| `docs` | Documentation only |
| `refactor` | Code change that neither fixes a bug nor adds a feature |
| `test` | Adding or updating tests |
| `chore` | Build, CI, dependency updates |

Examples:
```
feat(batching): add configurable batch timeout per model
fix(parallel): handle worker crash during model reload
docs: update architecture diagram with gRPC flow
```

## Running Tests

```bash
# Full test suite
make test

# Core tests only
poetry run pytest tests/

# Single file
poetry run pytest tests/batching/test_adaptive.py

# Runtime-specific tests
cd runtimes/sklearn && poetry run pytest tests/
```

## Pull Request Process

1. Create a feature branch from `main`:
   ```bash
   git checkout -b feat/my-feature
   ```
2. Make changes and ensure tests pass.
3. Add docstrings to any new public functions or classes.
4. Choose a PR template from [`/docs/PULL_REQUEST_TEMPLATE/`](./docs/PULL_REQUEST_TEMPLATE/).
5. Submit the PR targeting `main`.

### Before Opening a PR

- Is the change important and ready enough to ask the community to spend
  time reviewing?
- Have you searched for existing, related issues and pull requests?
- Is the change being proposed clearly explained and motivated?

## Adding a New Runtime

1. Create a new directory under `runtimes/` with a Poetry project.
2. Subclass `kserve_predictive_server.MLModel` and implement `load()` and `predict()`.
3. Add tests in the runtime's `tests/` directory.
4. Add documentation in `docs/runtimes/`.

### Shipped vs Community Runtimes

The production images include only **four shipped runtimes**:
sklearn, xgboost, lightgbm, and onnx. These are controlled by the
`ARG RUNTIMES` in the `Dockerfile` and the `all-runtimes` dependency group
in `pyproject.toml`.

If a new runtime should be **shipped in production images**:

5. Add the runtime to the `RUNTIMES` build arg in `Dockerfile`.
6. Add the canonical import path to `ALLOWED_MODEL_IMPLEMENTATIONS` in
   `kserve_predictive_server/settings.py`.
7. Add tests validating allowlist behaviour.

If the runtime is a **community runtime** (source available but not shipped):

5. It will remain installable via `pip` but will not be included in
   production images.
6. Users can bake it into custom images with `kserve-predictive-server build`.

## Engineering Documentation

For architectural context, design decisions, and the security model, see:

- [Architecture](./docs/engineering/architecture.md)
- [ADRs](./docs/engineering/adr/)
- [Security Model](./docs/engineering/security.md)
- [Developer Onboarding](./docs/engineering/onboarding.md)

## License

When you contribute code, you affirm that the contribution is your original
work and that you license the work to the project under the project's open
source license.

### Copyright and modification notices

This repository is derived from Seldon Technologies Ltd.'s MLServer
`release/1.7.x` source (commit `c894f4a21d311df11691c197b4dc1b35630bebf7`). Preserve applicable upstream copyright and attribution
notices when modifying inherited code. Add a `The KServe Authors` copyright
notice and a prominent statement identifying the modification to inherited
files. New KServe-authored source files use the standard Apache 2.0 header.
Generated source must receive its header from the generator or template.
