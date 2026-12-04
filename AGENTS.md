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

# Agent instructions — KServe Predictive Server

KServe Predictive Server is a Python implementation of the KServe V2 inference
protocol. It provides REST and gRPC APIs, a core Python package, and optional
runtime packages under `runtimes/`.

## Development

- Python: 3.11–3.12.
- Package manager: Poetry. Use Poetry for dependency installation and locking.
- Formatter: Black, line length 88 (`make fmt`).
- Linter: flake8, line length 88, ignore E203.
- Type checker: mypy with `ignore_missing_imports = true`.
- Tests use `async def test_*` with `asyncio_mode = auto`.

```bash
make install-dev
make lint
make test
make generate
make lock
poetry run tox -e kserve-predictive-server-venv
poetry run tox -c ./runtimes/<name>
```

## Generated files

Do not hand-edit generated files. Edit the source and run `make generate`:

| Generated | Source |
|---|---|
| `kserve_predictive_server/grpc/*_pb2*.py`, `*_pb2*.pyi` | `proto/*.proto` |
| `kserve_predictive_server/types/dataplane.py`, `model_repository.py` | `openapi/*.yaml` |
| `kserve_predictive_server/rest/openapi/*.json` | `openapi/*.yaml` |

`runtimes/*/tox.ini` files are based on `tox.runtime.ini`. Update the root
template for shared test configuration.

## Project conventions

- Keep the package version in `kserve_predictive_server/version.py` synchronized
  with runtime package metadata and documentation. Use `hack/update-version.sh`
  for version changes.
- Run `make lock` after changing dependencies in any `pyproject.toml`.
- Runtime implementations must be listed in `ALLOWED_MODEL_IMPLEMENTATIONS` in
  `kserve_predictive_server/settings.py` and in the image's `TRUSTED_RUNTIMES`
  build argument.
- Keep Apache license and applicable source attribution notices when changing
  or redistributing inherited code.
- Coordinate changes to CI, release automation, ownership files, and container
  build definitions with project maintainers.
