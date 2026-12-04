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

# Testing with Podman Instead of Docker

This guide explains how to run KServe Predictive Server's Docker-dependent tests using Podman as a Docker replacement.

## Prerequisites

- Podman installed on your system
- No Docker installation required

## Setup Steps

### 1. Enable Podman Socket

Enable and start the Podman socket to provide a Docker-compatible API:

```bash
systemctl --user enable --now podman.socket
```

Verify it's running:

```bash
systemctl --user status podman.socket
```

### 2. Create Docker Symlink

Create a symlink so that commands calling `docker` will use `podman` instead:

```bash
ln -sf $(which podman) ~/.local/bin/docker
```

Verify the symlink works:

```bash
which docker
docker --version
```

You should see output indicating Podman version 5.6.0 or similar.

### 3. Set DOCKER_HOST Environment Variable

Export the `DOCKER_HOST` variable to point to the Podman socket:

```bash
export DOCKER_HOST=unix:///run/user/$(id -u)/podman/podman.sock
```

To make this permanent, add it to your shell configuration file (`~/.bashrc` or `~/.zshrc`):

```bash
echo 'export DOCKER_HOST=unix:///run/user/$(id -u)/podman/podman.sock' >> ~/.bashrc
source ~/.bashrc
```

## Running Tests

Once the setup is complete, you can run Docker-dependent tests normally:

### Individual Test Suites

```bash
# Rest tests only
poetry run pytest tests/rest
```

### With Venv (default)

```bash
# Core tests
poetry run tox -e kserve-predictive-server-venv

# All runtimes
poetry run tox -e all-runtimes-venv
```

### With Conda

```bash
# Core tests (requires conda installed)
poetry run tox -e kserve-predictive-server-conda

# All runtimes (requires conda installed)
poetry run tox -e all-runtimes-conda
```

## Troubleshooting

### Issue: "Error while fetching server API version"

**Cause**: The `DOCKER_HOST` environment variable is not set.

**Solution**: Ensure you've exported `DOCKER_HOST` as described in step 3.

### Issue: "short-name resolution enforced but cannot prompt without a TTY"

**Cause**: Podman's registry configuration requires interactive prompts.

**Solution**: This should be resolved by the system-wide `/etc/containers/registries.conf` configuration. If the issue persists, create `~/.config/containers/registries.conf`:

```ini
short-name-mode = "permissive"
unqualified-search-registries = ["docker.io"]
```

## Technical Details

### Why These Steps Are Needed

1. **Podman Socket**: Provides a Docker-compatible API endpoint that the Python `docker` library can connect to
2. **Docker Symlink**: Allows subprocess calls to `docker` CLI commands (like `docker build`) to work with Podman
3. **DOCKER_HOST Variable**: Tells Docker clients where to find the API endpoint; must be passed through tox for test isolation
4. **tox.ini passenv**: Ensures the `DOCKER_HOST` variable is available in the test environment

### What Was NOT Changed

All modifications are environmental - no test code or application code needs to be modified.
The changes included:

- System configuration (Podman socket, symlinks, environment variables)
- Build configuration (`tox.ini` to pass environment variables)

This approach maintains compatibility with both Docker and Podman environments.
