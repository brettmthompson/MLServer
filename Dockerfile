# Copyright Seldon Technologies Ltd.
# Copyright 2026 The KServe Authors.
#
# Modified from MLServer by The KServe Authors in 2026.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
ARG BASE_IMAGE="registry.access.redhat.com/ubi9/ubi-minimal"
ARG RUNTIMES="lightgbm onnx sklearn xgboost"
# Space-separated list of runtime import paths
ARG TRUSTED_RUNTIMES="kserve_predictive_server_lightgbm.LightGBMModel kserve_predictive_server_onnx.OnnxModel kserve_predictive_server_sklearn.SKLearnModel kserve_predictive_server_xgboost.XGBoostModel"
# Set to true to include the optional pyzmq dependency.
ARG INSTALL_ZMQ=false
ARG PYTHON_VERSION=3.12
ARG POETRY_VERSION="2.5.1"

FROM ${BASE_IMAGE} AS core-wheel-builder

ARG POETRY_VERSION
ARG PYTHON_VERSION

WORKDIR /opt/kserve_predictive_server

COPY ./kserve_predictive_server ./kserve_predictive_server
COPY ./runtimes ./runtimes
COPY \
    pyproject.toml \
    poetry.lock \
    README.md \
    NOTICE \
    ./

RUN microdnf update -y && \
    microdnf install -y \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-pip && \
    microdnf clean all && \
    alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 1 && \
    alternatives --set python3 /usr/bin/python${PYTHON_VERSION} && \
    ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -sf /usr/bin/pip${PYTHON_VERSION} /usr/bin/pip3 && \
    ln -sf /usr/bin/pip${PYTHON_VERSION} /usr/bin/pip && \
    pip install --upgrade pip wheel setuptools && \
    pip install poetry==$POETRY_VERSION && \
    pip install poetry-plugin-export && \
    poetry build && \
    poetry export --with all-runtimes \
        --without-hashes \
        --format constraints.txt \
        -o /opt/kserve_predictive_server/dist/constraints.txt

FROM ${BASE_IMAGE} AS wheel-builder

ARG RUNTIMES
ARG POETRY_VERSION
ARG PYTHON_VERSION

WORKDIR /opt/kserve_predictive_server

COPY ./hack/build-wheels.sh ./hack/build-wheels.sh
COPY ./kserve_predictive_server ./kserve_predictive_server
COPY ./runtimes ./runtimes
COPY \
    pyproject.toml \
    poetry.lock \
    README.md \
    ./

RUN microdnf update -y && \
    microdnf install -y \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-pip && \
    microdnf clean all && \
    alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 1 && \
    alternatives --set python3 /usr/bin/python${PYTHON_VERSION} && \
    ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -sf /usr/bin/pip${PYTHON_VERSION} /usr/bin/pip3 && \
    ln -sf /usr/bin/pip${PYTHON_VERSION} /usr/bin/pip && \
    pip install --upgrade pip wheel setuptools

# Install Poetry, build wheels and export constraints.txt file
RUN pip install poetry==$POETRY_VERSION && \
    pip install poetry-plugin-export && \
    ./hack/build-wheels.sh /opt/kserve_predictive_server/dist "$RUNTIMES" && \
    poetry export --with all-runtimes \
        --without-hashes \
        --format constraints.txt \
        -o /opt/kserve_predictive_server/dist/constraints.txt

FROM ${BASE_IMAGE} AS core

ARG INSTALL_ZMQ
ARG PYTHON_VERSION

# Set default environment variables
# NOTE: When updating between major Python versions, update the PYTHON_VERSION ARG above.
ENV KSERVE_PREDICTIVE_SERVER_MODELS_DIR=/mnt/models \
    KSERVE_PREDICTIVE_SERVER_PATH=/opt/kserve_predictive_server \
    HF_HOME=/opt/kserve_predictive_server/.cache \
    NUMBA_CACHE_DIR=/opt/kserve_predictive_server/.cache

# Install the server core dependencies. Runtime-specific system dependencies
# are installed only in the production stage below.
RUN microdnf update -y && \
    microdnf install -y \
        shadow-utils \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-pip && \
    microdnf clean all

WORKDIR /opt/kserve_predictive_server

# Create user and fix permissions
# NOTE: We need to make /opt/kserve_predictive_server world-writable so that the image is
# compatible with random UIDs.
RUN mkdir -p $KSERVE_PREDICTIVE_SERVER_PATH && \
    useradd -u 1000 -s /bin/bash kserve-predictive-server -d $KSERVE_PREDICTIVE_SERVER_PATH && \
    chown -R 1000:0 $KSERVE_PREDICTIVE_SERVER_PATH && \
    chmod 1776 $KSERVE_PREDICTIVE_SERVER_PATH

# Install the core server wheel without any runtime packages.
RUN --mount=type=bind,from=core-wheel-builder,src=/opt/kserve_predictive_server/dist,target=./dist \
    alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VERSION} 1 && \
    alternatives --set python3 /usr/bin/python${PYTHON_VERSION} && \
    ln -sf /usr/bin/pip${PYTHON_VERSION} /usr/bin/pip3 && \
    ln -sf /usr/bin/pip${PYTHON_VERSION} /usr/bin/pip && \
    pip install --upgrade pip wheel setuptools && \
    _core_wheel=$(ls "./dist/kserve_predictive_server-"*.whl) && \
    if [ "$INSTALL_ZMQ" = "true" ]; then \
        pip install "${_core_wheel}[zmq]" --constraint ./dist/constraints.txt; \
    else \
        pip install "$_core_wheel" --constraint ./dist/constraints.txt; \
    fi && \
    rm -rf /root/.cache/pip

COPY ./LICENSE /licenses/LICENSE
COPY ./NOTICE /licenses/NOTICE
RUN --mount=type=bind,source=licenses,target=/licenses-source,readonly \
    if [ "$INSTALL_ZMQ" = "true" ]; then \
        cp /licenses-source/cpu-zmq/license.txt /licenses/license.txt; \
    else \
        cp /licenses-source/cpu/license.txt /licenses/license.txt; \
    fi

USER 1000

# KServe Predictive Server starts
CMD ["/bin/sh", "-c", "kserve-predictive-server start $KSERVE_PREDICTIVE_SERVER_MODELS_DIR"]

FROM core AS production

ARG RUNTIMES
ARG TRUSTED_RUNTIMES
ARG PYTHON_VERSION

USER root

# libgomp is needed by the LightGBM runtime.
RUN microdnf install -y libgomp && microdnf clean all

# Install only the selected runtime wheels.
RUN --mount=type=bind,from=wheel-builder,src=/opt/kserve_predictive_server/dist,target=./dist \
    for _runtime in $RUNTIMES; do \
        _wheel=$(ls ./dist/kserve_predictive_server_${_runtime}-*.whl); \
        echo "--> Installing $_wheel..."; \
        if [ "$_runtime" = "onnx" ]; then \
            pip install "${_wheel}[cpu]" --constraint ./dist/constraints.txt; \
        else \
            pip install "$_wheel" --constraint ./dist/constraints.txt; \
        fi; \
    done && \
    rm -rf /root/.cache/pip

# Generate trusted-runtimes.json with only installed runtimes
RUN env TRUSTED_RUNTIMES="$TRUSTED_RUNTIMES" python3 <<'EOF'
import json, os, sys
from pathlib import Path
from kserve_predictive_server.settings import is_valid_runtime_import_path

runtimes = os.environ.get("TRUSTED_RUNTIMES", "").split()
invalid = [r for r in runtimes if not is_valid_runtime_import_path(r)]
if invalid:
    print(f"Invalid runtime import path(s): {invalid}", file=sys.stderr)
    sys.exit(1)

target_dir = Path("/etc/kserve_predictive_server")
target_dir.mkdir(parents=True, exist_ok=True)
artifact_file = target_dir / "trusted-runtimes.json"
artifact_file.write_text(json.dumps(runtimes))
artifact_file.chmod(0o444)
target_dir.chmod(0o555)
EOF

USER 1000

# Custom-image builds need these helpers to install and activate image-wide
# dependencies. Keep them out of the standard production image.
FROM core AS custom-image-base
USER root
# This helper base has no runtime packages or trusted-runtimes allowlist.
RUN microdnf install -y tar gzip && microdnf clean all
COPY ./hack/build-env.sh ./hack/generate_dotenv.py ./hack/activate-env.sh ./hack/
USER 1000

# Keep the standard production image as the default build output.
FROM production
