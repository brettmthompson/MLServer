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
DefaultBaseImage = "kserve/predictive-server:{version}-slim"

# Optional files checked in the build context to dynamically generate COPY
# instructions, ensuring compatibility with both Docker and Podman/Buildah.
CONDA_ENV_FILES = ("environment.yml", "environment.yaml", "conda.yml", "conda.yaml")
CONFIG_FILES = ("settings.json", "model-settings.json", "requirements.txt")

DockerfileName = "Dockerfile"
DockerfileTemplateDevelopment = """
FROM continuumio/miniconda3:24.4.0-0 AS env-builder
SHELL ["/bin/bash", "-c"]

ARG KSERVE_PREDICTIVE_SERVER_ENV_NAME="kserve-predictive-server-custom-env" \\
    KSERVE_PREDICTIVE_SERVER_ENV_TARBALL="./envs/base.tar.gz"

RUN conda config --add channels conda-forge && \\
    conda install conda-libmamba-solver==23.7.0 && \\
    conda config --set solver libmamba && \\
    conda install conda-pack
# Dynamically generated: COPY conda env files (e.g. environment.yml) if present
{conda_env_copy_instruction}
RUN mkdir $(dirname $KSERVE_PREDICTIVE_SERVER_ENV_TARBALL); \\
    for envFile in environment.yml environment.yaml conda.yml conda.yaml; do \\
        if [ -f "$envFile" ]; then \\
            conda env create \
                --name $KSERVE_PREDICTIVE_SERVER_ENV_NAME \\
                --file $envFile; \\
            conda-pack --ignore-missing-files \
                -n $KSERVE_PREDICTIVE_SERVER_ENV_NAME \\
                -o $KSERVE_PREDICTIVE_SERVER_ENV_TARBALL; \\
        fi \\
    done; \\
    chmod -R 776 $(dirname $KSERVE_PREDICTIVE_SERVER_ENV_TARBALL)

FROM {base_image}
SHELL ["/bin/bash", "-c"]
# Dynamically generated: COPY conda tarball from env-builder stage if produced
{env_tarball_copy_instruction}
# Dynamically generated: COPY config files if present
{config_copy_instruction}

USER root
# Install dependencies system-wide, to ensure that they are available for every
# user and give permissions to (future) environment folder.
RUN ./hack/build-env.sh . && \\
    mkdir -p ./envs/base && \\
    chown -R 1000:0 ./envs/base && \\
    chmod -R 776 ./envs/base && \\
    rm -rf /root/.cache/pip
USER 1000

# Copy everything else
COPY . .

# Override KServe Predictive Server's own `CMD` to activate the embedded environment.
# (optionally activating the hot-loaded one as well).
CMD source ./hack/activate-env.sh ./envs/base.tar.gz && \\
    kserve-predictive-server start $KSERVE_PREDICTIVE_SERVER_MODELS_DIR
"""

DockerfileTemplateProduction = """
FROM continuumio/miniconda3:24.4.0-0 AS env-builder
SHELL ["/bin/bash", "-c"]

ARG KSERVE_PREDICTIVE_SERVER_ENV_NAME="kserve-predictive-server-custom-env" \\
    KSERVE_PREDICTIVE_SERVER_ENV_TARBALL="./envs/base.tar.gz"

RUN conda config --add channels conda-forge && \\
    conda install conda-libmamba-solver==23.7.0 && \\
    conda config --set solver libmamba && \\
    conda install conda-pack
# Dynamically generated: COPY conda env files (e.g. environment.yml) if present
{conda_env_copy_instruction}
RUN mkdir $(dirname $KSERVE_PREDICTIVE_SERVER_ENV_TARBALL); \\
    for envFile in environment.yml environment.yaml conda.yml conda.yaml; do \\
        if [ -f "$envFile" ]; then \\
            conda env create \
                --name $KSERVE_PREDICTIVE_SERVER_ENV_NAME \\
                --file $envFile; \\
            conda-pack --ignore-missing-files \
                -n $KSERVE_PREDICTIVE_SERVER_ENV_NAME \\
                -o $KSERVE_PREDICTIVE_SERVER_ENV_TARBALL; \\
        fi \\
    done; \\
    chmod -R 776 $(dirname $KSERVE_PREDICTIVE_SERVER_ENV_TARBALL)

FROM {base_image}
SHELL ["/bin/bash", "-c"]
# Dynamically generated: COPY conda tarball from env-builder stage if produced
{env_tarball_copy_instruction}
# Dynamically generated: COPY config files if present
{config_copy_instruction}

USER root
# Install dependencies system-wide, to ensure that they are available for every
# user and give permissions to (future) environment folder.
RUN ./hack/build-env.sh . && \\
    mkdir -p ./envs/base && \\
    chown -R 1000:0 ./envs/base && \\
    chmod -R 776 ./envs/base && \\
    rm -rf /root/.cache/pip

# Persist trusted runtime allowlist in-image as read-only artifact.
RUN set -eu; \\
    artifact_path="{trusted_runtime_artifact_path}"; \\
    artifact_dir="$(dirname "$artifact_path")"; \\
    mkdir -p "$artifact_dir"; \\
    printf '%s\\n' '{trusted_runtime_allowlist_json}' > "$artifact_path"; \\
    chmod 0444 "$artifact_path"; \\
    chmod 0555 "$artifact_dir"
USER 1000

# Copy everything else
COPY . .
{custom_runtime_copy_instructions}
{custom_runtime_pythonpath_env}

# Override KServe Predictive Server's own `CMD` to activate the embedded environment.
# (optionally activating the hot-loaded one as well).
CMD source ./hack/activate-env.sh ./envs/base.tar.gz && \\
    kserve-predictive-server start $KSERVE_PREDICTIVE_SERVER_MODELS_DIR
"""

DockerignoreName = ".dockerignore"
Dockerignore = """
# Binaries for programs and plugins
*.exe
*.exe~
*.dll
*.so
*.dylib
*.pyc
*.pyo
*.pyd
bin

# KServe Predictive Server folders
.metrics
.envs

# Keep repo content from replacing image-owned bootstrap code / generated envs
/hack/
/envs/

# Mac file system
**/.DS_Store

# Python dev
__pycache__
.Python
env
pip-log.txt
pip-delete-this-directory.txt
.mypy_cache
eggs/
.eggs/
*.egg-info/
./pytest_cache
.tox
build/
dist/

# Notebook Checkpoints
.ipynb_checkpoints

.coverage
.coverage.*
.cache
nosetests.xml
coverage.xml
*,cover
*.log
.git
"""
