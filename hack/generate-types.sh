#!/usr/bin/env bash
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

set -Eeuo pipefail

ROOT_FOLDER="$(dirname "${0}")/.."

_addGeneratedHeader() {
  local output=$1

  python - "$output" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
if "The KServe Authors" in text and "Licensed under the Apache License" in text:
    raise SystemExit

header = """# Copyright Seldon Technologies Ltd.
# Copyright 2026 The KServe Authors.
#
# Modified from MLServer by The KServe Authors in 2026.
#
# Licensed under the Apache License, Version 2.0 (the \"License\");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an \"AS IS\" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
path.write_text(header + text, encoding="utf-8")
PY
}

TARGET="$1"

_generatePB() {
  local apiName=$1

  python -m grpc_tools.protoc \
    -I"${ROOT_FOLDER}/proto" \
    --python_out="${ROOT_FOLDER}/kserve_predictive_server/grpc" \
    --grpc_python_out="${ROOT_FOLDER}/kserve_predictive_server/grpc" \
    --mypy_out="${ROOT_FOLDER}/kserve_predictive_server/grpc" \
    "${ROOT_FOLDER}/proto/$apiName.proto"

  # Change to relative import
  # https://github.com/protocolbuffers/protobuf/issues/1491
  sed -i "s/import $apiName/from . import $apiName/" \
    "${ROOT_FOLDER}/kserve_predictive_server/grpc/${apiName}_pb2_grpc.py"

  _addGeneratedHeader "${ROOT_FOLDER}/kserve_predictive_server/grpc/${apiName}_pb2.py"
  _addGeneratedHeader "${ROOT_FOLDER}/kserve_predictive_server/grpc/${apiName}_pb2_grpc.py"
  _addGeneratedHeader "${ROOT_FOLDER}/kserve_predictive_server/grpc/${apiName}_pb2.pyi"
}

_generatePydantic() {
  local apiName=$1

  datamodel-codegen \
    --input "${ROOT_FOLDER}/openapi/$apiName.yaml" \
    --input-file-type openapi \
    --output "${ROOT_FOLDER}/kserve_predictive_server/types/$apiName.py" \
    --output-model-type pydantic_v2.BaseModel \
    --custom-template-dir "${ROOT_FOLDER}/hack/templates" \
    --base-class ".base.BaseModel" \
    --disable-timestamp \
    --target-python-version 3.11 \
    --use-standard-collections \
    --use-union-operator \
    --disable-future-imports

  _addGeneratedHeader "${ROOT_FOLDER}/kserve_predictive_server/types/$apiName.py"
}

_generateOpenApiJSON() {
  local apiName=$1

  python - "${ROOT_FOLDER}/openapi/$apiName.yaml" \
    "${ROOT_FOLDER}/kserve_predictive_server/rest/openapi/$apiName.json" <<'PY'
import json
import sys

import yaml

with open(sys.argv[1], encoding="utf-8") as source:
    schema = yaml.safe_load(source)

with open(sys.argv[2], "w", encoding="utf-8") as output:
    json.dump(schema, output, indent=2, ensure_ascii=False)
    output.write("\n")
PY
}

# The repository RPCs are defined in dataplane.proto. The model_repository
# target generates the REST models only.
if [[ "$TARGET" != "model_repository" ]]; then
  _generatePB "$TARGET"
fi
_generatePydantic "$TARGET"
_generateOpenApiJSON "$TARGET"
