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

set -o nounset
set -o errexit
set -o pipefail

ROOT_FOLDER="$(dirname "${0}")/.."

if [ "$#" -ne 1 ]; then
  echo "Usage: ./update-version.sh <newVersion>"
  exit 1
fi

_updatePyproject() {
  local _newVersion=$1
  local _pyproject=$2

  sed \
    -i "s/^version = \"\(.*\)\"$/version = \"$_newVersion\"/" \
    "$_pyproject"
}

_updateVersion() {
  local _newVersion=$1
  local _versionPy=$2

  sed \
    -i "s/^__version__ = \"\(.*\)\"$/__version__ = \"$_newVersion\"/" \
    "$_versionPy"
}

_updateDocs() {
  local _newVersion=$1

  sed \
    -i "s/^release = \"\(.*\)\"$/release = \"$_newVersion\"/" \
    "$ROOT_FOLDER/docs/conf.py"
}

_main() {
  local _newVersion=$1

  # Validate version string before any interpolation (CWE-78 prevention)
  case "$_newVersion" in
    -*|*[!A-Za-z0-9.+_-]*|"")
      echo "Error: refusing unsafe version string: $_newVersion" >&2
      exit 1
      ;;
  esac

  # To call within `-exec`
  export -f _updateVersion
  export -f _updatePyproject

  find $ROOT_FOLDER \
    -type f -name version.py \
    \( \
    -path "$ROOT_FOLDER/kserve_predictive_server/*" -or \
    -path "$ROOT_FOLDER/runtimes/**/*" \
    \) \
    -exec bash -c "_updateVersion $_newVersion {}" \;

  find $ROOT_FOLDER \
    -type f -name pyproject.toml \
    \( \
    -path "$ROOT_FOLDER/*" -or \
    -path "$ROOT_FOLDER/runtimes/*" \
    \) \
    -exec bash -c "_updatePyproject $_newVersion {}" \;

  _updateDocs $_newVersion
}

_main "$1"
