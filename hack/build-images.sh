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
IMAGE_NAME="${IMAGE_NAME:-kserve/predictive-server}"

_buildCuda=false
_buildZmq=false
_buildVersion=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cuda)
      _buildCuda=true
      ;;
    --zmq)
      _buildZmq=true
      ;;
    --help|-h)
      echo "Usage: ./build-images.sh [--cuda] [--zmq] <version>"
      echo "  --cuda  Build only the CUDA ONNX image; can be combined with --zmq"
      echo "  --zmq   Build ZMQ-enabled image variants with -zmq tags"
      exit 0
      ;;
    -*)
      echo "Invalid option: $1"
      echo "Usage: ./build-images.sh [--cuda] [--zmq] <version>"
      exit 1
      ;;
    *)
      if [ -n "$_buildVersion" ]; then
        echo 'Invalid number of arguments'
        echo "Usage: ./build-images.sh [--cuda] [--zmq] <version>"
        exit 1
      fi
      _buildVersion=$1
      ;;
  esac
  shift
done

if [ -z "$_buildVersion" ]; then
  echo 'Missing version argument'
  echo "Usage: ./build-images.sh [--cuda] [--zmq] <version>"
  exit 1
fi

_buildImage() {
  local _tag=$1
  shift
  local -a _targetArgs=()
  local -a _buildArgs=()

  while [ "$#" -gt 0 ]; do
    case "$1" in
      --target)
        if [ "$#" -lt 2 ]; then
          echo "Missing value for --target" >&2
          return 1
        fi
        _targetArgs+=(--target "$2")
        shift 2
        ;;
      --build-arg)
        _buildArgs+=(--build-arg "$2")
        shift 2
        ;;
      *)
        echo "Invalid image build argument: $1" >&2
        return 1
        ;;
    esac
  done

  if [[ "$_buildZmq" == "true" ]]; then
    _buildArgs+=(--build-arg INSTALL_ZMQ=true)
  fi

  DOCKER_BUILDKIT=1 docker build \
    "${_buildArgs[@]}" \
    "${_targetArgs[@]}" \
    -t "$IMAGE_NAME:$_tag" \
    "$ROOT_FOLDER"
}

_trustedRuntimeFor() {
  case "$1" in
    lightgbm)
      echo "kserve_predictive_server_lightgbm.LightGBMModel"
      ;;
    onnx)
      echo "kserve_predictive_server_onnx.OnnxModel"
      ;;
    sklearn)
      echo "kserve_predictive_server_sklearn.SKLearnModel"
      ;;
    xgboost)
      echo "kserve_predictive_server_xgboost.XGBoostModel"
      ;;
    *)
      echo "No trusted runtime mapping for '$1'" >&2
      return 1
      ;;
  esac
}

_buildRuntimeImage() {
  local _runtimePath=$1
  local _version=$2
  local _suffix=${3:-}
  local _runtimeName
  _runtimeName=$(basename "$_runtimePath")
  local _trustedRuntime
  _trustedRuntime=$(_trustedRuntimeFor "$_runtimeName")

  echo "---> Building KServe Predictive Server runtime image: $_runtimeName"
  _buildImage \
    "$_version-$_runtimeName$_suffix" \
    --build-arg "RUNTIMES=$_runtimeName" \
    --build-arg "TRUSTED_RUNTIMES=$_trustedRuntime"
}

_buildCudaImage() {
  local _version=$1
  local _suffix=""
  local -a _buildArgs=()

  if [[ "$_buildZmq" == "true" ]]; then
    _suffix="-zmq"
    _buildArgs+=(--build-arg INSTALL_ZMQ=true)
  fi

  echo "---> Building KServe Predictive Server CUDA ONNX image"
  DOCKER_BUILDKIT=1 docker build \
    -f "$ROOT_FOLDER/Dockerfile.cuda" \
    "${_buildArgs[@]}" \
    -t "$IMAGE_NAME:${_version}-onnx-cuda$_suffix" \
    "$ROOT_FOLDER"
}

_main() {
  local _version=$1
  local _runtimePath
  local _suffix=""

  if [[ "$_buildCuda" == "true" ]]; then
    _buildCudaImage "$_version"
    return
  fi

  if [[ "$_buildZmq" == "true" ]]; then
    _suffix="-zmq"
  fi

  echo "---> Building core KServe Predictive Server images"
  _buildImage "$_version$_suffix"
  _buildImage "$_version-slim$_suffix" --target custom-image-base

  for _runtimePath in "$ROOT_FOLDER"/runtimes/*; do
    [[ -d "$_runtimePath" ]] || continue
    _buildRuntimeImage "$_runtimePath" "$_version" "$_suffix"
  done
}

_main "$_buildVersion"
