#!/bin/bash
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
set -euo pipefail

_copy() {
  local _src=$1
  local _newModelName=$2
  local _modelName=${_src##*/}
  local _dst="$(dirname "$_src")/$_newModelName"

  mkdir -p "$_dst"
  cp -R "$_src/." "$_dst/"
  sed -i "s/$_modelName/$_newModelName/" "$_dst/model-settings.json"
}

_main() {
  local _copies=10

  local _i
  for ((_i=1; _i<=_copies; _i++)); do
    _copy "$PWD/testserver/models/iris" "iris-$_i"
    _copy "$PWD/testserver/models/sum-model" "sum-model-$_i"
  done
}

_main
