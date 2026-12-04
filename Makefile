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
SHELL := /bin/bash
VERSION := $(shell sed -n 's/^__version__ = "\(.*\)"/\1/p' ./kserve_predictive_server/version.py)
IMAGE_NAME ?= kserve/predictive-server
# Set ZMQ=1 to build or push matching -zmq image tags.
ZMQ ?= 0
ifeq ($(ZMQ),1)
ZMQ_BUILD_FLAG := --zmq
IMAGE_TAG_SUFFIX := -zmq
endif

.PHONY: install-dev install-dev-cuda \
	_generate generate run build build-cuda \
	push-test push push-cuda test build-test-base test-cuda lint fmt version clean licenses

.PHONY: bootstrap-test
bootstrap-test:
	for _runtime in ./runtimes/*; \
	do \
		[ "$$(basename $$_runtime)" = "onnx" ] && continue; \
		echo "Copying Tox configuration to $$_runtime..."; \
		cp tox.runtime.ini $$_runtime/tox.ini; \
	done

install-dev:
	poetry sync --with all-runtimes --with all-runtimes-dev

install-dev-cuda:
	poetry sync --with onnx-cuda --with cuda-dev --with dev

lock:
	echo "Locking KServe Predictive Server dependencies..."
	poetry lock
	for _runtime in ./runtimes/*; \
	do \
		echo "Locking $$_runtime deps..."; \
		poetry lock -C $$_runtime; \
	done

_generate_model_repository: # "private" target to call `fmt` after `generate`
	poetry run bash ./hack/generate-types.sh model_repository

_generate_dataplane: # "private" target to call `fmt` after `generate`
	poetry run bash ./hack/generate-types.sh dataplane

generate-model-repository: | _generate_model_repository fmt

generate-dataplane: | _generate_dataplane fmt

generate: | _generate_model_repository _generate_dataplane fmt

run:
	kserve-predictive-server start \
		./tests/testdata

build: clean
	IMAGE_NAME="${IMAGE_NAME}" ./hack/build-images.sh $(ZMQ_BUILD_FLAG) ${VERSION}
	./hack/build-wheels.sh ./dist

build-cuda:
	IMAGE_NAME="${IMAGE_NAME}" ./hack/build-images.sh --cuda $(ZMQ_BUILD_FLAG) ${VERSION}

clean:
	rm -rf ./dist ./build *.egg-info .tox
	for _runtime in ./runtimes/*; \
	do \
		rm -rf \
			$$_runtime/dist \
			$$_runtime/build \
			$$_runtime/*.egg-info \
			$$_runtime/.tox; \
	done

push-test:
	poetry config repositories.pypi-test https://test.pypi.org/legacy/
	poetry publish -r pypi-test
	for _runtime in ./runtimes/*; \
	do \
		poetry publish -C $$_runtime -r pypi-test; \
	done

push:
	poetry publish
	docker push ${IMAGE_NAME}:${VERSION}$(IMAGE_TAG_SUFFIX)
	docker push ${IMAGE_NAME}:${VERSION}-slim$(IMAGE_TAG_SUFFIX)
	for _runtime in ./runtimes/*; \
	do \
	  _runtimeName=$$(basename $$_runtime); \
		poetry publish --skip-existing -C $$_runtime; \
		docker push ${IMAGE_NAME}:${VERSION}-$$_runtimeName$(IMAGE_TAG_SUFFIX); \
	done

push-cuda:
	docker push ${IMAGE_NAME}:${VERSION}-onnx-cuda$(IMAGE_TAG_SUFFIX)

# TODO: Remove this local build once the versioned slim image is published.
build-test-base:
	_test_version=$$(sed -n 's/^__version__ = "\(.*\)"/\1/p' ./kserve_predictive_server/version.py); \
	docker build . \
		--build-arg RUNTIMES="" \
		--target custom-image-base \
		--tag "kserve/predictive-server:$$_test_version-slim"

test: build-test-base
	tox
	for _runtime in ./runtimes/*; \
	do \
		tox -c $$_runtime; \
	done

test-cuda:
	tox -c ./runtimes/onnx -e cuda

lint:
	black --check .
	flake8 .
	mypy ./kserve_predictive_server
	for _runtime in ./runtimes/*; \
	do \
		mypy $$_runtime || exit 1; \
	done
	mypy ./tests
	mypy ./hack
	mypy ./benchmarking
	mypy ./docs/examples

lint-no-changes:
	git \
		--no-pager diff \
		--exit-code \
		.

lint-generate: generate lint-no-changes

licenses:
	tox --recreate -e licenses,licenses-cuda,licenses-zmq,licenses-cuda-zmq
	cut -d, -f1,3 ./licenses/cpu/license_info.csv \
		> ./licenses/cpu/license_info.no_versions.csv
	cut -d, -f1,3 ./licenses/cuda/license_info.csv \
		> ./licenses/cuda/license_info.no_versions.csv
	cut -d, -f1,3 ./licenses/cpu-zmq/license_info.csv \
		> ./licenses/cpu-zmq/license_info.no_versions.csv
	cut -d, -f1,3 ./licenses/cuda-zmq/license_info.csv \
		> ./licenses/cuda-zmq/license_info.no_versions.csv

fmt:
	poetry run black .

version:
	@echo ${VERSION}
