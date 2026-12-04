/*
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
*/

import { check } from "k6";
import { Counter } from "k6/metrics";
import grpc from "k6/net/grpc";

const grpcReqs = new Counter("grpc_reqs");

function getClient(grpcHost) {
  const client = new grpc.Client();

  client.load(["definitions"], "../../../proto/dataplane.proto");

  return client;
}

function checkResponse(res) {
  check(res, {
    "status is OK": (r) => r && r.status === grpc.StatusOK,
  });
  grpcReqs.add(1);
}

export class GrpcClient {
  constructor() {
    this.grpcHost = `${__ENV.KSERVE_PREDICTIVE_SERVER_HOST}:${__ENV.KSERVE_PREDICTIVE_SERVER_GRPC_PORT}`;
    this.client = getClient(this.grpcHost);
    this.connected = false;
  }

  connect() {
    if (!this.connected) {
      this.client.connect(this.grpcHost, { plaintext: true });
      this.connected = true;
    }
  }

  loadModel(name) {
    this.connect();

    const payload = {
      model_name: name,
    };

    const res = this.client.invoke(
      "inference.GRPCInferenceService/RepositoryModelLoad",
      payload
    );
    checkResponse(res);
  }

  unloadModel(name) {
    this.connect();

    const payload = {
      model_name: name,
    };

    const res = this.client.invoke(
      "inference.GRPCInferenceService/RepositoryModelUnload",
      payload
    );
    checkResponse(res);
  }

  infer(payload) {
    this.connect();

    const res = this.client.invoke(
      "inference.GRPCInferenceService/ModelInfer",
      payload
    );
    checkResponse(res);
  }

  close() {
    this.client.close();
  }
}
