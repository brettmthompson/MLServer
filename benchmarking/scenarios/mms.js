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

/*
 * This benchmark expects a pre-generated large-ish set of models.
 * This can be generated using the `clone-models.sh` script.
 */

import { check } from "k6";
import { Counter } from "k6/metrics";
import { GrpcClient } from "../common/grpc.js";
import { readTestData } from "../common/helpers.js";
import { RestClient } from "../common/rest.js";

const TestData = {
  iris: readTestData("iris"),
  sum_model: readTestData("sum-model"),
};

const protocol = __ENV.PROTOCOL || "rest";
if (protocol !== "rest" && protocol !== "grpc") {
  throw new Error("PROTOCOL must be rest or grpc");
}
const client = protocol === "grpc" ? new GrpcClient() : new RestClient();

const ModelCount = 10;
const completedPairs = new Counter("mms_completed_load_infer_pairs");

export const options = {
  thresholds: {
    checks: ["rate==1"],
    mms_completed_load_infer_pairs: [
      `count==${ModelCount * Object.keys(TestData).length}`,
    ],
  },
  scenarios: {
    sum_model: {
      executor: "per-vu-iterations",
      vus: 1,
      iterations: ModelCount,
      tags: { model_name: "sum-model" },
      env: { MODEL_NAME: "sum-model" },
    },
    iris: {
      executor: "per-vu-iterations",
      vus: 1,
      iterations: ModelCount,
      tags: { model_name: "iris" },
      env: { MODEL_NAME: "iris" },
    },
  },
};

export function setup() {
  return TestData;
}

export default function (data) {
  const modelBasename = __ENV.MODEL_NAME;

  const modelData = data[modelBasename.replace("-", "_")];
  const modelName = `${modelBasename}-${__ITER + 1}`;

  try {
    client.loadModel(modelName);
    if (protocol === "grpc") {
      // Fixtures use both protobuf JSON spellings of the model name.
      const request = Object.assign({}, modelData.grpc);
      delete request.model_name;
      request.modelName = modelName;
      client.infer(request);
    } else {
      client.infer(modelName, modelData.rest);
    }
    completedPairs.add(1);
  } catch (error) {
    check(error, { "load and inference completed": () => false });
    throw error;
  }
}

export function teardown(data) {}
