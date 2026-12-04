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
import http from "k6/http";

function checkResponse(res) {
  check(res, {
    "is status 200": (r) => r.status === 200,
  });
}

export class RestClient {
  constructor() {
    this.restHost = `http://${__ENV.KSERVE_PREDICTIVE_SERVER_HOST}:${__ENV.KSERVE_PREDICTIVE_SERVER_HTTP_PORT}`;
  }

  loadModel(name) {
    const res = http.post(`${this.restHost}/v2/repository/models/${name}/load`);

    checkResponse(res);
    return res;
  }

  unloadModel(name) {
    const res = http.post(
      `${this.restHost}/v2/repository/models/${name}/unload`
    );

    checkResponse(res);
    return res;
  }

  infer(name, payload) {
    const headers = { "Content-Type": "application/json" };
    const res = http.post(
      `${this.restHost}/v2/models/${name}/infer`,
      JSON.stringify(payload),
      { headers }
    );

    checkResponse(res);
    return res;
  }
}
