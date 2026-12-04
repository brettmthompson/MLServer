# Copyright 2026 The KServe Authors.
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
"""KServe Predictive Server Production Deployment Topology on Kubernetes."""

import os

from diagrams import Cluster, Diagram, Edge
from diagrams.k8s.compute import Pod, Deployment
from diagrams.k8s.network import Service, Ingress
from diagrams.k8s.storage import PersistentVolumeClaim as PVC
from diagrams.k8s.podconfig import ConfigMap
from diagrams.onprem.monitoring import Prometheus, Grafana
from diagrams.onprem.client import Users
from diagrams.generic.storage import Storage

graph_attr = {
    "fontsize": "14",
    "bgcolor": "white",
    "pad": "0.8",
    "nodesep": "0.8",
    "ranksep": "1.2",
}

with Diagram(
    "KServe Predictive Server — Production Deployment Topology",
    filename=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "deployment_topology"
    ),
    show=False,
    direction="TB",
    graph_attr=graph_attr,
    outformat="png",
):
    clients = Users("Inference Clients")
    ingress = Ingress("Ingress /\nRoute")

    with Cluster("Kubernetes Cluster"):

        with Cluster("KServe Control Plane"):
            kserve = Deployment("KServe\nController")
            isvc = ConfigMap("InferenceService\nCRD")

        with Cluster("KServe Predictive Server Pod"):
            rest = Service("REST :8080")
            grpc = Service("gRPC :8081")
            metrics_svc = Service("Metrics :8082")

            with Cluster("KServe Predictive Server Container"):
                kserve_predictive_server = Pod(
                    "KServe Predictive Server\n(main process)"
                )

                with Cluster("Shipped Runtimes"):
                    sklearn = Pod("sklearn")
                    xgboost = Pod("xgboost")
                    lightgbm = Pod("lightgbm")
                    onnx = Pod("onnx")

        with Cluster("Storage"):
            model_pvc = PVC("Model Store\n(PVC)")
            s3 = Storage("S3 / MinIO\n(remote)")

        with Cluster("Observability"):
            prom = Prometheus("Prometheus")
            grafana = Grafana("Grafana")

        with Cluster("Security"):
            allowlist = ConfigMap(
                "trusted-runtimes.json\n(/etc/kserve_predictive_server/)"
            )

    # Client → Ingress → Server
    clients >> Edge(label="HTTP / gRPC", color="#4A90D9") >> ingress
    ingress >> Edge(color="#4A90D9") >> rest
    ingress >> Edge(color="#4A90D9") >> grpc

    # Services → KServe Predictive Server
    rest >> Edge(color="#2C5F8A") >> kserve_predictive_server
    grpc >> Edge(color="#2C5F8A") >> kserve_predictive_server

    # KServe Predictive Server → Runtimes
    kserve_predictive_server >> Edge(color="#7ED321", style="dashed") >> sklearn
    kserve_predictive_server >> Edge(color="#7ED321", style="dashed") >> xgboost
    kserve_predictive_server >> Edge(color="#7ED321", style="dashed") >> lightgbm
    kserve_predictive_server >> Edge(color="#7ED321", style="dashed") >> onnx

    # KServe Predictive Server → Storage
    (
        kserve_predictive_server
        >> Edge(label="load artifacts", color="#F5A623")
        >> model_pvc
    )
    (
        kserve_predictive_server
        >> Edge(label="fetch remote", color="#F5A623", style="dashed")
        >> s3
    )

    # Observability
    prom >> Edge(label="scrape :8082", color="#D0021B") >> metrics_svc
    metrics_svc >> Edge(color="#D0021B") >> kserve_predictive_server
    prom >> Edge(color="#D0021B") >> grafana

    # KServe
    kserve >> Edge(label="reconcile", color="#8B572A", style="dotted") >> isvc
    (
        isvc
        >> Edge(label="manage pod", color="#8B572A", style="dotted")
        >> kserve_predictive_server
    )

    # Security
    (
        allowlist
        >> Edge(label="mount", color="#BD10E0", style="dotted")
        >> kserve_predictive_server
    )

    # Response path
    kserve_predictive_server >> Edge(color="#7ED321", style="dashed") >> rest
    rest >> Edge(color="#7ED321", style="dashed") >> ingress
    ingress >> Edge(color="#7ED321", style="dashed") >> clients
