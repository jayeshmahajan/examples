# TensorFlow Model Serving on Kubernetes

## Purpose / What You'll Learn

This example demonstrates how to deploy a TensorFlow model for inference using [TensorFlow Serving](https://github.com/tensorflow/serving) on Kubernetes. You will learn how to:

- Serve a SavedModel export with TensorFlow Serving
- Mount a model directory from a PersistentVolume
- Expose the inference endpoint using a ClusterIP `Service`
- Optionally expose the endpoint externally with an `Ingress`
- Send a sample prediction request to the model

## Table of Contents

- [Prerequisites](#prerequisites)
- [Quick Start / TL;DR](#quick-start--tldr)
- [Detailed Steps & Explanation](#detailed-steps--explanation)
- [Verification / Seeing it Work](#verification--seeing-it-work)
- [Configuration Customization](#configuration-customization)
- [Cleanup](#cleanup)
- [Further Reading / Next Steps](#further-reading--next-steps)

## Prerequisites

- A Kubernetes cluster. Last validated Kubernetes version: <KUBERNETES_VERSION>
- `kubectl` configured to communicate with the cluster
- `curl` for sending test requests
- For local testing, a node filesystem path (`/mnt/models/my_model`) you can populate with a TensorFlow SavedModel export (`hostPath` volumes are tied to a single node). In multi-node or production clusters, use shared or persistent storage bound with a PersistentVolumeClaim instead.
- Optional: an Ingress controller such as `ingress-nginx` if you want to access the model through `ingress.yaml`. You do not need Ingress to verify the example.

## Quick Start / TL;DR

Make sure `/mnt/models/my_model` on the node already contains a valid SavedModel export in version subdirectory `1` (see [PersistentVolume and model files](#1-persistentvolume-and-model-files)). Then apply the manifests:

```shell
kubectl apply -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/pv.yaml
kubectl apply -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/pvc.yaml
kubectl apply -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/deployment.yaml
kubectl apply -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/service.yaml
```

To optionally apply the `Ingress` as well:

```shell
kubectl apply -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/ingress.yaml
```

## Detailed Steps & Explanation

### 1. PersistentVolume and model files

`pv.yaml` defines a static `hostPath` [PersistentVolume](https://kubernetes.io/docs/concepts/storage/persistent-volumes/) pointing to `/mnt/models/my_model` on the node, and `pvc.yaml` binds to it with `ReadOnlyMany` access. The Deployment mounts this volume read-only, so TensorFlow Serving only needs read permission on the model files.

TensorFlow Serving expects versioned model subdirectories (`1`, `2`, ...) containing a `saved_model.pb` file and `variables/` directory. Before starting the Deployment, export or place a SavedModel matching `--model_name=my_model` into that directory on the node:

```text
/mnt/models/my_model/
└── 1/
    ├── saved_model.pb
    └── variables/
```

See the [TensorFlow SavedModel guide](https://www.tensorflow.org/guide/saved_model) for how to export a model. If the directory is empty, TensorFlow Serving starts without loading a model and prediction requests will fail.

### 2. Deployment

`deployment.yaml` creates a [Deployment](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) running `tensorflow/serving:2.19.0` with these arguments:

- `--model_name=my_model`: the model name used in REST and gRPC paths.
- `--model_base_path=/models/my_model`: where the model volume is mounted inside the container.
- `--port=8500` and `--rest_api_port=8501`: gRPC and REST ports, respectively.

The `my-model-pvc` claim is mounted at `/models/my_model`.

### 3. Service

`service.yaml` creates a `ClusterIP` [Service](https://kubernetes.io/docs/concepts/services-networking/service/) named `tf-serving` with two ports:

- `grpc` on port `8500` (targetPort `8500`)
- `rest` on port `8501` (targetPort `8501`)

### 4. Optional Ingress

`ingress.yaml` creates an [Ingress](https://kubernetes.io/docs/concepts/services-networking/ingress/) that rewrites requests matching `/tf(/|$)(.*)` and forwards them to `tf-serving:8501`. With the default `nginx.ingress.kubernetes.io/rewrite-target: /$2` annotation, an external request to `/tf/v1/models/my_model:predict` is forwarded to `/v1/models/my_model:predict`.

The provided `ingress.yaml` matches requests on any host. If you want to restrict it to a specific domain, add a `host` field under `spec.rules` and adjust your test URL accordingly.

## Verification / Seeing it Work

Wait for the Deployment to become available and check the pod logs:

```shell
kubectl rollout status deployment/tf-serving --timeout=300s
kubectl get pods -l app=tf-serving
kubectl logs deployment/tf-serving
```

For local verification without an Ingress controller, forward the Service's REST port to your machine:

```shell
kubectl port-forward service/tf-serving 8501:8501
```

In a second terminal, send a prediction request. Replace the `instances` payload below with input matching your model's input signature:

```shell
curl -X POST http://localhost:8501/v1/models/my_model:predict \
  -H "Content-Type: application/json" \
  -d '{"instances": [[1.0, 2.0, 5.0]]}'
```

A successful response returns JSON with a `predictions` field. The exact values depend on the model you served:

```json
{
  "predictions": []
}
```

If you applied `ingress.yaml` and have an Ingress controller, you can also test through Ingress (replacing `<YOUR_INGRESS_HOST>` with your host or IP):

```shell
curl -X POST http://<YOUR_INGRESS_HOST>/tf/v1/models/my_model:predict \
  -H "Content-Type: application/json" \
  -d '{"instances": [[1.0, 2.0, 5.0]]}'
```

## Configuration Customization

- Update `--model_name` and `--model_base_path` in `deployment.yaml` to serve a different model name or path.
- Add `resources` requests and limits (CPU and memory) to the container in `deployment.yaml` to match your model's resource profile and your cluster's capacity.
- For multi-node clusters, replace the `hostPath` PV with shared or persistent network storage provisioned through a PersistentVolumeClaim (for example, NFS or a CSI storage class).

## Cleanup

Remove the resources you applied:

```shell
kubectl delete -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/ingress.yaml
kubectl delete -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/service.yaml
kubectl delete -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/deployment.yaml
kubectl delete -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/pvc.yaml
kubectl delete -f https://raw.githubusercontent.com/kubernetes/examples/refs/heads/master/AI/model-serving-tensorflow/pv.yaml
```

If you did not apply `ingress.yaml`, `kubectl` will simply report that Ingress is not found; the remaining resources are removed. Because the PV uses `persistentVolumeReclaimPolicy: Retain` and `hostPath`, model files on the node are not deleted by cleanup.

## Further Reading / Next Steps

- [TensorFlow Serving GitHub repository](https://github.com/tensorflow/serving)
- [TensorFlow Serving REST API Reference](https://www.tensorflow.org/tfx/serving/api_rest)
- [TensorFlow SavedModel guide](https://www.tensorflow.org/guide/saved_model)
- [Kubernetes Persistent Volumes](https://kubernetes.io/docs/concepts/storage/persistent-volumes/)
- [Kubernetes Ingress Controllers](https://kubernetes.io/docs/concepts/services-networking/ingress-controllers/)
