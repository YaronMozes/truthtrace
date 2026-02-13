# Kubernetes Deployment (Optional)

These manifests show a production-style deployment path:

- `api-deployment.yaml`: API deployment with readiness/liveness probes
- `api-service.yaml`: cluster-internal service for API
- `collector-cronjob.yaml`: scheduled ingestion every 15 minutes
- `kustomization.yaml`: wires the resources and generates a configmap from `sources/sources.yaml`

## Prerequisites

1. A Kubernetes cluster.
2. Images available in your registry (`truthtrace-api`, `truthtrace/ingestor`).
3. A Postgres instance reachable from the cluster.
4. Secret `truthtrace-db` in namespace `truthtrace` with keys:
   - `host`
   - `port`
   - `database`
   - `user`
   - `password`

## Apply

```bash
kubectl apply -k k8s
```

## Verify

```bash
kubectl -n truthtrace get pods
kubectl -n truthtrace get cronjob truthtrace-collector
kubectl -n truthtrace logs deploy/truthtrace-api --tail=100
```
