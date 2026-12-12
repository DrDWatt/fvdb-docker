# Reality Engine — DGX Spark / GB10 Deployment Guide

Version 1.0.0 · December 2026 · for the WWT Advanced Technology Center (AI Proving Ground)

## Overview

Reality Engine is a Gaussian-splatting platform: a browser viewer for large 3D Gaussian splat scenes (SuperSplat,
port 8086) with AI functions — SAM3 segmentation, RAG chat about a scene (Ask AI), metadata and document
uploads, a web crawler, GARField 3D extraction and TRELLIS.2 image-to-3D mesh reconstruction.

It is delivered as **three Helm charts**, one per configuration, for an **NVIDIA DGX Spark** (GB10 Grace
Blackwell, arm64, 128 GB unified CPU+GPU memory, one GPU) running Kubernetes:

| Configuration | Chart | What users can do |
|---------------|-------|-------------------|
| 1 — View only | `reality-engine-view` | Navigate splats (orbit / fly / zoom), pick models, play the flythrough, export a 30 s H.264 MP4 |
| 2 — Analyze | `reality-engine-analyze` | 1 + upload/delete PLYs, SAM3 segmentation, Ask AI (RAG), metadata and document uploads, web crawler |
| 3 — Reconstruct | `reality-engine-reconstruct` | 2 + GARField 3D extraction and TRELLIS.2 mesh reconstruction |

Functions outside a configuration are hidden in the viewer and disabled on the server. Cosmos 3 measurement,
ArtiFixer3D+, the Isaac Sim / Isaac Lab / Isaac viewer services and the :8085 fVDB viewer are not part of any
configuration.

## Package contents

| Document / file | Content |
|-----------------|---------|
| `doc/DGX-SPARK-DEPLOYMENT.md` | This guide |
| `doc/HELM-INSTALL.md` | Step-by-step installation, configuration reference, troubleshooting, memory budget |
| `doc/architecture.md` | Architecture: the three configurations and the development stack |
| `deploy/helm/` | Charts: `reality-engine-lib` (shared templates/defaults) + one chart per configuration |
| `deploy/images/` | Release image Dockerfiles and `build-and-push.sh` |
| ECR charts | `oci://172176423313.dkr.ecr.us-east-1.amazonaws.com/reality-engine-charts/<chart>` `1.0.0` |
| ECR images | `172176423313.dkr.ecr.us-east-1.amazonaws.com/reality-engine:<component>-1.0.0` |

## Prerequisites

### Hardware
- **NVIDIA DGX Spark** (GB10) — 128 GB unified memory shared by CPU and GPU
- **Storage**: ~75 GB for the configuration 3 images + splat files (0.2–2.5 GB per scene)
- **Network**: the splat file is downloaded by each viewer's browser — a 2.4 GB scene takes ~40 s at 1 Gb/s and
  ~40 min at 8 Mb/s. Wired Ethernet to the presenting laptop is recommended for demos.

### Software
- **DGX OS / Ubuntu 24.04 arm64** with the NVIDIA driver and NVIDIA Container Toolkit (preinstalled on DGX Spark)
- **Kubernetes 1.27+** single node — examples use **k3s** with the `nvidia` RuntimeClass
- **Helm** 3.8+ or 4.x, **kubectl**
- **AWS CLI v2** with read access to the ECR repositories (credentials from the Reality Engine team)

## Quick start

Full detail in [HELM-INSTALL.md](HELM-INSTALL.md).

```bash
export REGISTRY=172176423313.dkr.ecr.us-east-1.amazonaws.com

# 1. Kubernetes with the NVIDIA runtime (k3s) — HELM-INSTALL.md § 1.1
curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION=v1.33.6+k3s1 sh -
kubectl get runtimeclass nvidia      # create it if missing (HELM-INSTALL.md § 1.1)

# 2. Namespace + ECR pull secret (refresh every 12 h before installs/upgrades)
kubectl create namespace reality-engine
kubectl -n reality-engine create secret docker-registry ecr-pull --docker-server=$REGISTRY \
  --docker-username=AWS --docker-password="$(aws ecr get-login-password --region us-east-1)"

# 3. Helm registry login
aws ecr get-login-password --region us-east-1 | helm registry login --username AWS --password-stdin $REGISTRY

# 4. Install ONE configuration (release name "re" keeps the splat volume when switching)
helm install re oci://$REGISTRY/reality-engine-charts/reality-engine-view --version 1.0.0 -n reality-engine
#   or reality-engine-analyze / reality-engine-reconstruct

# 5. Wait, add a splat, open the viewer
kubectl -n reality-engine get pods -w
POD=$(kubectl -n reality-engine get pod -l app.kubernetes.io/component=viewer -o name)
kubectl -n reality-engine cp scene.ply ${POD#pod/}:/app/splat-models/scene.ply
# Browser: http://<spark-ip>:30086/?model=scene.ply
```

Verify: `kubectl -n reality-engine exec deploy/re-viewer -- curl -s localhost:8086/health` shows
`"status":"healthy"` and the configuration's `profile`.

## Service access

| Service | URL | Configuration |
|---------|-----|---------------|
| Viewer | `http://<spark-ip>:30086/` (one splat per tab: `/?model=<file>.ply`) | 1, 2, 3 |
| Viewer API docs | `http://<spark-ip>:30086/api` | 1, 2, 3 |
| TRELLIS.2 viewer / API | `http://<spark-ip>:30813/viewer/<job>`, `/api` | 3 |

All other services are internal (ClusterIP).

## ECR image tags (linux/arm64)

Repository: `172176423313.dkr.ecr.us-east-1.amazonaws.com/reality-engine`

| Tag | Component | Download (compressed) | Configurations |
|-----|-----------|------|----------------|
| `viewer-1.0.0` | SuperSplat viewer :8086 (SAM3, GARField extraction, RAG, crawler client) | 14 GB | 1, 2, 3 |
| `rendering-1.0.0` | PLY model service :8001 (model documents) | 0.15 GB | 2, 3 |
| `ollama-1.0.0` | Ollama 0.16.2 + nemotron-mini | 5.8 GB | 2, 3 |
| `blueprints-api-1.0.0` | Splat Blueprints API :8000 (web crawler, RAG references) | 0.1 GB | 2, 3 |
| `mongo-7.0.15` | MongoDB 7.0.15 | 0.25 GB | 2, 3 |
| `trellis-1.0.0` | TRELLIS.2 :8013 (512 pipeline, memory-budgeted) | 27.8 GB | 3 |

Total download: configuration 1 ~14 GB, 2 ~20 GB, 3 ~48 GB (on disk after extraction: ~20 / ~30 / ~67 GB).

## Memory (128 GB unified)

CPU and GPU share the same memory: a GPU job that runs it out can make the whole Spark unresponsive. The charts
set memory limits on every component, and TRELLIS.2 checks free memory before loading and generating, caps
PyTorch at 24 GB and stops a job if the system falls below 12 GB free. Measured TRELLIS.2 job: 4 min, 34 GB
free at the lowest point. Run configuration 3 without other large GPU services (e.g. vLLM).
See [HELM-INSTALL.md § 8](HELM-INSTALL.md#8-memory-budget-dgx-spark-128-gb-unified-cpugpu-memory).

## Maintenance

```bash
kubectl -n reality-engine get pods                              # status
kubectl -n reality-engine logs deploy/re-viewer --tail 100      # logs (viewer|rendering|ollama|blueprints|mongo|trellis)
kubectl -n reality-engine rollout restart deploy/re-viewer      # restart one component
helm upgrade re oci://$REGISTRY/reality-engine-charts/<chart> --version <new> -n reality-engine
helm uninstall re -n reality-engine                             # keeps the data volumes
```

## Troubleshooting (short)

| Symptom | Fix |
|---------|-----|
| `ImagePullBackOff` | ECR token expired — refresh `ecr-pull`, delete the pod |
| GPU pod fails with `no runtime for "nvidia"` | Create the `nvidia` RuntimeClass / configure the NVIDIA Container Toolkit for containerd |
| Black canvas with "Downloading … ETA" | The browser is still downloading the splat; wait or use a faster network |
| A function is missing in the viewer | It is not part of the installed configuration (`profile` in `/health`) |
| TRELLIS job "Not enough free memory" | Stop other GPU services and resubmit |

More: [HELM-INSTALL.md § 7](HELM-INSTALL.md#7-troubleshooting).

---

## Appendix — development stack (docker compose)

The Reality Engine team's Spark runs the full development stack with docker compose
(`docker-compose.master.yml`, `docker-compose.workflow.yml`; architecture in
[architecture.md § 2](architecture.md#2-development-stack-on-the-reality-engine-spark-docker-compose)).
It includes services not shipped to ATC (training / COLMAP pipeline, Cosmos 3, ArtiFixer3D+, Isaac). The
viewer runs there with `VIEWER_PROFILE=full`; set `VIEWER_PROFILE` to `view`, `analyze` or `reconstruct`
in `docker-compose.workflow.yml` to reproduce an ATC configuration locally:

```bash
git clone https://github.com/DrDWatt/fvdb-docker.git && cd fvdb-docker
docker compose -f docker-compose.master.yml up -d trellis-service rendering-service ollama
docker compose -f docker-compose.workflow.yml up -d supersplat-viewer
curl -s localhost:8086/health
```
