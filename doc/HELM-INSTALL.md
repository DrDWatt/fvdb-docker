# Reality Engine — Helm Installation on an NVIDIA DGX Spark

Three Helm charts deploy the Reality Engine Gaussian-splat viewer (SuperSplat, port 8086) on a single
**NVIDIA DGX Spark** (GB10 Grace Blackwell, 128 GB unified memory, one GPU, arm64) running Kubernetes.
Each chart is one configuration; the viewer shows only that configuration's functions and the hidden ones are
also disabled on the server (their APIs answer 404).

| Chart | Configuration | Viewer functions | Components |
|-------|---------------|------------------|------------|
| `reality-engine-view` | 1 — View only | Navigation (orbit / fly / zoom), model picker, flythrough playback, 30 s H.264 MP4 export | viewer (no GPU) |
| `reality-engine-analyze` | 2 — Analyze | 1 + PLY upload/delete and orientation fix, SAM3 text segmentation, Ask AI (RAG chat), object/model metadata and document uploads (Upload Info), web crawler | viewer (GPU), rendering, ollama (GPU), blueprints API + MongoDB |
| `reality-engine-reconstruct` | 3 — Reconstruct | 2 + GARField 3D extraction, TRELLIS.2 image-to-3D mesh (GLB) | 2 + trellis (GPU) |

Not included in any chart: Cosmos 3 measurement, ArtiFixer3D+, Isaac Sim / Isaac Lab / Isaac viewer, the
training / COLMAP pipeline and the :8085 fVDB viewer.

Charts: `oci://172176423313.dkr.ecr.us-east-1.amazonaws.com/reality-engine-charts/<chart>` version `1.0.0`.
Images: `172176423313.dkr.ecr.us-east-1.amazonaws.com/reality-engine:<component>-1.0.0` (linux/arm64).
Sources: `deploy/helm/` (charts), `deploy/images/` (image build) in https://github.com/DrDWatt/fvdb-docker.

---

## 1. Prerequisites

| Item | Requirement |
|------|-------------|
| Hardware | DGX Spark (GB10), DGX OS / Ubuntu 24.04 arm64, NVIDIA driver 580+ and NVIDIA Container Toolkit (preinstalled) |
| Disk | ~75 GB for images (configuration 3) + splat files (a large scene is 0.2–2.5 GB) |
| Kubernetes | 1.27+ single node; examples use **k3s** |
| Tools | `kubectl`, `helm` 3.8+ or 4.x, AWS CLI v2 with read access to the ECR repositories above |
| Network | Browser access to the Spark on TCP 30086 (viewer) and, for configuration 3, 30813 (TRELLIS viewer) |

GPU memory is shared with the CPU (unified memory). Stop other large GPU workloads (e.g. vLLM) before using
configuration 3; see section 8.

### 1.1 Kubernetes (k3s) with the NVIDIA runtime

```bash
# Install k3s (pin a version your site has validated)
curl -sfL https://get.k3s.io | INSTALL_K3S_VERSION=v1.33.6+k3s1 sh -
sudo k3s kubectl get nodes
mkdir -p ~/.kube && sudo k3s kubectl config view --raw > ~/.kube/config && chmod 600 ~/.kube/config

# k3s detects the NVIDIA Container Toolkit and registers the "nvidia" containerd runtime.
# GPU pods select it through a RuntimeClass named "nvidia":
kubectl get runtimeclass nvidia || kubectl apply -f - <<'EOF'
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: nvidia
handler: nvidia
EOF

# Check that a pod sees the GPU
kubectl run gpu-check --rm -it --restart=Never --image=nvcr.io/nvidia/cuda:13.0.0-base-ubuntu24.04 \
  --overrides='{"spec":{"runtimeClassName":"nvidia"}}' --env=NVIDIA_VISIBLE_DEVICES=all -- nvidia-smi
```

The charts default to `global.gpu.mode: runtimeClass`: every GPU pod runs with the `nvidia` RuntimeClass
and shares the single GPU, as the docker-compose stack does. Clusters running the NVIDIA GPU Operator can use
`global.gpu.mode: resource` instead (pods request `nvidia.com/gpu: 1`); configurations 2 and 3 then need
GPU time-slicing because more than one pod uses the GPU.

### 1.2 Namespace and ECR pull secret

```bash
export AWS_REGION=us-east-1
export REGISTRY=172176423313.dkr.ecr.us-east-1.amazonaws.com
aws sts get-caller-identity            # credentials provided by the Reality Engine team

kubectl create namespace reality-engine
kubectl -n reality-engine create secret docker-registry ecr-pull \
  --docker-server=$REGISTRY --docker-username=AWS \
  --docker-password="$(aws ecr get-login-password --region $AWS_REGION)"
```

ECR tokens expire after 12 hours. Images are pulled once (`imagePullPolicy: IfNotPresent`), so the secret only
matters while pods pull. Refresh it before an install or upgrade:

```bash
kubectl -n reality-engine create secret docker-registry ecr-pull \
  --docker-server=$REGISTRY --docker-username=AWS \
  --docker-password="$(aws ecr get-login-password --region $AWS_REGION)" \
  --dry-run=client -o yaml | kubectl apply -f -
```

### 1.3 Helm access to the chart registry

```bash
aws ecr get-login-password --region $AWS_REGION | helm registry login --username AWS --password-stdin $REGISTRY
helm show values oci://$REGISTRY/reality-engine-charts/reality-engine-view --version 1.0.0
```

---

## 2. Install one configuration

Use the release name `re` for every configuration: the splat volume (`re-models`) is kept on uninstall and
reused when you switch configurations.

```bash
# 1 — View only
helm install re oci://$REGISTRY/reality-engine-charts/reality-engine-view --version 1.0.0 -n reality-engine

# 2 — Analyze
helm install re oci://$REGISTRY/reality-engine-charts/reality-engine-analyze --version 1.0.0 -n reality-engine

# 3 — Reconstruct
helm install re oci://$REGISTRY/reality-engine-charts/reality-engine-reconstruct --version 1.0.0 -n reality-engine
```

First start pulls the images (downloads: viewer 14 GB, trellis 28 GB, ollama 6 GB); follow it with
`kubectl -n reality-engine get pods -w`. All pods `Running` and `1/1 READY` = installed.

Switch configuration:

```bash
helm uninstall re -n reality-engine          # keeps every data volume (splats, documents, crawls, outputs)
helm install re oci://$REGISTRY/reality-engine-charts/reality-engine-analyze --version 1.0.0 -n reality-engine
```

Install from a checkout instead of the registry:

```bash
git clone https://github.com/DrDWatt/fvdb-docker.git && cd fvdb-docker
helm dependency build deploy/helm/reality-engine-analyze
helm install re deploy/helm/reality-engine-analyze -n reality-engine
```

---

## 3. Add splat (.ply) files

3D Gaussian splat PLYs (standard 3DGS layout; fVDB PLYs with trained cameras get a camera-path flythrough).

* Configurations 2 and 3: **⬆️ Upload** in the viewer.
* Any configuration, from a workstation:

  ```bash
  POD=$(kubectl -n reality-engine get pod -l app.kubernetes.io/instance=re,app.kubernetes.io/component=viewer -o name)
  kubectl -n reality-engine cp scene.ply ${POD#pod/}:/app/splat-models/scene.ply
  ```
* Or keep the files in a directory on the Spark: `--set models.hostPath=/data/reality-engine/models`.

---

## 4. Use

* Viewer: `http://<spark-ip>:30086/` — one splat per browser tab with `/?model=<file>.ply`. A large splat
  loads over the network once per browser (a 2.4 GB scene takes ~40 min at 1 MB/s; the overlay shows progress
  and ETA).
* Configuration 3: **🔮 Reconstruct** opens the result from `http://<spark-ip>:30813/viewer/<job>`.

Verify:

```bash
kubectl -n reality-engine exec deploy/re-viewer -- curl -s localhost:8086/health
# {"status":"healthy", ..., "profile":"analyze","features":["crawl","flythrough","metadata",...]}
```

---

## 5. Configuration reference

Set with `--set key=value` or `-f my-values.yaml`. Defaults live in the `reality-engine-lib` chart
(`deploy/helm/reality-engine-lib/templates/_defaults.tpl`).

| Key | Default | Meaning |
|-----|---------|---------|
| `global.imageRegistry` | `172176423313.dkr.ecr.us-east-1.amazonaws.com/reality-engine` | Image repository (tags `<component>-1.0.0`) |
| `global.imagePullSecrets` | `[{name: ecr-pull}]` | Pull secrets |
| `global.imagePullPolicy` | `IfNotPresent` | |
| `global.nodeSelector` | `kubernetes.io/arch: arm64` | Placement |
| `global.storageClass` | `""` (cluster default, k3s `local-path`) | StorageClass of all PVCs |
| `global.gpu.mode` | `runtimeClass` | `runtimeClass` (shared GPU) or `resource` (`nvidia.com/gpu: 1`) |
| `global.gpu.runtimeClassName` | `nvidia` | |
| `viewer.profile` | per chart | `view` / `analyze` / `reconstruct` |
| `viewer.gpu` | `false` (view), `true` (2, 3) | SAM3 runs on the GPU |
| `viewer.service.type` / `.nodePort` | `NodePort` / `30086` | Use `ClusterIP` behind your ingress |
| `viewer.resources` | req 1 CPU / 4 Gi, limit 32 Gi | |
| `viewer.work.size` | `50Gi` | Masks, extractions, exports |
| `models.hostPath` | `""` | Directory with the PLYs on the Spark |
| `models.existingClaim` | `""` | Existing PVC with the PLYs |
| `models.size` | `500Gi` | New PVC size (kept on uninstall: `models.keepOnUninstall`) |
| `rendering.enabled` / `.data.size` | `true` (2, 3) / `5Gi` | Model documents (Upload Info) for Ask AI, kept on uninstall |
| `ollama.enabled` / `.model` / `.gpu` | `true` / `nemotron-mini` / `true` (2, 3) | RAG chat LLM (baked into the image) |
| `blueprints.enabled` / `.project` | `true` / `reality-engine` (2, 3) | Web crawler and RAG references, with MongoDB |
| `trellis.enabled` | `true` (3) | TRELLIS.2 reconstruction |
| `trellis.service.nodePort` | `30813` | Port of the "View 3D" link |
| `trellis.resources` | req 2 CPU / 16 Gi, limit 48 Gi | Memory budget, see section 8 |
| `trellis.env` | `{}` | e.g. `TRELLIS_PIPELINE_TYPE: 1024_cascade`, `TRELLIS_TEXTURE_SIZE: "4096"` |
| `global.hfTokenSecret` | `""` | Optional Secret with key `HF_TOKEN` (weights are baked in; not needed) |

The viewer's service token for the blueprints API is generated at install (Secret `re-blueprints-token`)
and kept across upgrades.

Persistence: splats (`re-models`), viewer work files, model documents, crawled web documents (MongoDB and
blueprints data) and TRELLIS outputs are on PVCs kept by `helm uninstall`. SAM3 segmentation results, object
metadata typed in the viewer and the GARField extraction list are held in the viewer's memory and reset when
the viewer pod restarts.

---

## 6. Upgrade, uninstall

```bash
helm upgrade re oci://$REGISTRY/reality-engine-charts/reality-engine-analyze --version 1.0.1 -n reality-engine
helm uninstall re -n reality-engine
kubectl -n reality-engine delete pvc -l app.kubernetes.io/instance=re   # only to delete the data too
```

---

## 7. Troubleshooting

| Symptom | Check / fix |
|---------|-------------|
| `ImagePullBackOff` | ECR token expired: refresh `ecr-pull` (1.2), then `kubectl -n reality-engine delete pod <pod>` |
| GPU pod `CreateContainerError` / `no runtime for "nvidia"` | RuntimeClass `nvidia` missing or the NVIDIA Container Toolkit not configured for containerd (1.1) |
| Black viewer canvas, overlay "Downloading …" | The PLY is still downloading to the browser; wait (ETA shown) or use a faster network |
| Segmentation / Ask AI missing | Configuration 1 hides them (by design); check `profile` in `/health` |
| Ask AI "LLM not ready" | `kubectl -n reality-engine logs deploy/re-ollama`; first answer loads nemotron-mini (~2.7 GB) |
| TRELLIS job "Not enough free memory" / "Stopped to protect the Spark" | Free GPU memory (stop other GPU services) and resubmit; the service restarts itself |
| TRELLIS job stuck "Loading" > 10 min | The load watchdog fails it and restarts the pod (`/health` turns 503) |

Logs: `kubectl -n reality-engine logs deploy/re-<viewer|rendering|ollama|blueprints|mongo|trellis>`.

---

## 8. Memory budget (DGX Spark, 128 GB unified CPU+GPU memory)

| Component | Typical | Peak | Limit in chart |
|-----------|---------|------|----------------|
| viewer (SAM3 loaded on first segmentation, unloaded after 10 min idle) | 2 GB | ~10 GB | 32 Gi |
| ollama + nemotron-mini (unloaded after 10 min idle) | 0.5 GB | ~4 GB | 16 Gi |
| rendering, blueprints, MongoDB | < 1 GB each | | 4 / 4 / 2 Gi |
| trellis (512 pipeline, 2048 textures; unloaded after 10 min idle) | 0 | ~34 GB during a job | 48 Gi |

TRELLIS refuses to load with < 40 GB free, re-checks 16 GB before generating, caps PyTorch at 24 GB and kills
itself if the system drops below 12 GB free, so a job can fail but the Spark stays responsive. Higher quality
(`TRELLIS_PIPELINE_TYPE=1024_cascade`, 4096 textures, ~37 GB + load) is only safe with no other GPU service.

Licenses: SAM 3 weights (Meta SAM License, `LICENSE` in `/app/models/sam3` of the viewer image), TRELLIS.2
(MIT), DINOv3 mirror, BiRefNet, nemotron-mini (NVIDIA Open Model License), MongoDB (SSPL), Ollama (MIT).
