{{/*
Default values for every Reality Engine chart. Each chart's values.yaml overrides only what differs
(tier, enabled components, storage, ports). Full reference: doc/HELM-INSTALL.md.
Images are linux/arm64 for the NVIDIA DGX Spark (GB10, 128 GB unified memory, one GPU).
*/}}
{{- define "re.defaults" -}}
global:
  imageRegistry: 172176423313.dkr.ecr.us-east-1.amazonaws.com/reality-engine
  imagePullPolicy: IfNotPresent
  imagePullSecrets:
    - name: ecr-pull
  nodeSelector:
    kubernetes.io/arch: arm64
  tolerations: []
  storageClass: ""            # "" = the cluster default StorageClass (k3s: local-path)
  gpu:
    # runtimeClass: GPU pods run with this RuntimeClass and share the Spark's single GPU (like docker compose).
    # resource:     GPU pods request nvidia.com/gpu: 1 (needs GPU Operator time-slicing for more than one).
    mode: runtimeClass
    runtimeClassName: nvidia
  hfTokenSecret: ""           # optional Secret with key HF_TOKEN (not needed: all model weights are baked in)

viewer:
  enabled: true
  profile: view               # view | analyze | reconstruct (cosmos measurement / ArtiFixer are never shipped)
  image: viewer-1.0.0
  gpu: false                  # SAM3 segmentation (analyze/reconstruct) needs the GPU
  service:
    type: NodePort
    port: 8086
    nodePort: 30086
  resources:
    requests: {cpu: "1", memory: 4Gi}
    limits: {memory: 32Gi}
  work:
    size: 50Gi                # segmentation masks, 3D extractions, exports

models:
  existingClaim: ""           # use an existing PVC holding the .ply splats
  hostPath: ""                # or a directory on the Spark (e.g. /data/reality-engine/models)
  size: 500Gi                 # otherwise a new PVC of this size
  keepOnUninstall: true       # helm uninstall keeps the models PVC

rendering:                    # model documents (Upload Info) used by Ask AI
  enabled: false
  image: rendering-1.0.0
  data:
    size: 5Gi                 # uploaded model documents + model metadata (kept on uninstall)
  resources:
    requests: {cpu: 250m, memory: 512Mi}
    limits: {memory: 4Gi}

ollama:                       # Ask AI (RAG chat); nemotron-mini is baked into the image
  enabled: false
  image: ollama-1.0.0
  model: nemotron-mini
  gpu: true
  resources:
    requests: {cpu: "1", memory: 4Gi}
    limits: {memory: 16Gi}

blueprints:                   # web crawler + RAG reference store (Splat Blueprints API) and its MongoDB
  enabled: false
  image: blueprints-api-1.0.0
  project: reality-engine
  data:
    size: 20Gi
  resources:
    requests: {cpu: 250m, memory: 512Mi}
    limits: {memory: 4Gi}
  mongo:
    image: mongo-7.0.15
    size: 20Gi
    resources:
      requests: {cpu: 250m, memory: 512Mi}
      limits: {memory: 2Gi}

trellis:                      # TRELLIS.2 image-to-3D mesh reconstruction
  enabled: false
  image: trellis-1.0.0
  gpu: true
  service:
    type: NodePort            # the viewer's "View 3D" link opens <viewer host>:<nodePort>/viewer/<job>
    nodePort: 30813           # service port is 8013
  outputs:
    size: 20Gi
  resources:
    requests: {cpu: "2", memory: 16Gi}
    limits: {memory: 48Gi}    # memory budget that keeps the Spark responsive (see trellis_service.py)
  env: {}                     # e.g. TRELLIS_PIPELINE_TYPE: 1024_cascade (only with no other GPU service)
{{- end -}}

{{/* Chart values merged over the defaults. */}}
{{- define "re.values" -}}
{{- toYaml (mergeOverwrite (include "re.defaults" . | fromYaml) (deepCopy .Values)) -}}
{{- end -}}
