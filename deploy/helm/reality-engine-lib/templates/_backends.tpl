{{/* Backends of the analyze / reconstruct tiers. Each renders only when enabled. */}}

{{/* A single-replica Deployment. Args: component, image, port, gpu, resources, env (list), probePath (or tcp),
     mounts (list), volumes (list), securityContext. */}}
{{- define "re.deployment" -}}
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "re.name" . }}
  labels:
    {{- include "re.labels" . | nindent 4 }}
spec:
  replicas: 1
  strategy: {type: Recreate}
  selector:
    matchLabels:
      {{- include "re.selector" . | nindent 6 }}
  template:
    metadata:
      labels:
        {{- include "re.labels" . | nindent 8 }}
    spec:
      {{- include "re.podCommon" . | nindent 6 }}
      {{- with .securityContext }}
      securityContext:
        {{- toYaml . | nindent 8 }}
      {{- end }}
      containers:
        - name: {{ .component }}
          image: {{ include "re.image" . }}
          imagePullPolicy: {{ .v.global.imagePullPolicy }}
          {{- if or .env .gpu }}
          env:
            {{- with .env }}
            {{- toYaml . | nindent 12 }}
            {{- end }}
            {{- include "re.gpuEnv" . | nindent 12 }}
          {{- end }}
          ports:
            - name: http
              containerPort: {{ .port }}
          {{- $probe := dict "tcpSocket" (dict "port" "http") }}
          {{- if .probePath }}{{ $probe = dict "httpGet" (dict "path" .probePath "port" "http") }}{{ end }}
          startupProbe:
            {{- toYaml $probe | nindent 12 }}
            periodSeconds: 5
            failureThreshold: 60
          readinessProbe:
            {{- toYaml $probe | nindent 12 }}
            periodSeconds: 10
          livenessProbe:
            {{- toYaml $probe | nindent 12 }}
            periodSeconds: 30
            timeoutSeconds: 10
            failureThreshold: 5
          resources:
            {{- include "re.resources" . | nindent 12 }}
          {{- with .mounts }}
          volumeMounts:
            {{- toYaml . | nindent 12 }}
          {{- end }}
      {{- with .volumes }}
      volumes:
        {{- toYaml . | nindent 8 }}
      {{- end }}
{{- end -}}

{{/* PLY model service: per-model documents (Upload Info) for Ask AI; shares the models volume. */}}
{{- define "re.rendering" -}}
{{- if .v.rendering.enabled -}}
{{- $data := printf "%s-rendering-data" .root.Release.Name -}}
{{- $c := merge (dict "component" "rendering" "image" .v.rendering.image "port" 8001 "gpu" false
      "resources" .v.rendering.resources "probePath" "/health"
      "mounts" (list (dict "name" "models" "mountPath" "/app/models")
                     (dict "name" "data" "mountPath" "/app/summaries" "subPath" "summaries")
                     (dict "name" "data" "mountPath" "/app/metadata" "subPath" "metadata"))
      "volumes" (append (include "re.modelsVolume" . | fromYamlArray)
                        (dict "name" "data" "persistentVolumeClaim" (dict "claimName" $data)))) . -}}
{{ include "re.pvc" (merge (dict "name" $data "size" .v.rendering.data.size "keep" true) $c) }}
---
{{ include "re.deployment" $c }}
---
{{ include "re.service" $c }}
---
{{ end -}}
{{- end -}}

{{/* Ollama with nemotron-mini baked into the image (Ask AI). */}}
{{- define "re.ollama" -}}
{{- if .v.ollama.enabled -}}
{{- $c := merge (dict "component" "ollama" "image" .v.ollama.image "port" 11434 "gpu" .v.ollama.gpu
      "resources" .v.ollama.resources "probePath" "/"
      "env" (list (dict "name" "OLLAMA_HOST" "value" "0.0.0.0:11434") (dict "name" "OLLAMA_KEEP_ALIVE" "value" "10m"))) . -}}
{{ include "re.deployment" $c }}
---
{{ include "re.service" $c }}
---
{{ end -}}
{{- end -}}

{{/* Splat Blueprints API (web crawler + RAG references), its MongoDB and the viewer's service token. */}}
{{- define "re.blueprints" -}}
{{- if .v.blueprints.enabled -}}
{{- $root := .root -}}
{{- $secretName := printf "%s-blueprints-token" $root.Release.Name -}}
{{- $existing := lookup "v1" "Secret" $root.Release.Namespace $secretName -}}
{{- $token := "" -}}
{{- if and $existing $existing.data (hasKey $existing.data "token") -}}
{{- $token = index $existing.data "token" | b64dec -}}
{{- else -}}
{{- $token = randAlphaNum 48 -}}
{{- end -}}
{{- $identities := dict $token (dict "actor" "supersplat-viewer" "projects" (list .v.blueprints.project) "roles" (list "editor")) -}}
apiVersion: v1
kind: Secret
metadata:
  name: {{ $secretName }}
  labels:
    {{- include "re.labels" (merge (dict "component" "blueprints") .) | nindent 4 }}
type: Opaque
stringData:
  token: {{ $token | quote }}
  service-tokens.json: {{ toJson $identities | quote }}
---
{{- $m := merge (dict "component" "mongo" "image" .v.blueprints.mongo.image "port" 27017 "gpu" false
      "resources" .v.blueprints.mongo.resources "probePath" ""
      "mounts" (list (dict "name" "data" "mountPath" "/data/db"))
      "volumes" (list (dict "name" "data" "persistentVolumeClaim" (dict "claimName" (printf "%s-mongo-data" $root.Release.Name))))) . }}
{{ include "re.pvc" (merge (dict "name" (printf "%s-mongo-data" $root.Release.Name) "size" .v.blueprints.mongo.size "keep" true) $m) }}
---
{{ include "re.deployment" $m }}
---
{{ include "re.service" $m }}
---
{{- $b := merge (dict "component" "blueprints" "image" .v.blueprints.image "port" 8000 "gpu" false
      "resources" .v.blueprints.resources "probePath" "/health"
      "securityContext" (dict "runAsUser" 1000 "runAsGroup" 1000 "fsGroup" 1000)
      "env" (list
        (dict "name" "MONGO_URI" "value" (printf "mongodb://%s-mongo:27017" $root.Release.Name))
        (dict "name" "MONGO_DB" "value" "reality_engine")
        (dict "name" "DATA_ROOT" "value" "/data")
        (dict "name" "BLUEPRINT_TOKENS_FILE" "value" "/run/secrets/service_tokens")
        (dict "name" "PLY_SERVICE_URL" "value" (include "re.url" (dict "root" $root "component" "rendering" "port" 8001))))
      "mounts" (list (dict "name" "data" "mountPath" "/data")
                     (dict "name" "tokens" "mountPath" "/run/secrets/service_tokens" "subPath" "service-tokens.json" "readOnly" true))
      "volumes" (list (dict "name" "data" "persistentVolumeClaim" (dict "claimName" (printf "%s-blueprints-data" $root.Release.Name)))
                      (dict "name" "tokens" "secret" (dict "secretName" $secretName)))) . }}
{{ include "re.pvc" (merge (dict "name" (printf "%s-blueprints-data" $root.Release.Name) "size" .v.blueprints.data.size "keep" true) $b) }}
---
{{ include "re.deployment" $b }}
---
{{ include "re.service" $b }}
---
{{ end -}}
{{- end -}}

{{/* TRELLIS.2 image-to-3D: memory-budgeted service (fails a job instead of freezing the Spark). */}}
{{- define "re.trellis" -}}
{{- if .v.trellis.enabled -}}
{{- $root := .root -}}
{{- $env := list -}}
{{- range $k, $val := .v.trellis.env -}}
{{- $env = append $env (dict "name" $k "value" (toString $val)) -}}
{{- end -}}
{{- $c := merge (dict "component" "trellis" "image" .v.trellis.image "port" 8013 "gpu" .v.trellis.gpu
      "type" .v.trellis.service.type "nodePort" .v.trellis.service.nodePort
      "resources" .v.trellis.resources "probePath" "/health" "env" $env
      "mounts" (list (dict "name" "outputs" "mountPath" "/app/outputs") (dict "name" "cache" "mountPath" "/app/cache")
                     (dict "name" "shm" "mountPath" "/dev/shm"))
      "volumes" (list (dict "name" "outputs" "persistentVolumeClaim" (dict "claimName" (printf "%s-trellis-outputs" $root.Release.Name)))
                      (dict "name" "cache" "emptyDir" (dict))
                      (dict "name" "shm" "emptyDir" (dict "medium" "Memory" "sizeLimit" "8Gi")))) . -}}
{{ include "re.pvc" (merge (dict "name" (printf "%s-trellis-outputs" $root.Release.Name) "size" .v.trellis.outputs.size "keep" true) $c) }}
---
{{ include "re.deployment" $c }}
---
{{ include "re.service" $c }}
---
{{ end -}}
{{- end -}}

{{/* Everything a chart renders: viewer + the enabled backends. */}}
{{- define "re.all" -}}
{{- $v := include "re.values" . | fromYaml -}}
{{- $ctx := dict "root" . "v" $v -}}
{{- if not (has $v.viewer.profile (list "view" "analyze" "reconstruct")) -}}
{{- fail (printf "viewer.profile must be view, analyze or reconstruct (got %q)" $v.viewer.profile) -}}
{{- end -}}
{{ include "re.viewer" $ctx }}
---
{{ include "re.rendering" $ctx }}
{{ include "re.ollama" $ctx }}
{{ include "re.blueprints" $ctx }}
{{ include "re.trellis" $ctx }}
{{- end -}}
