{{/* :8086 SuperSplat viewer: Deployment, Service, models + work PVCs. VIEWER_PROFILE hides/exposes features. */}}
{{- define "re.viewer" -}}
{{- $c := merge (dict "component" "viewer" "gpu" .v.viewer.gpu "image" .v.viewer.image) . -}}
{{- $models := printf "%s-models" .root.Release.Name -}}
{{- if and (not .v.models.existingClaim) (not .v.models.hostPath) }}
{{ include "re.pvc" (merge (dict "name" $models "size" .v.models.size "keep" .v.models.keepOnUninstall) $c) }}
---
{{- end }}
{{ include "re.pvc" (merge (dict "name" (printf "%s-viewer-work" .root.Release.Name) "size" .v.viewer.work.size "keep" true) $c) }}
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "re.name" $c }}
  labels:
    {{- include "re.labels" $c | nindent 4 }}
spec:
  replicas: 1
  strategy: {type: Recreate}
  selector:
    matchLabels:
      {{- include "re.selector" $c | nindent 6 }}
  template:
    metadata:
      labels:
        {{- include "re.labels" $c | nindent 8 }}
    spec:
      {{- include "re.podCommon" $c | nindent 6 }}
      containers:
        - name: viewer
          image: {{ include "re.image" $c }}
          imagePullPolicy: {{ .v.global.imagePullPolicy }}
          env:
            - name: VIEWER_PROFILE
              value: {{ .v.viewer.profile | quote }}
            - name: VIEWER_PORT
              value: "8086"
            - name: MODEL_DIR
              value: /app/splat-models
            - name: SAM3_MODEL_DIR
              value: /app/models/sam3
            {{- if .v.rendering.enabled }}
            - name: MODEL_SERVICE_URL
              value: {{ include "re.url" (dict "root" .root "component" "rendering" "port" 8001) }}
            {{- end }}
            {{- if .v.ollama.enabled }}
            - name: OLLAMA_URL
              value: {{ include "re.url" (dict "root" .root "component" "ollama" "port" 11434) }}
            - name: OLLAMA_MODEL
              value: {{ .v.ollama.model | quote }}
            {{- end }}
            {{- if .v.blueprints.enabled }}
            - name: BLUEPRINTS_URL
              value: {{ include "re.url" (dict "root" .root "component" "blueprints" "port" 8000) }}
            - name: BLUEPRINTS_PROJECT
              value: {{ .v.blueprints.project | quote }}
            - name: BLUEPRINTS_TOKEN_FILE
              value: /run/secrets/blueprints_token
            {{- end }}
            {{- if .v.trellis.enabled }}
            - name: TRELLIS_URL
              value: {{ include "re.url" (dict "root" .root "component" "trellis" "port" 8013) }}
            - name: TRELLIS_PUBLIC_PORT
              value: {{ (eq .v.trellis.service.type "NodePort") | ternary .v.trellis.service.nodePort 8013 | quote }}
            {{- end }}
            {{- with .v.global.hfTokenSecret }}
            - name: HF_TOKEN
              valueFrom:
                secretKeyRef: {name: {{ . }}, key: HF_TOKEN, optional: true}
            {{- end }}
            {{- include "re.gpuEnv" $c | nindent 12 }}
          ports:
            - name: http
              containerPort: 8086
          startupProbe:
            httpGet: {path: /health, port: http}
            periodSeconds: 5
            failureThreshold: 60
          readinessProbe:
            httpGet: {path: /health, port: http}
            periodSeconds: 10
          livenessProbe:
            httpGet: {path: /health, port: http}
            periodSeconds: 30
            timeoutSeconds: 10
            failureThreshold: 5
          resources:
            {{- include "re.resources" (merge (dict "resources" .v.viewer.resources) $c) | nindent 12 }}
          volumeMounts:
            - name: models
              mountPath: /app/splat-models
            - name: work
              mountPath: /app/outputs
              subPath: outputs
            - name: work
              mountPath: /app/cache
              subPath: cache
            {{- if .v.blueprints.enabled }}
            - name: blueprints-token
              mountPath: /run/secrets/blueprints_token
              subPath: token
              readOnly: true
            {{- end }}
      volumes:
        {{- include "re.modelsVolume" . | nindent 8 }}
        - name: work
          persistentVolumeClaim:
            claimName: {{ printf "%s-viewer-work" .root.Release.Name }}
        {{- if .v.blueprints.enabled }}
        - name: blueprints-token
          secret:
            secretName: {{ printf "%s-blueprints-token" .root.Release.Name }}
        {{- end }}
---
{{ include "re.service" (merge (dict "type" .v.viewer.service.type "port" .v.viewer.service.port "nodePort" .v.viewer.service.nodePort) $c) }}
{{- end -}}

{{/* The models volume for components that share the viewer's splats (rendering service). */}}
{{- define "re.modelsVolume" -}}
- name: models
  {{- if .v.models.hostPath }}
  hostPath: {path: {{ .v.models.hostPath }}, type: DirectoryOrCreate}
  {{- else }}
  persistentVolumeClaim:
    claimName: {{ .v.models.existingClaim | default (printf "%s-models" .root.Release.Name) }}
  {{- end }}
{{- end -}}
