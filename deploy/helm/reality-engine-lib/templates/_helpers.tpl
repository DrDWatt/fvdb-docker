{{/* Shared helpers. Component templates take (dict "root" $ "v" $values). */}}

{{- define "re.name" -}}
{{- printf "%s-%s" .root.Release.Name .component | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "re.labels" -}}
app.kubernetes.io/name: reality-engine
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
app.kubernetes.io/version: {{ .root.Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .root.Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .root.Chart.Name .root.Chart.Version }}
reality-engine/profile: {{ .v.viewer.profile }}
{{- end -}}

{{- define "re.selector" -}}
app.kubernetes.io/name: reality-engine
app.kubernetes.io/instance: {{ .root.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end -}}

{{- define "re.image" -}}
{{ printf "%s:%s" .v.global.imageRegistry .image }}
{{- end -}}

{{/* Pod-level fields shared by every component: pull secrets, node placement, GPU runtime class. */}}
{{- define "re.podCommon" -}}
{{- with .v.global.imagePullSecrets }}
imagePullSecrets:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .v.global.nodeSelector }}
nodeSelector:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .v.global.tolerations }}
tolerations:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- if and .gpu (eq .v.global.gpu.mode "runtimeClass") }}
runtimeClassName: {{ .v.global.gpu.runtimeClassName }}
{{- end }}
{{- end -}}

{{/* Container env for GPU access. */}}
{{- define "re.gpuEnv" -}}
{{- if .gpu }}
- name: NVIDIA_VISIBLE_DEVICES
  value: all
- name: NVIDIA_DRIVER_CAPABILITIES
  value: compute,utility
{{- end }}
{{- end -}}

{{/* Container resources, plus nvidia.com/gpu in "resource" GPU mode. */}}
{{- define "re.resources" -}}
{{- $res := deepCopy .resources -}}
{{- if and .gpu (eq .v.global.gpu.mode "resource") -}}
{{- $limits := default dict $res.limits -}}
{{- $_ := set $limits "nvidia.com/gpu" 1 -}}
{{- $_ := set $res "limits" $limits -}}
{{- end -}}
{{- toYaml $res -}}
{{- end -}}

{{/* PersistentVolumeClaim. */}}
{{- define "re.pvc" -}}
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: {{ .name }}
  labels:
    {{- include "re.labels" . | nindent 4 }}
  {{- if .keep }}
  annotations:
    helm.sh/resource-policy: keep
  {{- end }}
spec:
  accessModes: [ReadWriteOnce]
  {{- with .v.global.storageClass }}
  storageClassName: {{ . }}
  {{- end }}
  resources:
    requests:
      storage: {{ .size }}
{{- end -}}

{{/* ClusterIP / NodePort Service for one component port. */}}
{{- define "re.service" -}}
apiVersion: v1
kind: Service
metadata:
  name: {{ include "re.name" . }}
  labels:
    {{- include "re.labels" . | nindent 4 }}
spec:
  type: {{ .type | default "ClusterIP" }}
  selector:
    {{- include "re.selector" . | nindent 4 }}
  ports:
    - name: http
      port: {{ .port }}
      targetPort: {{ .port }}
      {{- if and (eq (.type | default "ClusterIP") "NodePort") .nodePort }}
      nodePort: {{ .nodePort }}
      {{- end }}
{{- end -}}

{{/* Service URL of a component inside the cluster. */}}
{{- define "re.url" -}}
{{ printf "http://%s-%s:%v" .root.Release.Name .component .port }}
{{- end -}}
