{{/* Post-install notes shared by the charts. */}}
{{- define "re.notes" -}}
{{- $v := include "re.values" . | fromYaml -}}
Reality Engine viewer — "{{ $v.viewer.profile }}" configuration (release {{ .Release.Name }}, namespace {{ .Release.Namespace }})

Viewer (:8086 SuperSplat):
{{- if eq $v.viewer.service.type "NodePort" }}
  http://<DGX Spark IP>:{{ $v.viewer.service.nodePort }}/
{{- else }}
  kubectl -n {{ .Release.Namespace }} port-forward svc/{{ .Release.Name }}-viewer 8086:{{ $v.viewer.service.port }}
  then http://localhost:8086/
{{- end }}
  Open one splat per tab with /?model=<file>.ply

Enabled features:
{{- if eq $v.viewer.profile "view" }}
  navigation, model picker, flythrough playback + 30 s MP4 export
{{- else if eq $v.viewer.profile "analyze" }}
  view + PLY upload/delete, SAM3 segmentation, Ask AI (RAG, nemotron-mini), metadata/documents (Upload Info), web crawler
{{- else }}
  analyze + GARField 3D extraction + TRELLIS.2 mesh reconstruction
{{- if eq $v.trellis.service.type "NodePort" }}
  TRELLIS viewer/API: http://<DGX Spark IP>:{{ $v.trellis.service.nodePort }}/api
{{- end }}
{{- end }}

Splat files (.ply):
{{- if $v.models.hostPath }}
  copy them to {{ $v.models.hostPath }} on the Spark
{{- else }}
  kubectl -n {{ .Release.Namespace }} cp scene.ply $(kubectl -n {{ .Release.Namespace }} get pod -l app.kubernetes.io/instance={{ .Release.Name }},app.kubernetes.io/component=viewer -o name | cut -d/ -f2):/app/splat-models/
{{- end }}

Status:   kubectl -n {{ .Release.Namespace }} get pods -l app.kubernetes.io/instance={{ .Release.Name }}
Health:   kubectl -n {{ .Release.Namespace }} exec deploy/{{ .Release.Name }}-viewer -- curl -s localhost:8086/health
{{- end -}}
