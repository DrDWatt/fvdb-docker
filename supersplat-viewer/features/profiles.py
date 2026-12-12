"""Viewer profiles: which :8086 features a deployment exposes (Dec 11 2026, WWT ATC Helm charts).

VIEWER_PROFILE selects one cumulative tier; the page only renders (and loads the JS of) enabled features,
and `gate()` answers 404 for API routes of disabled features, so hidden functions are also unreachable.

  view        navigation, model picker, flythrough playback + MP4 export
  analyze     view + PLY upload/delete, orientation edits, SAM3 segmentation, Ask AI (RAG), object/model
              metadata + documents (Upload Info), web crawler
  reconstruct analyze + GARField 3D extraction + TRELLIS.2 mesh reconstruction
  full        reconstruct + Cosmos 3 measurement and ArtiFixer3D+ (local development stack only; not shipped
              in the Helm charts)
"""
from typing import Optional

FEATURES = ("navigation", "flythrough", "upload", "orientation", "segmentation", "rag", "metadata", "crawl",
            "garfield", "trellis", "measure", "artifixer")

_VIEW = frozenset({"navigation", "flythrough"})
_ANALYZE = _VIEW | {"upload", "orientation", "segmentation", "rag", "metadata", "crawl"}
_RECONSTRUCT = _ANALYZE | {"garfield", "trellis"}
PROFILES = {
    "view": _VIEW,
    "analyze": _ANALYZE,
    "reconstruct": _RECONSTRUCT,
    "full": _RECONSTRUCT | {"measure", "artifixer"},
}
DEFAULT_PROFILE = "full"  # the local docker-compose stack; the Helm charts always set VIEWER_PROFILE

# (HTTP method or None for any, path prefix, feature). First match wins, so specific prefixes come first.
# Routes not listed (page, /info, /health, /models/*, /flythrough/*, GET /orientation/*) belong to every profile.
ROUTE_FEATURES = (
    (None, "/upload_model", "upload"),
    (None, "/delete_model", "upload"),
    ("POST", "/orientation/", "orientation"),
    ("DELETE", "/orientation/", "orientation"),
    (None, "/capture_viewer_frame", "segmentation"),
    (None, "/segment/", "segmentation"),
    (None, "/rag/crawl", "crawl"),
    (None, "/rag/web-documents", "crawl"),
    (None, "/rag/", "rag"),
    (None, "/model_summary", "metadata"),
    (None, "/upload_summary", "metadata"),
    (None, "/metadata", "metadata"),
    (None, "/garfield/", "garfield"),
    (None, "/trellis/", "trellis"),
    (None, "/measure/", "measure"),
    (None, "/cosmos/", "measure"),
    (None, "/artifixer/", "artifixer"),
)


def resolve(profile: Optional[str]) -> tuple[str, frozenset]:
    """Profile name (case-insensitive, default `full`) -> (name, enabled features). Unknown names raise."""
    name = (profile or DEFAULT_PROFILE).strip().lower()
    if name not in PROFILES:
        raise ValueError(f"VIEWER_PROFILE must be one of {sorted(PROFILES)}, got {profile!r}")
    return name, PROFILES[name]


def feature_for(method: str, path: str) -> Optional[str]:
    """The feature an API route belongs to, or None when it is part of every profile."""
    for m, prefix, feature in ROUTE_FEATURES:
        if (m is None or m == method.upper()) and path.startswith(prefix):
            return feature
    return None


def blocked(features: frozenset, method: str, path: str) -> Optional[str]:
    """Name of the disabled feature this request needs, else None."""
    feature = feature_for(method, path)
    return feature if feature and feature not in features else None
