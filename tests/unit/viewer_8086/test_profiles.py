""":8086 viewer configurations (VIEWER_PROFILE) for the WWT ATC Helm charts (Dec 11 2026).

1 view: navigation + flythrough (play + MP4 export). 2 analyze: + PLY upload, SAM3, Ask AI (RAG), metadata
uploads, web crawler. 3 reconstruct: + GARField extraction + TRELLIS.2. Cosmos 3 measurement and ArtiFixer3D+
are in none of them. Disabled features are absent from the page and their APIs answer 404.
"""
import pytest

from features import profiles

# Page markers of each feature (controls / sections / JS modules)
MARKERS = {
    "upload": ['onclick="deleteModel()"', 'id="ply-upload"'],
    "orientation": ['id="orient-flip"', "/web/orient.js"],
    "segmentation": ['id="seg-prompt"', "/web/segment_match.js"],
    "rag": ["/web/rag.js"],
    "crawl": ["/web/crawl.js"],
    "garfield": ['id="extract-btn"'],
    "trellis": ['id="trellis-btn"'],
    "measure": ['id="measure-section"', "/web/measure.js", "/web/cosmos_activity.js"],
    "artifixer": ['id="artifixer-section"', "/web/artifixer.js"],
}
ALWAYS = ['id="model-select"', 'id="flythrough-section"', "/web/flythrough.js", "/web/loading.js", 'id="viewer-iframe"']

# One API route per feature (method, path); a disabled feature answers 404 with the configuration name
ROUTES = {
    "upload": ("DELETE", "/delete_model?model=nope.ply"),
    "orientation": ("POST", "/orientation/scene.ply"),
    "segmentation": ("POST", "/segment/clear"),
    "rag": ("GET", "/rag/status"),
    "metadata": ("GET", "/metadata?model=scene.ply"),
    "crawl": ("GET", "/rag/web-documents"),
    "garfield": ("POST", "/garfield/clear"),
    "trellis": ("POST", "/trellis/reconstruct"),
    "measure": ("GET", "/measure/status"),
    "artifixer": ("GET", "/artifixer/status"),
}

EXPECTED = {
    "view": {"navigation", "flythrough"},
    "analyze": {"navigation", "flythrough", "upload", "orientation", "segmentation", "rag", "metadata", "crawl"},
    "reconstruct": {"navigation", "flythrough", "upload", "orientation", "segmentation", "rag", "metadata", "crawl",
                    "garfield", "trellis"},
}


def test_tiers_are_cumulative_and_never_ship_cosmos_or_artifixer():
    assert {name: set(profiles.PROFILES[name]) for name in EXPECTED} == EXPECTED
    assert profiles.PROFILES["view"] < profiles.PROFILES["analyze"] < profiles.PROFILES["reconstruct"]
    for name in EXPECTED:
        assert not {"measure", "artifixer"} & profiles.PROFILES[name]
    assert profiles.resolve(" Analyze ") == ("analyze", profiles.PROFILES["analyze"])
    assert profiles.resolve(None)[0] == "full"
    with pytest.raises(ValueError, match="VIEWER_PROFILE must be one of"):
        profiles.resolve("everything")


def test_route_to_feature_mapping():
    assert profiles.feature_for("GET", "/orientation/x.ply") is None       # reading orientation: every profile
    assert profiles.feature_for("POST", "/orientation/x.ply") == "orientation"
    assert profiles.feature_for("POST", "/rag/crawl") == "crawl"
    assert profiles.feature_for("POST", "/rag/query") == "rag"
    assert profiles.feature_for("POST", "/segment/2/rag-matches") == "segmentation"
    assert profiles.feature_for("GET", "/models/x.ply") is None
    assert profiles.feature_for("POST", "/flythrough/export/start") is None  # MP4 export is in every profile
    assert profiles.blocked(profiles.PROFILES["view"], "POST", "/segment/text") == "segmentation"
    assert profiles.blocked(profiles.PROFILES["reconstruct"], "POST", "/segment/text") is None


def _check(client, profile, enabled):
    html = client.get("/").text
    for marker in ALWAYS:
        assert marker in html, (profile, marker)
    for feature, markers in MARKERS.items():
        for marker in markers:
            assert (marker in html) == (feature in enabled), (profile, feature, marker)
    assert f'window.VIEWER_CONFIG = {{"profile": "{profile}"' in html
    health = client.get("/health").json()
    assert health["profile"] == profile and set(health["features"]) == enabled
    for feature, (method, path) in ROUTES.items():
        r = client.request(method, path)
        if feature in enabled:
            assert r.status_code != 404 or "not available in the" not in r.text, (profile, feature, r.text)
        else:
            assert r.status_code == 404, (profile, feature, r.status_code)
            assert f"'{feature}' is not available in the '{profile}' viewer configuration" in r.json()["detail"]


@pytest.mark.parametrize("ss", ["view"], indirect=True)
def test_view_configuration(client, scene):
    _check(client, "view", EXPECTED["view"])
    # navigation still works: the viewer iframe, the PLY and the flythrough track are served
    assert client.get(f"/models/{scene}").status_code == 200
    assert client.get(f"/flythrough/settings/{scene}?duration=30").json()["startMode"] == "animTrack"


@pytest.mark.parametrize("ss", ["analyze"], indirect=True)
def test_analyze_configuration(client, scene):
    _check(client, "analyze", EXPECTED["analyze"])


@pytest.mark.parametrize("ss", ["reconstruct"], indirect=True)
def test_reconstruct_configuration(client, scene):
    _check(client, "reconstruct", EXPECTED["reconstruct"])


def test_local_full_profile_keeps_every_feature(client, scene):
    _check(client, "full", set(profiles.PROFILES["full"]))
