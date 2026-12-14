"""Uploaded-model support: upload, scoped predict, and validation failures."""

import io

import joblib
from sklearn.tree import DecisionTreeClassifier


def _tiny_bundle_bytes() -> bytes:
    clf = DecisionTreeClassifier(random_state=0)
    clf.fit([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], ["a", "a", "b", "b"])
    buf = io.BytesIO()
    joblib.dump({"model": clf, "classes": list(clf.classes_)}, buf)
    return buf.getvalue()


async def _make_key(client, name: str) -> dict:
    return (await client.post("/admin/api/keys", json={"name": name})).json()


async def test_upload_and_predict_owned_model(client):
    created = await _make_key(client, "uploader-a")
    headers = {"X-API-Key": created["key"]}

    resp = await client.post(
        "/dev/api/models",
        headers=headers,
        data={"name": "tiny-tree"},
        files={"file": ("tiny.joblib", _tiny_bundle_bytes(), "application/octet-stream")},
    )
    assert resp.status_code == 201, resp.text
    record = resp.json()
    assert record["name"] == "tiny-tree"
    assert record["feature_count"] == 2
    assert record["classes_json"] == ["a", "b"]
    assert record["version"] == "v1"

    listed = (await client.get("/dev/api/models", headers=headers)).json()
    assert [m["id"] for m in listed["models"]] == [record["id"]]
    assert listed["models"][0]["grafana"] == {"tenant": "uploader-a", "model": "tiny-tree"}

    predicted = await client.post(
        f"/dev/api/models/{record['id']}/predict",
        headers=headers,
        json={"features": [0.0, 0.0]},
    )
    assert predicted.status_code == 200, predicted.text
    body = predicted.json()
    assert body["label"] == "a"
    assert body["model_id"] == record["id"]
    assert body["model_version"] == "v1"
    assert "confidence" in body
    assert "latency_ms" in body


async def test_uploaded_predict_wrong_owner_is_404(client):
    owner = await _make_key(client, "owner-a")
    other = await _make_key(client, "owner-b")
    owner_headers = {"X-API-Key": owner["key"]}

    uploaded = (
        await client.post(
            "/dev/api/models",
            headers=owner_headers,
            data={"name": "tiny-tree"},
            files={"file": ("tiny.joblib", _tiny_bundle_bytes(), "application/octet-stream")},
        )
    ).json()

    resp = await client.post(
        f"/dev/api/models/{uploaded['id']}/predict",
        headers={"X-API-Key": other["key"]},
        json={"features": [0.0, 0.0]},
    )
    assert resp.status_code == 404

    # Wrong feature count is a friendly 422 for the owner.
    bad_len = await client.post(
        f"/dev/api/models/{uploaded['id']}/predict",
        headers=owner_headers,
        json={"features": [0.0]},
    )
    assert bad_len.status_code == 422


async def test_upload_invalid_file_is_422(client):
    created = await _make_key(client, "uploader-bad")
    resp = await client.post(
        "/dev/api/models",
        headers={"X-API-Key": created["key"]},
        data={"name": "bad"},
        files={"file": ("bad.joblib", b"not a model at all", "application/octet-stream")},
    )
    assert resp.status_code == 422
    assert "Invalid model file" in resp.json()["detail"]
