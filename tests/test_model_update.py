import hashlib
import io
import json
import pathlib
import urllib.error
import urllib.request

import pytest

from gui_segesferoides.model_update import AccessDenied, download_model, fetch_index, pending_updates


def make_release(tmp_path, onnx=b"weights-v1", name="m_2026"):
    rel = tmp_path / "release"
    rel.mkdir(exist_ok=True)
    (rel / f"{name}.onnx").write_bytes(onnx)
    (rel / f"{name}.yaml").write_text("schema: 1\n")
    index = {"schema": 1, "models": [{"name": name, "onnx": f"{name}.onnx", "yaml": f"{name}.yaml",
                                      "sha256": hashlib.sha256(onnx).hexdigest(), "notes": "mejor"}]}
    (rel / "models.json").write_text(json.dumps(index))
    return (rel / "models.json").resolve()


def test_new_model_is_pending_then_installed_then_up_to_date(tmp_path):
    url = pathlib.Path(make_release(tmp_path)).as_uri()
    models = fetch_index(url)
    folder = str(tmp_path / "models")
    assert pending_updates(models, folder) == models
    out = download_model(models[0], folder)
    assert out.endswith("m_2026.onnx") and (tmp_path / "models" / "m_2026" / "m_2026.yaml").exists()
    assert pending_updates(models, folder) == []


def test_changed_weights_under_same_name_are_pending(tmp_path):
    folder = str(tmp_path / "models")
    download_model(fetch_index(make_release(tmp_path).as_uri())[0], folder)
    new = fetch_index(make_release(tmp_path, onnx=b"weights-v2").as_uri())
    assert pending_updates(new, folder) == new


def test_corrupt_download_is_rejected_and_not_installed(tmp_path):
    models = fetch_index(make_release(tmp_path).as_uri())
    bad = models[0].__class__(**{**models[0].__dict__, "sha256": "0" * 64})
    with pytest.raises(ValueError):
        download_model(bad, str(tmp_path / "models"))
    assert not (tmp_path / "models").exists()


def test_index_rejects_path_traversal_names(tmp_path):
    from gui_segesferoides.model_update import parse_index
    with pytest.raises(ValueError):
        parse_index({"schema": 1, "models": [{"name": "../x", "onnx": "a", "yaml": "b", "sha256": "c"}]}, "file:///r/")


def fake_github(monkeypatch, responses):
    """Reemplaza urlopen: `responses` = {url: bytes | código de error}. Devuelve los pedidos hechos."""
    seen = []

    def urlopen(request, timeout=None):
        seen.append(request)
        body = responses.get(request.full_url, 404)
        if isinstance(body, int):
            raise urllib.error.HTTPError(request.full_url, body, "error", {}, None)
        return io.BytesIO(body)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return seen


RAW = "https://raw.githubusercontent.com/o/r/main/models.json"
DOWNLOAD = "https://github.com/o/r/releases/download/v1/m"
API = "https://api.github.com/repos/o/r"


def test_private_repo_is_read_through_the_api_without_forwarding_the_token(tmp_path, monkeypatch):
    sha = hashlib.sha256(b"w").hexdigest()
    index = {"schema": 1, "models": [{"name": "m", "onnx": DOWNLOAD + ".onnx", "yaml": DOWNLOAD + ".yaml",
                                      "sha256": sha}]}
    assets = {"assets": [{"name": "m.onnx", "url": API + "/releases/assets/1"},
                         {"name": "m.yaml", "url": API + "/releases/assets/2"}]}
    seen = fake_github(monkeypatch, {
        API + "/contents/models.json?ref=main": json.dumps(index).encode(),
        API + "/releases/tags/v1": json.dumps(assets).encode(),
        API + "/releases/assets/1": b"w",
        API + "/releases/assets/2": b"schema: 1\n"})
    models = fetch_index(RAW, "secreto")
    download_model(models[0], str(tmp_path), "secreto")
    assert (tmp_path / "m" / "m.onnx").read_bytes() == b"w"
    for request in seen:
        assert request.unredirected_hdrs["Authorization"] == "Bearer secreto"
        assert "Authorization" not in request.headers   # `headers` sí se copia al redirigir


@pytest.mark.parametrize("token, code", [(None, 404), ("vencido", 401), ("de-otro-repo", 404)])
def test_private_repo_without_valid_token_is_access_denied(monkeypatch, token, code):
    url = API + "/contents/models.json?ref=main" if token else RAW
    fake_github(monkeypatch, {url: code})
    with pytest.raises(AccessDenied):
        fetch_index(RAW, token)


def test_token_is_never_sent_outside_github_api(monkeypatch):
    url = "https://example.org/models.json"
    seen = fake_github(monkeypatch, {url: b'{"schema": 1, "models": []}'})
    fetch_index(url, "secreto")
    assert not seen[0].unredirected_hdrs and "Authorization" not in seen[0].headers
