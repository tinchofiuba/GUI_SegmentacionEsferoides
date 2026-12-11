"""Actualizar modelos desde un índice publicado (p. ej. un asset de GitHub Releases).

El índice es un JSON que genera el repo del modelo (`u-resnet-make-index`):

    {"schema": 1, "models": [{"name": "insitu_3t3_2026-12-01", "onnx": "<url>", "yaml": "<url>",
                              "sha256": "<del .onnx>", "notes": "texto opcional"}]}

Una URL relativa se resuelve contra la del índice. Un modelo está al día si
`models/<name>/<name>.onnx` existe con el mismo sha256.

Repo privado de GitHub: con un token, las URLs de siempre (raw.githubusercontent.com y
releases/download) se piden a la API, que es la única que lo acepta para los archivos de un release.
El token viaja solo a api.github.com y no se reenvía al redirigir."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

TIMEOUT = 30
API = "https://api.github.com/repos"
RAW_URL = re.compile(r"https://raw\.githubusercontent\.com/([^/]+)/([^/]+)/([^/]+)/([^?#]+)")
ASSET_URL = re.compile(r"https://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/([^/?#]+)")


class AccessDenied(Exception):
    """GitHub no deja leer el repo: falta el token o no sirve."""


@dataclass(frozen=True)
class RemoteModel:
    name: str
    onnx: str
    yaml: str
    sha256: str
    notes: str = ""


def _request(url, token, accept):
    request = urllib.request.Request(url, headers={"Accept": accept})
    if token and url.startswith(API + "/"):
        # "unredirected": el archivo se sirve desde otro host, que no tiene que recibir el token
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request, timeout=TIMEOUT)   # noqa: S310 (http/https/file del config)


def _open(url, token=None):
    """Abre `url`; con token, las de GitHub van por la API."""
    raw, asset = RAW_URL.fullmatch(url), ASSET_URL.fullmatch(url)
    try:
        if token and raw:
            owner, repo, ref, path = raw.groups()
            return _request(f"{API}/{owner}/{repo}/contents/{path}?ref={ref}", token,
                            "application/vnd.github.raw+json")
        if token and asset:
            owner, repo, tag, name = asset.groups()
            with _request(f"{API}/{owner}/{repo}/releases/tags/{tag}", token, "application/vnd.github+json") as r:
                assets = json.load(r)["assets"]
            found = next((a["url"] for a in assets if a["name"] == name), None)
            if found is None:
                raise ValueError(f"El release {tag!r} no tiene el archivo {name}")
            return _request(found, token, "application/octet-stream")
        return _request(url, token, "*/*")
    except urllib.error.HTTPError as exc:
        if (raw or asset) and exc.code in (401, 403):
            raise AccessDenied("El token no sirve o está vencido." if token else
                               "El repositorio de modelos pide un token de acceso.") from exc
        if raw and exc.code == 404:   # GitHub responde 404, no 401, ante un repo privado
            raise AccessDenied("El token no da acceso al repositorio de modelos." if token else
                               "El repositorio de modelos pide un token de acceso.") from exc
        if asset and exc.code == 404:
            raise ValueError(f"No está en GitHub: {url} (¿está creado el release?)") from exc
        raise


def parse_index(data, base_url):
    if not isinstance(data, dict) or data.get("schema") != 1 or not isinstance(data.get("models"), list):
        raise ValueError("El índice de modelos no tiene el formato esperado (schema 1)")
    models = []
    for m in data["models"]:
        try:
            name = str(m["name"])
            if not name or os.path.basename(name) != name or name in (".", ".."):
                raise ValueError(f"nombre de modelo inválido: {name!r}")
            models.append(RemoteModel(name, urllib.parse.urljoin(base_url, m["onnx"]),
                                      urllib.parse.urljoin(base_url, m["yaml"]),
                                      str(m["sha256"]).lower(), str(m.get("notes", ""))))
        except KeyError as exc:
            raise ValueError(f"Entrada del índice sin el campo {exc}") from exc
    return models


def fetch_index(url, token=None):
    with _open(url, token) as r:
        return parse_index(json.loads(r.read().decode("utf-8")), url)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pending_updates(models, models_dir):
    """Modelos del índice que no están instalados o cuyo .onnx instalado es otro."""
    out = []
    for m in models:
        local = os.path.join(models_dir, m.name, m.name + ".onnx")
        if not os.path.isfile(local) or sha256_of(local) != m.sha256:
            out.append(m)
    return out


def download_model(model, models_dir, token=None):
    """Baja el .onnx y el .yaml, verifica el sha256 y recién entonces los instala.
    Devuelve la ruta del .onnx instalado."""
    dest = os.path.join(models_dir, model.name)
    with tempfile.TemporaryDirectory() as tmp:
        onnx_tmp = os.path.join(tmp, model.name + ".onnx")
        yaml_tmp = os.path.join(tmp, model.name + ".yaml")
        for url, path in ((model.yaml, yaml_tmp), (model.onnx, onnx_tmp)):
            with _open(url, token) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f)
        if sha256_of(onnx_tmp) != model.sha256:
            raise ValueError(f"{model.name}: la descarga está corrupta (sha256 no coincide)")
        os.makedirs(dest, exist_ok=True)
        shutil.copy2(yaml_tmp, os.path.join(dest, model.name + ".yaml"))
        shutil.copy2(onnx_tmp, os.path.join(dest, model.name + ".onnx"))   # el .onnx al final: queda el más reciente
    return os.path.join(dest, model.name + ".onnx")
