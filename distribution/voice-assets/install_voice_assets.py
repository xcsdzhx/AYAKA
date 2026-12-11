"""Download and verify AYAKA's shared voice assets without replacing local assets."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

# Older portable Python environments keep OpenSSL DLLs here.
_dll_dir = Path(sys.executable).parent / "Library" / "bin"
_dll_handle = os.add_dll_directory(str(_dll_dir)) if os.name == "nt" and _dll_dir.is_dir() else None

import urllib.error
import urllib.parse
import urllib.request

BASE = "https://github.com/xcsdzhx/AYAKA/releases/download/v1.2.1"
CHUNK = 1024 * 1024
MAX_RETRIES = 4
HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
VOICE_DIR = "Genshin_bert/models/"
BERT_DIR = "Genshin_bert/bert/chinese-roberta-wwm-ext-large/"
FILES = {
    "Voice": {
        VOICE_DIR + "Genshin_bert_v23.pth",
        VOICE_DIR + "config_new.json",
        "VOICE-ASSETS-SOURCES.md",
    },
    "BERT": {
        BERT_DIR + "pytorch_model.bin",
        BERT_DIR + "LICENSE-Apache-2.0.txt",
        BERT_DIR + "HFL-model-card.md",
    },
}
PRIMARY = {
    "Voice": {VOICE_DIR + "Genshin_bert_v23.pth", VOICE_DIR + "config_new.json"},
    "BERT": {BERT_DIR + "pytorch_model.bin"},
}
ARCHIVES = {
    "Voice": "AYAKA_1.2.1_AyakaVoice_Assets.zip",
    "BERT": "AYAKA_1.2.1_ChineseBERT_Assets.zip",
}


class ReleaseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        if url.scheme != "https" or url.hostname not in HOSTS:
            raise RuntimeError("Unexpected release download redirect.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def validate_spec(item):
    if type(item["bytes"]) is not int or not 0 < item["bytes"] < 2**31:
        raise ValueError("Invalid asset size in manifest.")
    if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
        raise ValueError("Invalid asset checksum in manifest.")


def read_manifest(path):
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog["schema"] != 1 or catalog["tag"] != "v1.2.1":
        raise ValueError("Unsupported asset manifest.")
    bundles = catalog["bundles"]
    if len(bundles) != 2 or {bundle["id"] for bundle in bundles} != set(FILES):
        raise ValueError("Asset manifest must contain the voice and BERT bundles.")
    for bundle in bundles:
        ident = bundle["id"]
        validate_spec(bundle)
        if bundle["archive"] != ARCHIVES[ident]:
            raise ValueError("Unexpected archive name.")
        specs = bundle["files"]
        if len(specs) != len(FILES[ident]) or {item["path"] for item in specs} != FILES[ident]:
            raise ValueError("Unexpected file in the shared voice assets.")
        for item in specs:
            validate_spec(item)
        parts = bundle["parts"]
        if not 1 <= len(parts) <= 32 or sum(item["bytes"] for item in parts) != bundle["bytes"]:
            raise ValueError("Invalid parts list.")
        for index, part in enumerate(parts, 1):
            validate_spec(part)
            if part["name"] != f"{bundle['archive']}.part{index:02d}":
                raise ValueError("Unexpected part name or ordering.")
    return bundles


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]


def contained(base, name):
    p = base.joinpath(*name.split("/"))
    if p.is_symlink() or not p.resolve().is_relative_to(base):
        raise ValueError(f"Path points outside the install/cache folder: {name}")
    return p


def plan(root, bundle):
    """An existing different model is never overwritten."""
    required = PRIMARY[bundle["id"]]
    missing = []
    missing_model = False
    for item in bundle["files"]:
        name = item["path"]
        path = contained(root, name)
        if path.exists():
            if name in required and not valid(path, item):
                raise ValueError(f"A different local asset already exists: {path}. No file was overwritten.")
        else:
            missing.append((item, path))
            missing_model |= name in required
    return missing if missing_model else []


def fetch(part, cache):
    name = part["name"]
    total = part["bytes"]
    path = contained(cache, name)
    partial = contained(cache, name + ".partial")
    if valid(path, part):
        return path
    for attempt in range(MAX_RETRIES):
        if valid(partial, part):
            partial.replace(path)
            return path
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= total:
            partial.unlink()
            offset = 0
        headers = {"User-Agent": "AYAKA-Voice-Assets/1.2.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        print(f"[AYAKA] {name}: {offset / CHUNK:.1f}/{total / CHUNK:.1f} MiB", flush=True)
        try:
            req = urllib.request.Request(f"{BASE}/{name}", headers=headers)
            with urllib.request.build_opener(ReleaseRedirect()).open(req, timeout=45) as resp:
                mode = "wb"
                written = 0
                if resp.status == 206 and offset:
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("Content-Range", ""))
                    if not m or int(m[1]) != offset or int(m[3]) != total or not offset <= int(m[2]) < total:
                        raise ValueError("Unexpected resume range.")
                    mode, written = "ab", offset
                elif resp.status != 200:
                    raise ValueError(f"Unexpected download response: {resp.status}")
                next_report = time.monotonic() + 20
                with partial.open(mode) as dst:
                    while block := resp.read(CHUNK):
                        written += len(block)
                        if written > total:
                            raise ValueError("Release part is larger than expected.")
                        dst.write(block)
                        if time.monotonic() >= next_report:
                            print(f"[AYAKA] {name}: {written / CHUNK:.1f}/{total / CHUNK:.1f} MiB", flush=True)
                            next_report = time.monotonic() + 20
            if valid(partial, part):
                partial.replace(path)
                return path
        except (OSError, ValueError, RuntimeError, http.client.HTTPException, urllib.error.URLError) as exc:
            print(f"[AYAKA] Transfer interrupted: {exc}", flush=True)
        if attempt + 1 < MAX_RETRIES:
            time.sleep(attempt + 1)
    raise RuntimeError(f"{name} is incomplete or failed verification. Run setup again to resume.")


def ensure_archive(cache, bundle):
    archive = contained(cache, bundle["archive"])
    if valid(archive, bundle):
        return archive
    with ThreadPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(lambda part: fetch(part, cache), bundle["parts"]))
    partial = contained(cache, archive.name + ".partial")
    sha = hashlib.sha256()
    with partial.open("wb") as out:
        for path in parts:
            with path.open("rb") as source:
                while block := source.read(CHUNK):
                    sha.update(block)
                    out.write(block)
    if partial.stat().st_size != bundle["bytes"] or sha.hexdigest() != bundle["sha256"]:
        raise ValueError("The combined asset ZIP did not verify.")
    partial.replace(archive)
    return archive


def install(root, bundle, archive):
    missing = plan(root, bundle)
    if not missing:
        return
    with ZipFile(archive) as z:
        names = z.namelist()
        expected = {item["path"]: item["bytes"] for item in bundle["files"]}
        if len(names) != len(expected) or set(names) != set(expected):
            raise ValueError("Asset ZIP contains unexpected entries.")
        if any(z.getinfo(name).file_size != size for name, size in expected.items()):
            raise ValueError("Asset ZIP entry size mismatch.")
        for item, destination in missing:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination = contained(root, item["path"])
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=".ayaka-asset-", suffix=".tmp", delete=False
            ) as f, z.open(item["path"]) as source:
                temp = Path(f.name)
                try:
                    shutil.copyfileobj(source, f, CHUNK)
                except BaseException:
                    f.close()
                    temp.unlink(missing_ok=True)
                    raise
            try:
                if not valid(temp, item):
                    raise ValueError(f"Installed asset checksum mismatch: {item['path']}")
                if destination.exists() or destination.is_symlink():
                    raise ValueError(f"File appeared during installation; keeping it: {destination}")
                temp.rename(destination)
            finally:
                temp.unlink(missing_ok=True)
    print(f"[AYAKA] {bundle['id']} assets installed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    root = args.target.resolve(strict=True)
    if not (root / "Start_AYAKA.bat").is_file() or not (root / "ayaka-tts" / "tts_server.py").is_file():
        raise ValueError("Choose the AYAKA game folder containing Start_AYAKA.bat and ayaka-tts.")
    bundles = read_manifest(args.manifest)
    queue = [bundle for bundle in bundles if plan(root, bundle)]
    if queue:
        args.cache.mkdir(parents=True, exist_ok=True)
        cache = args.cache.resolve(strict=True)
        for bundle in queue:
            install(root, bundle, ensure_archive(cache, bundle))
    print("[AYAKA] Ayaka voice and Chinese BERT are ready. Restart Start_AYAKA.bat.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
