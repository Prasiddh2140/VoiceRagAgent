"""Prepare the deterministic Hugging Face cache baked into the Docker image.

The production QA model (mrm8488/bert-multi-cased-finetuned-xquadv1) is
loaded with HF_HUB_OFFLINE=1, so it MUST be present inside the image at
/app/.hf-cache. This script stages a verbatim copy of the model's cache
directory into docker/hf-cache/ (gitignored), which the Dockerfile copies
into the image:

    docker/hf-cache/hub/models--mrm8488--bert-multi-cased-finetuned-xquadv1/
        refs/main
        snapshots/<revision>/{config.json, model.safetensors,
                              special_tokens_map.json,
                              tokenizer_config.json, vocab.txt}

Usage:
    python scripts/prepare_docker_cache.py [--force] [--download]

Behavior:
  - Default: copy the model from the local Hugging Face cache
    (HF_HOME or ~/.cache/huggingface). Fails with instructions if absent.
  - --download: explicitly download the model from Hugging Face Hub first
    (one-time build prep; requires internet on the build machine). This is
    an explicit, documented step - never a silent runtime download.
  - --force: re-copy even if docker/hf-cache already exists.
"""

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST_ROOT = REPO_ROOT / "docker" / "hf-cache"
DEST = DEST_ROOT / "hub" / "models--mrm8488--bert-multi-cased-finetuned-xquadv1"
MODEL_ID = "mrm8488/bert-multi-cased-finetuned-xquadv1"
REQUIRED_FILES = ("config.json", "model.safetensors", "tokenizer_config.json", "vocab.txt")


def find_local_cache() -> Path | None:
    import os

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        cand = Path(hf_home) / "hub" / DEST.name
        if cand.is_dir():
            return cand
    for base in (Path.home() / ".cache" / "huggingface",):
        cand = base / "hub" / DEST.name
        if cand.is_dir():
            return cand
    return None


def validate(cache_dir: Path) -> list[str]:
    missing = []
    refs = cache_dir / "refs" / "main"
    if not refs.is_file():
        missing.append("refs/main")
    snap = None
    if refs.is_file():
        rev = refs.read_text().strip()
        snap = cache_dir / "snapshots" / rev
        if not snap.is_dir():
            missing.append(f"snapshots/{rev}")
    if snap is not None:
        for f in REQUIRED_FILES:
            if not (snap / f).is_file():
                missing.append(f"snapshots/{rev}/{f}")
    return missing


def download_model() -> Path:
    from huggingface_hub import snapshot_download

    print(f"[prepare-docker-cache] DOWNLOADING {MODEL_ID} from Hugging Face Hub (explicit, one-time)...")
    local = snapshot_download(repo_id=MODEL_ID)
    return Path(local).parent.parent  # $CACHE/hub/models--<org>--<name>


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-copy even if the destination exists")
    parser.add_argument("--download", action="store_true", help="download the model from HF Hub first")
    args = parser.parse_args()

    if DEST.is_dir() and not args.force:
        missing = validate(DEST)
        if not missing:
            print(f"[prepare-docker-cache] OK: {DEST} already valid (use --force to re-copy)")
            return 0
        print(f"[prepare-docker-cache] existing cache incomplete ({', '.join(missing)}); re-copying...")

    src = download_model() if args.download else find_local_cache()
    if src is None:
        print(
            "[prepare-docker-cache] ERROR: model not found in the local Hugging Face cache.\n"
            f"  Expected at: $HF_HOME/hub/{DEST.name} or ~/.cache/huggingface/hub/{DEST.name}\n"
            "  Run with --download to fetch it explicitly from Hugging Face Hub:\n"
            f"    python scripts/prepare_docker_cache.py --download"
        )
        return 1

    missing = validate(src)
    if missing:
        print(f"[prepare-docker-cache] ERROR: source cache incomplete: {', '.join(missing)}")
        return 1

    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.is_dir():
        shutil.rmtree(DEST)
    shutil.copytree(src, DEST)
    print(f"[prepare-docker-cache] OK: copied {MODEL_ID} -> {DEST}")
    size_mb = sum(f.stat().st_size for f in DEST.rglob("*") if f.is_file()) / 2**20
    print(f"[prepare-docker-cache] staged {size_mb:.1f} MB for the Docker build context")
    return 0


if __name__ == "__main__":
    sys.exit(main())