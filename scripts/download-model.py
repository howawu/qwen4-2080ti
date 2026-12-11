#!/usr/bin/env python3
"""Download the Qwen4-35B-A3B weights this deployment needs, then verify them.

Nothing here is committed to git (model/ is gitignored); this fetches the
files and checks size + sha256 so the reproduction is exact.

Files
  model/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
      repo  ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
      size  15,537,914,144 B
      sha256 6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033
  model/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf   (PLE / n-gram table, IQ4_NL)
      repo  unsloth/Qwen4-35B-A3B-GGUF
      size  11,520,258,240 B
      sha256 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
  model/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf   (MTP sidecar -> drafter runtime)
      repo  unsloth/Qwen4-35B-A3B-GGUF   (~2.0 GB, no pinned sha256 here)

Network: huggingface.co is unreachable from some networks; HF_ENDPOINT is
defaulted to the hf-mirror.com mirror. To use the real endpoint, run with
HF_ENDPOINT=https://huggingface.co (or unset the default below).

Requires:  pip install -U "huggingface_hub[cli]"
"""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (repo_id, filename_within_repo, local_dir, expected_bytes, expected_sha256)
FILES = [
    ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
     "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
     ROOT / "model" / "GSQ-RCO-IQ3_XXS",
     15537914144,
     "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
    ("unsloth/Qwen4-35B-A3B-GGUF",
     "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
     ROOT / "model",                       # lands at model/UD-IQ4_XS/...
     11520258240,
     "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    ("unsloth/Qwen4-35B-A3B-GGUF",
     "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
     ROOT / "model",                       # lands at model/MTP/...
     None,
     None),
]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit('huggingface_hub missing — run:  pip install -U "huggingface_hub[cli]"')

    for repo, fname, local_dir, size, sha in FILES:
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo} :: {fname}")
        path = Path(hf_hub_download(repo_id=repo, filename=fname, local_dir=str(local_dir)))
        got_size = path.stat().st_size
        if size is not None and got_size != size:
            sys.exit(f"SIZE MISMATCH {fname}: {got_size} != {size}")
        if sha is not None:
            got = sha256_of(path)
            if got != sha:
                sys.exit(f"SHA256 MISMATCH {fname}: {got} != {sha}")
            print(f"  ok  size={got_size}  sha256={got}")
        else:
            print(f"  ok  size={got_size} (no pinned sha256)")
    print("\nAll model files downloaded and verified. Next: docs/04-model-prep.md")


if __name__ == "__main__":
    main()