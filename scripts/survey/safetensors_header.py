"""Read tensor names/shapes from a remote safetensors file via HTTP Range (no full download).

python3 -I scripts/survey/safetensors_header.py google/siglip2-base-patch16-256 [filter...]
"""

from __future__ import annotations

import json
import struct
import sys
import urllib.request


def fetch(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})  # noqa: S310 (fixed https host)
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (fixed https host)
        return resp.read()


def main() -> None:
    repo = sys.argv[1]
    filters = sys.argv[2:]
    url = f"https://huggingface.co/{repo}/resolve/main/model.safetensors"
    (n,) = struct.unpack("<Q", fetch(url, 0, 7))
    header = json.loads(fetch(url, 8, 8 + n - 1))
    header.pop("__metadata__", None)
    dtypes = {v["dtype"] for v in header.values()}
    total = 0
    for name, meta in header.items():
        count = 1
        for d in meta["shape"]:
            count *= d
        total += count
        if any(f in name for f in filters):
            print(name, meta["dtype"], meta["shape"])
    vision = sum(_numel(m["shape"]) for k, m in header.items() if "vision" in k or "text" not in k)
    print(
        json.dumps(
            {
                "repo": repo,
                "tensors": len(header),
                "dtypes": sorted(dtypes),
                "params_total": total,
                "params_non_text": vision,
            }
        )
    )


def _numel(shape: list[int]) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


if __name__ == "__main__":
    main()
