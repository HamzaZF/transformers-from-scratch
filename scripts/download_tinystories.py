"""Download a slice of the TinyStories dataset (Eldan & Li, 2023).

    python scripts/download_tinystories.py                       # 20 MB of train, 2 MB of validation
    python scripts/download_tinystories.py --train-mb 200 --val-mb 5

Source: https://huggingface.co/datasets/roneneldan/TinyStories (licence CDLA-Sharing-1.0)
Files:  TinyStoriesV2-GPT4-train.txt (about 2.2 GB) and TinyStoriesV2-GPT4-valid.txt (about 22 MB).

Only the first --train-mb / --val-mb megabytes are fetched (HTTP Range request),
and each file is cut at the last complete story. The two files come from the
dataset's own train/validation split, so no story is in both.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "valid": "TinyStoriesV2-GPT4-valid.txt"}
SEPARATOR = "<|endoftext|>"


def fetch(name: str, megabytes: float, out: Path) -> None:
    n_bytes = int(megabytes * 1024 * 1024)
    request = urllib.request.Request(BASE + name, headers={"Range": f"bytes=0-{n_bytes - 1}", "User-Agent": "python-urllib"})
    chunks, got = [], 0
    with urllib.request.urlopen(request, timeout=60) as response:
        while got < n_bytes:
            chunk = response.read(min(1 << 20, n_bytes - got))
            if not chunk:
                break
            chunks.append(chunk)
            got += len(chunk)
            print(f"\r  {name}: {got / 2 ** 20:6.1f} MB", end="", flush=True)
    text = b"".join(chunks).decode("utf-8", errors="ignore").replace("\r\n", "\n")
    cut = text.rfind(SEPARATOR)                       # drop the last, possibly incomplete, story
    text = text[:cut] if cut > 0 else text
    stories = [s.strip() for s in text.split(SEPARATOR) if s.strip()]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"\n{SEPARATOR}\n".join(stories) + "\n", encoding="utf-8", newline="\n")
    print(f"\r  {name}: kept {len(stories):,} complete stories, {out.stat().st_size / 2 ** 20:.1f} MB -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train-mb", type=float, default=20)
    ap.add_argument("--val-mb", type=float, default=2)
    ap.add_argument("--out", type=Path, default=Path("data/tinystories"))
    args = ap.parse_args()
    fetch(FILES["train"], args.train_mb, args.out / "train.txt")
    fetch(FILES["valid"], args.val_mb, args.out / "valid.txt")


if __name__ == "__main__":
    main()
