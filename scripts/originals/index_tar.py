"""Build a resumable ``{member path -> data offset, size}`` index of a remote tar archive.

Walks the archive's 512-byte headers with HTTP ``Range`` requests over one keep-alive
connection (the walk is inherently sequential: the next header's offset is only known after
the current header is parsed). Only header bytes are downloaded, never member data.

Progress is persisted to ``--out-dir`` (default ``data/derived/originals_index/``):
``members.jsonl`` (one JSON object per member) and ``checkpoint.json`` (next offset, counts,
the archive's ETag and length). ``--resume`` continues from the checkpoint and refuses to
continue if the remote ETag changed.

NOTE (ADR-0008, "Originals investigation"): the ABO bucket also serves every original as its
own object (``images/original/<path>``), so ``fetch_selected.py --source objects`` does not
need this index. The walk is kept as the fallback for archives without per-object access.

Usage (repository root; standard library only):

    python3 -I scripts/originals/index_tar.py --max-members 3000
    python3 -I scripts/originals/index_tar.py --resume --max-members 50000
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from abo_http import ORIGINAL_TAR_URL, RangeClient, split_url
from tarwalk import Checkpoint, IndexStore, Member, next_offset, walk

DEFAULT_OUT = pathlib.Path("data/derived/originals_index")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", default=ORIGINAL_TAR_URL, help="https URL of the tar archive")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint.json")
    ap.add_argument("--force", action="store_true", help="discard an existing index and restart")
    ap.add_argument("--max-members", type=int, default=None, help="stop after N members (this run)")
    ap.add_argument("--checkpoint-every", type=int, default=250, help="members per checkpoint")
    ap.add_argument(
        "--no-keepalive", action="store_true", help="new connection per request (benchmark)"
    )
    ap.add_argument(
        "--expected-members",
        type=int,
        default=None,
        help="total member count of the archive, for the time projection",
    )
    ap.add_argument("--report", type=pathlib.Path, default=None, help="write run stats JSON")
    return ap.parse_args(argv)


class _Progress:
    """Folds per-batch request/byte/time deltas into the checkpoint."""

    def __init__(self, store: IndexStore, cp: Checkpoint, client: RangeClient) -> None:
        self.store, self.cp, self.client = store, cp, client
        self.req = client.stats.requests
        self.bytes = client.stats.bytes_downloaded
        self.t = time.monotonic()

    def flush(self, batch: list[Member], next_header: int) -> None:
        self.store.append(batch)
        now = time.monotonic()
        stats = self.client.stats
        self.cp.members += len(batch)
        self.cp.next_offset = next_header
        self.cp.requests += stats.requests - self.req
        self.cp.bytes_downloaded += stats.bytes_downloaded - self.bytes
        self.cp.elapsed_s = round(self.cp.elapsed_s + (now - self.t), 3)
        self.req, self.bytes, self.t = stats.requests, stats.bytes_downloaded, now
        self.store.save(self.cp)
        batch.clear()


def run(args: argparse.Namespace, client: RangeClient | None = None) -> dict[str, object]:
    host, path = split_url(args.url)
    client = client or RangeClient(host, keepalive=not args.no_keepalive)
    store = IndexStore(args.out_dir)
    head = client.head(path)
    if head.status != 200:
        raise SystemExit(f"HEAD {args.url} -> {head.status}")
    if head.accept_ranges != "bytes":
        raise SystemExit(f"no byte-range support (Accept-Ranges={head.accept_ranges!r})")

    cp = store.load()
    if cp is not None and not args.resume:
        if not args.force:
            raise SystemExit(f"{store.checkpoint_path} exists: pass --resume or --force")
        cp = None
    if cp is None:
        store.reset()
        cp = Checkpoint(url=args.url, etag=head.etag, content_length=head.content_length)
    elif cp.etag != head.etag or cp.content_length != head.content_length:
        raise SystemExit("remote archive changed since the checkpoint (ETag/length mismatch)")
    if cp.done:
        return {"status": "already_done", **cp.to_dict()}

    def read(offset: int, length: int) -> bytes:
        return client.get_range(path, offset, length)

    req0, bytes0 = client.stats.requests, client.stats.bytes_downloaded
    t0 = time.monotonic()
    progress = _Progress(store, cp, client)
    batch: list[Member] = []
    run_members = 0
    last_next = cp.next_offset
    for member in walk(read, start=cp.next_offset, max_members=args.max_members):
        batch.append(member)
        run_members += 1
        last_next = next_offset(member)
        if len(batch) >= args.checkpoint_every:
            progress.flush(batch, last_next)
    cp.done = args.max_members is None or run_members < args.max_members
    progress.flush(batch, last_next)
    client.close()

    elapsed = time.monotonic() - t0
    rate = run_members / elapsed if elapsed > 0 else 0.0
    report: dict[str, object] = {
        "status": "done" if cp.done else "partial",
        "url": args.url,
        "keepalive": not args.no_keepalive,
        "run_members": run_members,
        "run_requests": client.stats.requests - req0,
        "run_bytes_downloaded": client.stats.bytes_downloaded - bytes0,
        "run_elapsed_s": round(elapsed, 3),
        "headers_per_s": round(rate, 2),
        "retries": client.stats.retries,
        "total_members_indexed": cp.members,
        "next_offset": last_next,
        "archive_bytes": cp.content_length,
        "archive_fraction_covered": round(last_next / cp.content_length, 6)
        if cp.content_length
        else 0.0,
    }
    if args.expected_members and rate > 0:
        remaining = max(0, args.expected_members - cp.members)
        report["projected_remaining_s"] = round(remaining / rate, 1)
        report["projected_full_walk_s"] = round(args.expected_members / rate, 1)
        report["projected_full_walk_header_bytes"] = args.expected_members * 512
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(parse_args(argv))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
