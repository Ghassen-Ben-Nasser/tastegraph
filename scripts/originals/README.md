# scripts/originals: high-resolution ABO originals for the selected items

This folder holds the feasibility probe and tooling for ADR-0008 option (b). The findings and numbers are in ADR-0008, section "Originals investigation".

All scripts are standard library only and run from the repository root with `python3 -I`. The exception is `proxy_selection.py`, which needs the workspace venv (`uv run python -I ...`).

| Script | Purpose |
|---|---|
| `fetch_selected.py` | Sizes the selected originals (plan pass), stops if the total is over `--budget-gb` (default 20), then downloads them into `data/raw/abo_originals/original/<path>` with a `manifest.jsonl`. The download is resumable. `--source objects` (default) uses the per-object S3 URLs. `--source index` uses tar byte ranges taken from the index. |
| `index_tar.py` | Resumable walk over the 512-byte headers of `abo-images-original.tar`, using HTTP Range requests. Writes `data/derived/originals_index/{members.jsonl,checkpoint.json}`. Supports `--resume`, `--max-members` and `--force`. This is a fallback only: a full walk is projected at about 31 h. |
| `proxy_selection.py` | Rebuilds the Phase 0 survey selection (6,440 image ids) so the download can be sized before the pipeline selection exists. |
| `tarwalk.py`, `abo_http.py` | Tar header parsing (ustar, GNU long names, PAX, base-256 sizes) and the keep-alive range client. |

```bash
python3 -I scripts/originals/fetch_selected.py --items <ids.txt|catalog.jsonl|.csv> --dry-run
python3 -I scripts/originals/fetch_selected.py --items <...> --workers 16
uv run pytest --no-cov -p no:cacheprovider scripts/originals/tests
```

The downloaded metadata is untrusted: image ids and paths are validated against strict regexes before they are used in URLs or file paths.
