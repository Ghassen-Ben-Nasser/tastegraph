# ADR-0002: Embedding models (SigLIP 2 + DINOv2), versions, normalization, hybrid

- **Status:** Accepted for model ids, pooling, normalization and storage. **Proposed** for the
  hybrid weight `w` and the DINOv2 pooling ablation; both get fixed by ablation on *tuning* users
  in Phase 2. On-device cost (Phase 1, M3 Pro MPS, fp32): SigLIP 2 12.18 ms/image, DINOv2
  13.65 ms/image; Phase 2 re-measurement on a loaded machine: SigLIP 2 15.65, DINOv2 15.26,
  held-out CLIP B/32 2.58 ms/image; see "On-device cost" below. Phase 2 serves the hybrid at
  `w = 0.5` (the pipeline's `HYBRID_W`) until the tuning-user ablation picks `w`.
- **Date:** 2026-12-29

## Context

The brief (§2.2) asks for at least two image representations that the eval compares:

- a SigLIP or OpenCLIP model for "semantic/style" similarity;
- DINOv2 for "visual/structural" similarity;
- optionally a hybrid.

ADR-0007 additionally needs a **third, held-out** model whose space no strategy runs in, to
define hidden tastes for simulated users, including text personas (so it needs a text tower).

Constraints:

- Images are ABO `small`, downscaled to 256 px (ABO README).
- Compute is local: Apple M3 Pro with MPS, no GPU rental.
- `packages/ml` sees only `CatalogView` (embeddings N×D float32, L2-normalized, one space per
  view).
- Postgres stores `embeddings(item_id, model, model_version, dim, vec)`.
- pgvector's HNSW index supports `vector` up to 2,000 dimensions and `halfvec` up to 4,000
  (pgvector README).

## Options considered

All facts below were checked on 2026-12-29 against the Hugging Face API, the repos'
`config.json` / `preprocessor_config.json`, and the safetensors headers (fetched via HTTP Range
requests; see Measurements).

| Candidate | License | Input | Image embedding | Weights file | Notes |
|---|---|---|---|---|---|
| `google/siglip2-base-patch16-224` | Apache-2.0 | 224² (resize, no crop), mean/std 0.5 | 768 | 1,500,800,904 B | Would downscale our 256 px sources to 224 px. |
| **`google/siglip2-base-patch16-256`** | Apache-2.0 | **256²**, mean/std 0.5 | **768** (MAP-head pooled `get_image_features`) | 1,500,985,224 B | Matches ABO's 256 px source; 16×16 = 256 patches (position table 256×768). |
| `google/siglip2-base-patch16-384` | Apache-2.0 | 384² | 768 | — | Would upsample 256 px sources: 2.25× the tokens with no new pixels. |
| `facebook/dinov2-base` | Apache-2.0 | Default processor: shortest edge 256 → **center-crop 224**; ImageNet mean/std; patch 14 | 768 (CLS) | 346,345,912 B | Pretrained at 518 px (position table 1370 = 37² + 1). |
| `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | MIT (model card: "any deployed use case … out of scope") | 224², center crop, patch 32 | 512 (projected); text tower 512, 77 tokens | 605,157,884 B | Held-out candidate. Card reports 66.6% zero-shot ImageNet-1k top-1. |
| OpenCLIP as the *primary* semantic model | MIT | — | — | — | Rejected as primary: SigLIP 2 is the newer recipe (the model card lists a decoder loss, global-local and masked prediction losses, and aspect-ratio/resolution adaptability). It also keeps CLIP free to be the held-out model. |

Parameter counts come from summing the tensor shapes in the safetensors headers:

| Model | Total params | Vision side |
|---|---:|---:|
| SigLIP 2 base/256 | 375,234,050 | 92,930,306 |
| DINOv2 base | 86,580,480 | 86,580,480 |
| CLIP B/32 | 151,277,440 | 87,849,267 (non-text tensors) |

Most of SigLIP 2's weight file is its multilingual text vocabulary: `text_model.embeddings.token_embedding.weight` has shape [256000, 768], or 196.6 M parameters.

## Decision

1. **Semantic/style space:** `google/siglip2-base-patch16-256`, revision
   `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`.
   - The embedding is `model.get_image_features(...)` (attention-pooled MAP head), 768-d.
   - The same model's text tower is used for zero-shot cleaning filters (ADR-0001) and facet
     *labels*. Text prompts are lowercased and padded to `max_length=64`, the text position-table
     length (64×768), as the SigLIP docs require.
   - The NaFlex variant (native aspect ratio) is deferred because of its variable sequence length
     and newer API surface.
2. **Visual/structural space:** `facebook/dinov2-base`, revision
   `f9e44c814b77203eaa57a6bdbbd535f21ede1415`.
   - The embedding is **`pooler_output` = the final-layer-normed CLS token** (768-d).
   - Why CLS: it is the representation DINOv2 trains for global image-level similarity (its
     image-level DINO loss acts on the CLS token, while the iBOT loss acts on patch tokens). Mean-pooled patch tokens weight background patches
     equally, and on white-background product shots most patches are background.
   - Ablation (Phase 2, tuning users only): CLS vs mean-patch vs concat[CLS, mean-patch] (1,536-d;
     the combination DINOv2 uses for its linear-probe evaluation). The CLS choice is reversed by
     an ADR amendment only if another variant wins on tuning users.
3. **Held-out ground-truth space (eval only, never served):**
   `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, revision `1a25a446712ba5ee05982a381eed697ef9b435cf`,
   loaded through `transformers` (`CLIPModel`). 512-d image and text embeddings. See ADR-0007.
   - Why this model: it uses a different training corpus (LAION-2B vs WebLI), a different
     objective (softmax contrastive vs sigmoid) and a different patching (32 vs 16 px) from
     SigLIP 2. It is cheap (49 patch tokens per image), MIT-licensed, and has a text tower for
     personas.
   - Its "not for deployment" caveat is honoured by never using it in the product.
4. **Preprocessing (identical for all three models): pad to square on white (RGB 255), then
   resize.** SigLIP 2 resizes to 256 and CLIP to 224, each with its own mean/std. DINOv2 resizes
   to 224, giving 16×16 patches of 14 px.
   - This replaces DINOv2's and CLIP's default center crop. The crop would cut the ends off wide
     items such as sofas, rugs and benches.
   - The preprocessing is versioned as `pad-white-square/v1`.
5. **Normalization:** each vector is L2-normalized in float32 at write time. The pipeline asserts
   `|‖v‖ − 1| < 1e-4`.
   - PCA for `CatalogView.reduced` is fitted per model version on the cleaned catalog.
   - The PCA dimension is chosen by ablation in Phase 2 (ADR-0004).
6. **Storage and versioning:**
   - One row per (item, model, model_version) in `embeddings`.
   - `model` is the HF id. `model_version` is `<hf revision sha[:12]>+<preprocessing version>`,
     for example `3f9f96cb90da+pad-white-square/v1`.
   - Values are stored as pgvector **`vector` (float32)**, never truncated. At 768-d each vector
     is 3,072 B, so about 19.8 MB per model for 6,440 items (6,440 × 768 × 4 B). `halfvec` is
     unnecessary at this scale; ADR-0003 may revisit it only if HNSW memory measurements say so.
   - Re-embedding writes new `model_version` rows. A backfill job then switches the active
     version, so the old rows stay readable and nothing goes down.
7. **Hybrid:** for unit vectors `s` (SigLIP 2) and `d` (DINOv2), `h = [√w · s ; √(1−w) · d]`,
   1,536-d.
   - Then `‖h‖ = 1` exactly, and `cos(h₁, h₂) = w·cos_s + (1−w)·cos_d`. The weight is therefore
     directly interpretable as the share of similarity coming from each model.
   - 1,536 < 2,000, so the hybrid fits the pgvector HNSW `vector` limit.
   - `w ∈ {0.25, 0.5, 0.75}` is chosen by ablation on **tuning** users. `w = 0` and `w = 1` are
     reported too: they equal the pure models up to a constant.
   - The hybrid is stored as its own `model = "hybrid:siglip2+dinov2"` with
     `model_version = "w=<w>+<both versions>"`. It is not stored separately from the components.
   - **Served, not eval-only** (orchestrator decision, 2026-12-29): `hybrid` is a value of the
     OpenAPI `EmbeddingModelName` enum next to `siglip2-base` and `dinov2-base`, so sessions and
     Lab can select it.
   - Caveat for the narrative: the two models' cosine distributions differ, so `w = 0.5` is not
     "equal influence" on rankings. Phase 2 reports each model's mean and std of pairwise cosine
     on the catalog to interpret this.
8. **Runtime:** all image embedding happens offline in `services/pipeline` (PyTorch +
   transformers on MPS). The API never loads image towers.

## Consequences

- Two genuinely different representations (language-supervised vs self-supervised) give the
  SigLIP-vs-DINOv2 comparison a real hypothesis to test.
- SigLIP 2's 1.5 GB download is dominated by its multilingual text embedding table. That is
  irrelevant offline, but it matters if the API ever loads the text tower for facet labels. The
  alternative is to precompute label-probe text embeddings offline for a fixed vocabulary
  (preferred; ADR-0006).
- Pad-to-square changes the embedding relative to the reference preprocessing. That is intended,
  and versioned.
- Keeping CLIP out of the product means facet labels and filters come only from SigLIP 2.

## Measurements

```bash
# Model metadata, license, revision (HF API)
curl -s https://huggingface.co/api/models/google/siglip2-base-patch16-256
# Config / preprocessing
curl -sL https://huggingface.co/<id>/resolve/main/{config,preprocessor_config}.json
# Weight file sizes
curl -sIL https://huggingface.co/<id>/resolve/main/model.safetensors | grep -i x-linked-size
# Tensor shapes and parameter counts without downloading the weights
python3 -I scripts/survey/safetensors_header.py google/siglip2-base-patch16-256 head.probe position_embedding token_embedding
python3 -I scripts/survey/safetensors_header.py facebook/dinov2-base cls_token patch_embeddings position_embeddings
python3 -I scripts/survey/safetensors_header.py laion/CLIP-ViT-B-32-laion2B-s34B-b79K visual_projection text_projection
```

Verified outputs:

- SigLIP 2 256: `vision_model.head.probe [1,1,768]`, `position_embedding [256,768]`,
  `patch_embedding [768,3,16,16]`, text `position_embedding [64,768]`; 375,234,050 params.
- DINOv2 base: `cls_token [1,1,768]`, `patch_embeddings [768,3,14,14]`,
  `position_embeddings [1,1370,768]`; 86,580,480 params.
- CLIP B/32: `visual_projection [512,768]`, `text_projection [512,512]`; 151,277,440 params.

**Pinned downloads only (Phase 2 review SEC-P2-05, 2026-12-30).** The Phase 0 timing script
`scripts/survey/time_embedders.py` called `from_pretrained(model_id)` with no revision and no
`use_safetensors`, so running it pulled a moving `main` and could unpickle a `.bin`. No number in
this ADR comes from it: every on-device figure below comes from `tastegraph-pipeline bench-embed`,
which uses the pinned registry. The script is deleted. The test
`services/pipeline/tests/test_phase2_review_fixes.py::test_every_from_pretrained_pins_a_revision_and_safetensors`
parses every `.py` under `services/`, `packages/` and `scripts/`. It fails on any
`from_pretrained` call without `revision=`, and on any model-weights call without
`use_safetensors=True`.

**On-device cost on M3 Pro MPS (measured in Phase 1, 2026-12-29).**

Measured with the pipeline's own embedder (`services/pipeline/src/tastegraph_pipeline/embedders.py`:
the pinned revisions above, fp32, pad-to-white-square preprocessing, L2-normalised output) on
real ABO 256 px catalog images from the images stage, not synthetic tensors. Apple M3 Pro,
macOS 26.0.1, torch 2.16.0, transformers 5.27.1. "Forward" is model time per image after one
warm-up batch, including the host-to-device copy. The median is over repeats.

```bash
uv run tastegraph-pipeline bench-embed --model siglip2-base --n 512 --batch-size 32 --repeats 5
uv run tastegraph-pipeline bench-embed --model siglip2-base --n 512 --batch-size 64 --repeats 3
uv run tastegraph-pipeline bench-embed --model siglip2-base --n 128 --batch-size 32 --repeats 3 --device cpu
uv run tastegraph-pipeline bench-embed --model dinov2-base  --n 512 --batch-size 32 --repeats 5
```

| Model | Device | Batch | Forward ms/image (median) | All repeats | CPU preprocess ms/image |
|---|---|---:|---:|---|---:|
| SigLIP 2 base/16 256 | MPS | 32 | 12.18 | 12.06, 12.75, 12.18, 12.27, 11.92 | 0.95 |
| SigLIP 2 base/16 256 | MPS | 64 | 11.77 | 11.77, 11.77, 11.75 | 0.87 |
| SigLIP 2 base/16 256 | CPU | 32 | 48.62 | 48.35, 49.02, 48.62 | 0.97 |
| DINOv2 base/14 224 | MPS | 32 | 13.65 | 13.26, 13.65, 13.95, 13.16, 13.97 | 1.36 |

In the pipeline itself (`tastegraph-pipeline seed --limit 1000`, embed stage manifest):

- On 1,000 images, SigLIP 2 ran at 12.25 ms/image steady state, with a 0.51 s first batch and
  13.5 s total embed time.
- On the whole capped catalog of 6,440 images (`--limit 0`), it ran at 12.86 ms/image, 93.3 s in
  total.
- The largest |‖v‖ − 1| after normalisation was 2.3e-8.

Consequences:

- Offline embedding of the whole catalog takes minutes on a laptop, so re-embedding after a
  preprocessing change is cheap.
- A request-time image or text query (Phase 2+, if it is ever needed) costs about 12 ms on MPS
  and about 49 ms on CPU per image. That fits the latency budget even on a CPU-only host, but it
  is not free.
- Phase 1 did not time CLIP B/32. Phase 2 does, because the held-out space is now embedded (see
  below).

**Phase 2 re-measurement (2026-12-29, same machine and software).** The machine was shared with
other workloads during this run (`uptime` load average 15 to 20), so these numbers
are 12 to 28 % slower than the Phase 1 table for the same models; neither set is a best case.

```bash
uv run tastegraph-pipeline bench-embed --model siglip2-base --n 512 --batch-size 32 --repeats 3
uv run tastegraph-pipeline bench-embed --model dinov2-base  --n 512 --batch-size 32 --repeats 3
uv run tastegraph-pipeline bench-embed --model clip-heldout --n 512 --batch-size 32 --repeats 3
```

| Model | Device | Batch | Forward ms/image (median) | All repeats | CPU preprocess ms/image |
|---|---|---:|---:|---|---:|
| SigLIP 2 base/16 256 | MPS | 32 | 15.65 | 15.25, 15.66, 15.65 | 1.71 |
| DINOv2 base/14 224 | MPS | 32 | 15.26 | 15.31, 15.17, 15.26 | 1.70 |
| CLIP B/32 224 (held-out) | MPS | 32 | 2.58 | 2.58, 2.57, 2.61 | 1.62 |

The embed stage on the whole capped catalog (`uv run tastegraph-pipeline embed`, 6,440 images,
embed manifest `data/derived/embed/<key>/manifest.json`):

| Model | dim | Steady ms/image | Total embed s | Model load s | max \|‖v‖ − 1\| |
|---|---:|---:|---:|---:|---:|
| SigLIP 2 | 768 | 15.07 | 118.3 | 7.6 | 2.9e-8 |
| DINOv2 | 768 | 15.94 | 118.1 | 2.6 | 5.8e-9 |
| CLIP B/32 (held-out) | 512 | 2.62 | 29.4 | 213.0 (includes the first download of the 605,157,884-byte weights) | 1.4e-8 |
| hybrid (derived, no network) | 1,536 | — | 0.13 | — | 1.1e-8 |

- Per-model vectors are cached by model spec, embedder code and images stage
  (`data/derived/embed_vectors/<model>/<key16>/`). A prompt or hybrid change re-runs only the
  zero-shot text tower and the concatenation: 7.3 s on the whole catalog instead of about 8 min.
- **Held-out CLIP** (`laion/CLIP-ViT-B-32-laion2B-s34B-b79K` at revision
  `1a25a446712ba5ee05982a381eed697ef9b435cf`): 224 px, CLIP mean/std, bicubic, `image_embeds`
  after the visual projection, 512-d. Its spec is `served = False`. The load stage refuses it,
  so it is never in Postgres, and it is written only to the eval bundle (`emb_clip_heldout`).
  The 40 persona prompts of `packages/eval/configs/personas.toml` are embedded with its text
  tower (`persona_text_emb`, 40 × 512). Sanity check on the bundle: the top-5 catalog items by
  CLIP image-text cosine for "an industrial black metal bar stool" were 5 stools, and for
  "a mid-century modern walnut lounge chair" 5 chairs.

**Hybrid and the "equal influence" caveat.** Mean and std of pairwise cosine on a 2,000-item
sample of the whole catalog (embed manifest `hybrid.pairwise_cosine`, seed 0):

| Space | Mean pairwise cosine | Std |
|---|---:|---:|
| SigLIP 2 | 0.5996 | 0.0803 |
| DINOv2 | 0.1512 | 0.1476 |
| hybrid, `w = 0.5` | 0.3754 | 0.1044 |

The hybrid cosine is exactly `w·cos_s + (1 − w)·cos_d`. DINOv2's cosine has about 1.8× the
spread of SigLIP 2's, so at `w = 0.5` the hybrid ranking follows DINOv2 more than SigLIP 2 within
a neighbourhood. A spread-matched weight would be
`w / (1 − w) = 0.1476 / 0.0803`, that is `w ≈ 0.65`. That is a candidate for the ablation, not a
decision. The `w` grid {0.25, 0.5, 0.75} stays as decided above.

### Amendment (Phase 5, 2026-12-30): brand-mark prompts (zero-shot prompt set v4, QA3-X01)

The SigLIP 2 text tower gets two more zero-shot kinds that score brand marks in the photo:
`badge_strip`, a row of warranty / certification seals printed under the piece, and
`logo_overlay`, a logo, watermark or promotional text added to the image. Each kind has one
prompt (`tastegraph_pipeline/zeroshot.py`, `BRAND_MARK_PROMPTS`). The score is a logit margin
over the product kind. The kinds are not part of `p_non_product`, so the non-product filter and
its 0.95 threshold are unchanged. The models, the revisions and the image vectors are unchanged:
the vector cache is keyed on the images stage, so only the text tower re-runs. The dedupe
stage removes an item at badge margin ≥ 3.75 or logo margin ≥ 2.0 (outside wall art). The
thresholds, the contact sheets and the counts are in ADR-0001 (Phase 5 amendment) and
[docs/data/pipeline_report.md](../data/pipeline_report.md). On the 5,965 ingested items, the
margin quantiles were badge p50 −1.40 / p99 6.38, and logo p50 −5.10 / p99 0.93 (embed
manifest `zeroshot`).

### Amendment (Phase 5 re-review, 2026-12-30): status of `w` and DINOv2 pooling (review N-03)

The Status line above is superseded for its two **Proposed** items:

- **Hybrid weight `w`: decided, `w = 0.5` kept.** The Phase 5 tuning study ran the `w`
  ablation on tuning users (rule S / W of the ADR-0007 Phase 5 amendment; bundle parts
  re-mixed, the served hybrid equals the 0.5 mix to 1.5e-8). Against `w = 0.5` on G2
  NDCG@24 at budget 23, `w = 0.25` gives B −0.044 [−0.087, +0.0001] and hybrid −0.073
  [−0.114, −0.033]; `w = 0.75` gives B +0.002 [−0.048, +0.051] and hybrid +0.014 [−0.030,
  +0.058]. Neither qualifies under the rule (`docs/eval/tuning/rules.json`,
  `rule_SW.w`, `w_adopted: null`), so the pipeline's `HYBRID_W = 0.5` stays.
- **DINOv2 pooling: a fixed design choice, not ablated.** The DINOv2 vector is the CLS token
  as described under "Decision". An ablation of the pooling needs a re-embed of the catalog,
  which the Phase 5 study did not include; it is not planned until a catalog re-embed happens
  for another reason.

## References

- Tschannen et al., *SigLIP 2*, arXiv:2502.14786; https://huggingface.co/google/siglip2-base-patch16-256
- Zhai et al., *Sigmoid Loss for Language Image Pre-Training (SigLIP)*, ICCV 2023, arXiv:2303.15343
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, arXiv:2304.07193; https://huggingface.co/facebook/dinov2-base
- Cherti et al., *Reproducible scaling laws for contrastive language-image learning*, CVPR 2023; https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K
- pgvector README (vector types and HNSW dimension limits): https://github.com/pgvector/pgvector
- ABO README (256 px small images): `data/raw/abo/README.md`
