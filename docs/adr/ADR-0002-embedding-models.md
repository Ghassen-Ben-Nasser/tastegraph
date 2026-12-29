# ADR-0002: Embedding models (SigLIP 2 + DINOv2), versions, normalization, hybrid

- **Status:** Accepted for model ids, pooling, normalization and storage. **Proposed** for the
  hybrid weight `w` and the DINOv2 pooling ablation; both get fixed by ablation on *tuning* users
  in Phase 2. On-device cost: **TBD (Phase 1)**.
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

**On-device cost on M3 Pro MPS: TBD (Phase 1).**

- A timing run was started with
  `uv run --no-project --python 3.12 --with torch --with transformers --with pillow --with numpy python scripts/survey/time_embedders.py --models facebook/dinov2-base laion/CLIP-ViT-B-32-laion2B-s34B-b79K --n 32 --batch 32 --repeats 5`.
- It was stopped after 13 minutes. The Hugging Face download ran at about 111 KB/s (xet client
  log: "predicted bandwidth = 111558"), because the 3.25 GB image archive was downloading over
  the same link. No timing number exists yet.
- SigLIP 2 was excluded from the Phase 0 run on purpose: its 1.5 GB file alone exceeds the
  1.5 GB download budget for this check.
- The Phase 1 pipeline agent reruns the script (adding `google/siglip2-base-patch16-256`) on real
  ABO images and records ms/image here.
- The only structural comparison available now: SigLIP 2/256 and DINOv2/224 both process 256
  patch tokens through a ViT-B (width 768), while CLIP B/32 processes 49.

## References

- Tschannen et al., *SigLIP 2*, arXiv:2502.14786; https://huggingface.co/google/siglip2-base-patch16-256
- Zhai et al., *Sigmoid Loss for Language Image Pre-Training (SigLIP)*, ICCV 2023, arXiv:2303.15343
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, arXiv:2304.07193; https://huggingface.co/facebook/dinov2-base
- Cherti et al., *Reproducible scaling laws for contrastive language-image learning*, CVPR 2023; https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K
- pgvector README (vector types and HNSW dimension limits): https://github.com/pgvector/pgvector
- ABO README (256 px small images): `data/raw/abo/README.md`
