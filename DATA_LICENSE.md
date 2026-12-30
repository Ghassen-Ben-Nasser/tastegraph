# Data and model licenses

Tastegraph's source code is MIT-licensed (see [`LICENSE`](LICENSE)). That license does **not**
cover the catalog data or the model weights. This file covers both: the **catalog data**, which
Tastegraph uses and partly redistributes, and the **pretrained models** whose outputs ship with
the demo.

## Catalog data: Amazon Berkeley Objects (ABO)

The furniture, lighting, rug and decor catalog comes from the **Amazon Berkeley Objects (ABO)**
dataset. ABO is licensed under the
**[Creative Commons Attribution 4.0 International Public License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**.
Tastegraph uses it under that license.

**Attribution**, as the dataset's `README.md` asks (shipped in `abo-listings.tar`; checked
2026-12-30):

> Credit for the data, including all images and 3d models: **Amazon.com**.
>
> Credit for building the dataset, archives and benchmark sets: Matthieu Guillaumin
> (Amazon.com), Thomas Dideriksen (Amazon.com), Kenan Deng (Amazon.com), Himanshu Arora
> (Amazon.com), Jasmine Collins (UC Berkeley) and Jitendra Malik (UC Berkeley).
>
> Source: https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html ·
> License: https://creativecommons.org/licenses/by/4.0/

Dataset paper:

> Jasmine Collins, Shubham Goel, Kenan Deng, Achleshwar Luthra, Leon Xu, Erhan Gundogdu, Xi Zhang,
> Tomas F. Yago Vicente, Thomas Dideriksen, Himanshu Arora, Matthieu Guillaumin, Jitendra Malik.
> **"ABO: Dataset and Benchmarks for Real-World 3D Object Understanding."** *Proceedings of the
> IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022. arXiv:2110.06199.

```bibtex
@inproceedings{collins2022abo,
  title     = {ABO: Dataset and Benchmarks for Real-World 3D Object Understanding},
  author    = {Collins, Jasmine and Goel, Shubham and Deng, Kenan and Luthra, Achleshwar and
               Xu, Leon and Gundogdu, Erhan and Zhang, Xi and Yago Vicente, Tomas F. and
               Dideriksen, Thomas and Arora, Himanshu and Guillaumin, Matthieu and Malik, Jitendra},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022}
}
```

### What Tastegraph uses

| ABO part | How it is obtained | Used for |
|---|---|---|
| `abo-listings.tar` (product metadata, the license, the README) | Downloaded by `make seed`, verified by size and SHA-256 (`infra/scripts/seed.sh`) | Titles, categories, materials, colours, styles, brands |
| `abo-images-small.tar` (catalog images, at most 256 px) | Downloaded by `make seed`, verified the same way; never extracted, read by offset | 256 px thumbnails, embeddings, cleaning |
| Original-resolution catalog images, **only for the kept items** | Fetched one object at a time from the ABO bucket's `images/original/` prefix (`scripts/originals/fetch_selected.py`), checked against each object's ETag | 512 px and 1024 px display variants |

The full license text is in the listings archive as `LICENSE-CC-BY-4.0.txt`. `make seed`
extracts it to `data/raw/abo/LICENSE-CC-BY-4.0.txt`, which is not committed (`data/raw/` is
git-ignored). The canonical copy is https://creativecommons.org/licenses/by/4.0/legalcode.

### What is redistributed

| Where | ABO-derived content |
|---|---|
| **This repository** | Screenshots under `docs/qa/` taken from the running app. They show resized ABO product images, titles and categories. No ABO archive, raw listing file or original image is committed. Neither are the generated media (`data/media/`) or the stage caches (`data/derived/`). |
| **A running Tastegraph instance** (local stack or a deployed demo) | Resized image variants (256, 512 and 1024 px, AVIF and WebP) and blur placeholders; display titles cleaned from the ABO item names; category, material, colour, style and brand values; image embeddings, PCA, UMAP coordinates and clusters derived from the images, served through the API (for example `GET /v1/catalog/map`). |
| **Evaluation reports** (`docs/eval/`) | Aggregate metrics, plus the persona prompts and attribute names used to simulate designers. No ABO images or item names. |

The Playwright visual baselines (`apps/web/e2e/__screenshots__/`) use the mock API's generated
SVG placeholders, not ABO images.

### Changes made (CC BY 4.0 §3(a)(1)(B))

Tastegraph does **not** redistribute ABO unchanged. The pipeline (`services/pipeline`) makes
these changes, except where an item says otherwise. Every threshold and count is in
[`docs/data/pipeline_report.md`](docs/data/pipeline_report.md).

1. **Subset selection.**
   - Keeps only furniture, lighting, rug, storage and design-decor product types, through an
     allowlist with exclusion rules (see `docs/adr/ADR-0001-dataset.md`).
   - Keeps only English-language listings with a main image.
   - Removes duplicates: by `item_id`, by shared main image, by colour-variant and design
     family, by model line, and by perceptual-hash and embedding near-duplicate detection.
   - Removes broken, low-resolution, swatch and non-product-shot images, and images that carry
     a brand mark or promotional overlay.
   - Replaces room-scene main images with a studio alternate from the same listing, or drops the
     item.
   - Caps each category and design family for balance.
2. **Image derivatives.** The served image of each kept item (from `abo-images-small`, and from
   the matching original for the 512 and 1024 px widths) is padded to a square, resized (never
   upscaled) and re-encoded as AVIF and WebP, with a tiny blur placeholder.
3. **Derived data.** Image embeddings computed with the models listed below, plus PCA and UMAP
   projections and k-medoids clusters.
4. **Metadata normalization.**
   - Keeps English values only.
   - Maps free text to coarse material buckets, standardized colours and a curated style
     vocabulary.
   - The API shortens item names into display titles when it loads the catalog
     (`services/api/src/tastegraph_api/catalog_store.py`, `display_title`).
   - Fixes known artefacts. For example, `material = "stone"` on Stone & Beam listings is a brand
     leak and is treated as missing.
   - Some values may be **imputed**, and marked as such, for evaluation only.
5. **Facet labels** shown in the UI are zero-shot text-probe guesses. They are **not** part of
   ABO, and Amazon.com does not endorse them.

Neither Amazon.com nor the ABO authors endorse Tastegraph. Product and brand names appear only
as catalog metadata.

**In the UI.** Every page carries this footer (`apps/web/src/components/site-footer.tsx`):

> Product images and metadata: Amazon Berkeley Objects (ABO) dataset, licensed under CC BY 4.0.
> Images may have been resized and filtered. Tastegraph is an independent demo and is not
> affiliated with the dataset's publishers.

"Amazon Berkeley Objects (ABO) dataset" links to the ABO page, and "CC BY 4.0" links to the
license. When the web is built with `NEXT_PUBLIC_REPO_URL`, the footer also links to this file.

## Pretrained models

The models run **offline**, in the pipeline and the evaluation harness only. The API never
imports torch or a model (`services/api/pyproject.toml`, ADR-0006). Only the models' outputs
(vectors, projections, facet-label vectors) ship with the demo; the weights are not
redistributed. The revisions below are the Hugging Face `main` commits as of 2026-12-29. The
pipeline records the exact revision in every stored embedding row's `model_version` (ADR-0002).

| Role | Model (Hugging Face id) | Revision | License | Used where |
|---|---|---|---|---|
| Semantic/style image embedding; zero-shot filters; text vectors for facet-label phrases | `google/siglip2-base-patch16-256` | `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab` | Apache-2.0 | Pipeline (offline). The label phrases are embedded once and stored with the catalog (`services/pipeline/src/tastegraph_pipeline/labels.py`). |
| Visual/structural image embedding | `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | Apache-2.0 | Pipeline (offline) |
| Held-out model for simulation ground truth only (never used by a strategy, never served) | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | `1a25a446712ba5ee05982a381eed697ef9b435cf` | MIT | Evaluation harness (offline) |

Notes:

- **SigLIP 2:** Tschannen et al., *SigLIP 2: Multilingual Vision-Language Encoders with Improved
  Semantic Understanding, Localization, and Dense Features*, arXiv:2502.14786.
- **DINOv2:** Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*,
  arXiv:2304.07193.
- **LAION CLIP ViT-B/32:**
  - Trained by LAION on LAION-2B with OpenCLIP (Ilharco et al., OpenCLIP, MIT license; Cherti et
    al., *Reproducible scaling laws for contrastive language-image learning*, CVPR 2023).
  - Its model card states that "any deployed use case of the model … is currently out of scope".
  - Tastegraph therefore uses it **only** in the offline evaluation harness, which is never
    deployed, to define hidden tastes for simulated users. It never ranks, filters or labels
    anything a user sees.
- **Libraries:** Hugging Face `transformers` (Apache-2.0) and PyTorch (BSD-3-Clause), used only
  by the offline pipeline.

## Fonts

The web app ships Albert Sans, Newsreader and JetBrains Mono, each under the SIL Open Font
License 1.1. The footer credits them.
