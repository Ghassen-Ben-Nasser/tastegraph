# Data and model licenses

Tastegraph's source code is MIT-licensed (see [`LICENSE`](LICENSE)). That license does **not**
cover the data or the model weights. This file covers the **catalog data** and the
**pretrained models** whose outputs ship with the demo.

## Catalog data: Amazon Berkeley Objects (ABO)

The furniture, lighting and decor catalog comes from the **Amazon Berkeley Objects (ABO)**
dataset. It is used under the
**[Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**.

> **Amazon Berkeley Objects** © Amazon.com, licensed under CC BY 4.0.
> Credit for the data, including all images and 3D models: **Amazon.com**.
> Credit for building the dataset, archives and benchmark sets: Matthieu Guillaumin (Amazon.com),
> Thomas Dideriksen (Amazon.com), Kenan Deng (Amazon.com), Himanshu Arora (Amazon.com),
> Jasmine Collins (UC Berkeley) and Jitendra Malik (UC Berkeley).
> Source: https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html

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

### Changes made (CC BY 4.0 §3(a)(1)(B))

Tastegraph does **not** redistribute ABO unchanged. The pipeline (`services/pipeline`) makes these
changes:

1. **Subset selection.**
   - Keeps only furniture, lighting, rug, storage and decor product types (see
     `docs/adr/ADR-0001-dataset.md`).
   - Keeps only English-language listings with a main image.
   - Removes duplicates by `item_id`, by shared main image, by colour-variant family, and by
     perceptual-hash / embedding near-duplicate detection.
   - Removes broken, low-resolution, swatch and non-product-shot images.
   - Caps each category for balance.
2. **Image derivatives.** Main images from `abo-images-small` are re-encoded into resized
   thumbnail variants (AVIF/WebP) and tiny blur placeholders.
3. **Derived data.** Computes image embeddings with the models listed below, plus PCA and UMAP
   projections and k-medoids clusters.
4. **Metadata normalization.**
   - Keeps English values only.
   - Maps free text to coarse material buckets, standardized colours and a curated style
     vocabulary.
   - Fixes known artefacts. For example, `material = "stone"` on Stone & Beam listings is a brand
     leak and is treated as missing.
   - Some values may be **imputed** (marked as such) for evaluation only.
5. **Facet labels** shown in the UI are zero-shot text-probe guesses. They are **not** part of
   ABO, and Amazon.com does not endorse them.

Neither Amazon.com nor the ABO authors endorse Tastegraph. ABO product names and brand names are
shown only as catalog metadata.

The full license text is shipped with the raw data as `data/raw/abo/LICENSE-CC-BY-4.0.txt` (not
committed; `data/raw/` is gitignored). The canonical copy is at
https://creativecommons.org/licenses/by/4.0/legalcode.

**UI footer text** (short form):

> Catalog images and data: Amazon Berkeley Objects © Amazon.com, CC BY 4.0. Filtered, resized
> and embedded by Tastegraph. [Details](/about#data)

## Pretrained models

The models are used **offline** to compute embeddings, except where noted otherwise. Only their
outputs (vectors, projections, labels) ship with the demo; model weights are not redistributed.
The revision hashes below are the Hugging Face `main` commits as of 2026-12-29. The pipeline
records the exact revision with every stored embedding row (ADR-0002).

| Role | Model (Hugging Face id) | Revision | License | Used where |
|---|---|---|---|---|
| Semantic/style image embedding; zero-shot filters and facet-label text probes | `google/siglip2-base-patch16-256` | `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab` | Apache-2.0 | Pipeline (offline). The text tower may also run in the API for facet labels (TBD in ADR-0006). |
| Visual/structural image embedding | `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | Apache-2.0 | Pipeline (offline) |
| Held-out model for simulation ground truth only (never used by any strategy, never served) | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | `1a25a446712ba5ee05982a381eed697ef9b435cf` | MIT | Evaluation harness (offline) |

Notes:

- **SigLIP 2:** Tschannen et al., *SigLIP 2: Multilingual Vision-Language Encoders with Improved
  Semantic Understanding, Localization, and Dense Features*, arXiv:2502.14786.
- **DINOv2:** Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*,
  arXiv:2304.07193.
- **LAION CLIP ViT-B/32:**
  - Trained by LAION on LAION-2B with OpenCLIP (Ilharco et al., OpenCLIP, MIT license; Cherti et
    al., *Reproducible scaling laws for contrastive language-image learning*, CVPR 2023).
  - Its model card states that "any deployed use case of the model … is currently out of scope".
  - Tastegraph therefore uses it **only** in the offline, non-deployed evaluation harness, to
    define hidden tastes for simulated users. It is never used to rank, filter or label anything
    a user sees.
- **Libraries:** Hugging Face `transformers` (Apache-2.0) and PyTorch (BSD-3-Clause), used only
  by the offline pipeline.
