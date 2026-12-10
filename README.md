# flatlay-brand-encoder

Domain-specific image encoders for **flat-lay clothing**, trained with **structural supervision (brand identity), not price**. The targets are open-set brand/collection clustering and 1-to-5-shot brand matching on unseen brands.

Weights: **https://huggingface.co/radagon213/flatlay-brand-encoder**

## Best pipeline (Dec 2026): 48.2 test 5-shot

Same encoder weights, plus match-time scores from close-up crops and from the frozen SigLIP2 image and text towers (`hf/flatlay_matcher.py`).

| test, 128 unseen brands | 1-shot | 5-shot, logos removed | 5-shot, with logos | latency per query |
|---|---:|---:|---:|---:|
| encoder alone | 24.9 | 43.0 | 49.0 | 26 ms |
| photo-only pipeline (close-ups + frozen image) | 25.3 | 44.1 | 50.7 | 128 ms |
| **full pipeline (+ brand-name and title text)** | **32.1** | **48.2** | **57.1** | **142 ms** |

The text scores need the candidate brands' names, so use the photo-only pipeline for anonymous brands.
The full ablation is in [`results/ablation_v3.md`](results/ablation_v3.md): sub-centers, anti-overfitting, a memory queue with same-type negatives, text-anchored training, 3-fold brand CV and the price stand-in.
Sub-centers (+0.3 over 3 CV folds), anti-overfitting (−1.2) and the memory queue (−2 to −3.5) did not help.

## Encoder results (test = 128 brands never seen in training, logos removed)

| model | 1-shot | 5-shot | NMI | ARI | pair AUC | 5-shot w/ logos | img/s (TITAN RTX) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv2-L, frozen | 9.5 | 11.9 | 28.5 | – | 60.7 | 11.9 | 101 |
| FashionSigLIP, frozen | 13.0 | 25.6 | 33.5 | – | 73.7 | 28.4 | ~1000 |
| FashionSigLIP, 6 blocks tuned | 14.9 | 28.5 | 37.8 | 7.7 | 73.5 | 30.8 | ~1000 |
| SigLIP2-SO400M, frozen | 16.2 | 30.9 | 37.6 | – | 77.3 | 39.1 | 68 |
| SigLIP2, 4 blocks tuned | 23.0 | 40.7 | 48.0 | 16.2 | 82.1 | 46.7 | 68 |
| **SigLIP2, 12 blocks tuned (best)** | **24.9** | **43.0** | **49.9** | **16.7** | **84.4** | **49.0** | 68 |

The 1-shot and 5-shot columns are per-brand averaged top-1 accuracy, with each query classified against all 128 test brands at once. Chance levels: accuracy 0.8%, pair AUC 50, NMI ~12.5, ARI 0.
On standard episodes, the best model scores 84.9 at 5-way 5-shot and 66.7 at 20-way 5-shot.

**Tried and rejected** (≤ +1.5 points): larger frozen encoders (SigLIP2-giant 1.2B, PE-Core-bigG 1.9B, SigLIP2 at 512px, DFN ViT-H), ensembles, multi-crop TTA, label propagation, CSLS hub correction, type-aware prototypes, type-homogeneous hard batches.
All metrics are in `results/`.

## Setup

- **Data:** about 72.8k Farfetch front flat-lays (5 garment types), each as an original photo plus a SAM3 logo-removed copy, resized to 576×768. Brand names are normalised (casing; Kids lines merged into the parent brand), giving 2,140 brands. *The data is not included (internal research use only).*
- **Split** (`scripts/make_splits.py`, seed 0): by brand, so no brand appears in more than one split. Val and test brands come only from brands with ≥10 items, stratified by size.
  train 54,152 items / 1,927 brands, val 6,723 / 85 (selection), test 11,970 / 128 (reported).
- **Protocol** (`scripts/evaluate.py`): per brand, k ∈ {1, 5} supports and the remaining items as queries, scored against a 128-way prototype classifier. Results are averaged per brand and over 5 support draws. Also reported: k-means (K = 128) NMI/ARI, mAP@R, and pair AUC with same-garment-type negatives.

## Method (`scripts/train.py`)

- Backbone: open_clip SigLIP2-SO400M-14-378, last N transformer blocks trainable, gradient checkpointing, fp16.
- Head: MLP to a 512-d embedding, L2-normalised.
- Loss: ArcFace over train brands (m = 0.25, s = 30) plus SupCon (τ = 0.07). PK batches of 16 brands × 4 items, with brands sampled ∝ √size.
- Logo invariance: each sample randomly uses the item's original or logo-removed photo.
- The checkpoint is picked by val 5-shot accuracy on unseen brands (best at the last of 2 epochs).

## Reproduce

```bash
pip install -r requirements.txt
export FLATLAY_ROOT=/path/to/workdir        # holds data/, feats/, runs/
python -I scripts/make_splits.py  $FLATLAY_ROOT/data/extracted/<dataset> $FLATLAY_ROOT/data/splits
python -I scripts/resize_cache.py $FLATLAY_ROOT/data/extracted/<dataset> $FLATLAY_ROOT/data/cache576
python scripts/embed.py siglip2_so val test && python scripts/evaluate.py $FLATLAY_ROOT/feats/siglip2_so test   # frozen baseline
python scripts/train.py siglip2_ft12 siglip2_so --blocks 12 --epochs 2 --lr 2e-5                                   # best model
python scripts/export_hf.py $FLATLAY_ROOT/runs/siglip2_ft12/best.pt siglip2_so out/siglip2-so400m-ft12
```
`experiments/` contains the exact run queues used. `hf/flatlay_encoder.py` is the standalone encoder loader, and `hf/flatlay_matcher.py` is the full few-shot pipeline. `analysis/` holds the ablation scripts (CV splits: `scripts/make_cv_splits.py`).

## Use the released weights

```python
from huggingface_hub import hf_hub_download
import importlib.util, PIL.Image
spec = importlib.util.spec_from_file_location("fe", hf_hub_download("radagon213/flatlay-brand-encoder", "flatlay_encoder.py"))
fe = importlib.util.module_from_spec(spec); spec.loader.exec_module(fe)
model = fe.load("siglip2-so400m-ft12")
emb = model.embed([PIL.Image.open("garment.jpg")])   # (N, 512)
```

## Findings
- Text-supervised encoders beat image-only DINO by about 19 points: web captions carry brand style.
- Brand fine-tuning is the main lever (+12). Scaling the frozen model is not (+3 at 3–10x the cost).
- Without logos, errors are confusions within a niche (luxury puffers, premium denim). Brands with 150+ items score 34% (48% for brands with 10–19 items); the full pipeline lifts them to 41%.
- Ceiling: a linear probe trained on half of each test brand reaches only 52% without logos. Data scaling gives about +2.5 points per doubling of brands. Further gains need new signal (multi-view/zoom shots, multiple retailers, collection labels).

Code: MIT. Weights: research-only (see the HF repo).
