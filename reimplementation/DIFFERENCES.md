# Differences between the midterm code and the reimplemented code

Midterm version: `clip/model.py` (local features inside the CLIP transformer layers) and `eval_all_scores.py` (scores).
Reimplemented version: `reimplementation/glmcm_reimplemented.py`.

## What GL-MCM does

GL-MCM gives an image a score that says how in-distribution (ID) it is. It uses CLIP without training:

1. the image is compared with a text prompt for every ID class ("a photo of a {class}"),
2. MCM uses the global feature of the whole image (CLS token),
3. L-MCM uses local features, one for each 16x16 patch (14x14 = 196 patches),
4. GL-MCM adds them: `S_GL-MCM = S_MCM + lambda * S_L-MCM`.

The reimplementation writes each of these steps as its own function. The functions are nested like the method: `gl_mcm_score()` (Block 3) calls `mcm_score()` (Block 3.1), `l_mcm_score()` (Block 3.2) and `combine_scores()` (Block 3.3), and `mcm_score()` and `l_mcm_score()` each call `cosine_similarity()` and `temperature_softmax()`. In the same way `encode_image()` (Block 2) calls the four functions of the image encoder (Blocks 2.1-2.4).

## List of differences

| # | Midterm code | Reimplemented code |
|---|---|---|
| 1 | Local features were made inside `ResidualAttentionBlock.forward` of the modified CLIP (`clip/model.py`). Every transformer layer, 12 in the image encoder and 12 in the text encoder, computed them, but only the result of the last image layer was used. | Local features are made in `local_features()`, only in the last image layer. |
| 2 | `VisionTransformer.forward` returned the global and the local feature together, so the two branches were mixed in one function. | Two separate functions: `global_feature()` (normal CLIP path with attention) and `local_features()` (path without attention). |
| 3 | To get the value vectors the old code computed query, key and value, sent all three through `out_proj`, and then dropped query and key. | Only the value part of the projection is used (`in_proj_weight[2W:]`). This shows that a local feature is the patch's own value vector, not mixed with other patches by attention. |
| 4 | Building the patch tokens (patch convolution, CLS token, positional embedding) was part of `VisionTransformer.forward`. | Own function `embed_patches()`. The image side is one function `encode_image()` that calls `embed_patches()`, `run_first_layers()`, `global_feature()` and `local_features()` in this order. |
| 5 | All 12 transformer layers ran in one loop in `Transformer.forward`. | The first 11 layers run in `run_first_layers()`; the last layer is handled in Block 2.3 and Block 2.4, so it is visible that only the last layer is different. |
| 6 | L2 normalisation and the matrix product were inline in `extract()`. | Own function `cosine_similarity()`. |
| 7 | Temperature scaling was inline: `F.softmax(og / T, dim=1)`. | Own function `temperature_softmax()`. |
| 8 | MCM and L-MCM were one-line `max` expressions in `extract()`; GL-MCM was a sum in `scores_from_raw()`. | `mcm_score()` and `l_mcm_score()` do the whole score in three visible steps: cosine similarity, softmax with temperature, maximum (over the classes for MCM, over the patches and the classes for L-MCM). `combine_scores()` adds them with lambda. `gl_mcm_score()` calls these three functions, so GL-MCM is one function that contains MCM and L-MCM. |
| 9 | Metrics came from `get_measures()`, which returns AUROC, AUPR, FPR95. | `evaluate()` calls the same `get_measures()` and returns FPR95, AUROC, AUPR, the order used in our tables. |
| 10 | `eval_all_scores.py` also stored raw values in `results_raw/`, ran several temperatures in one pass, and had the `--burn` and `--num_id_sample` options and the score plots. | These are not part of the method, so they are not in the reimplementation. One run uses one temperature (`--T`). `--num_ood_sumple` is kept because the OOD data loader reads it. |
| 11 | The image encoder could be ViT-B/16, RN50 or RN101 (`--CLIP_ckpt`). | Only ViT-B/16, the encoder used in all our midterm runs; Block 2 is written for the Vision Transformer. |

Not changed: the CLIP ViT-B/16 weights, the data loaders, the prompt, the default lambda (1.0 for COCO and VOC, 0.5 for ImageNet), the metric code and the layout of the result CSV files. The text encoder is still called through `net.encode_text`.

## Check that both versions give the same result

1. **Features.** The old path (`net.encode_image` of the modified CLIP) and the new Blocks 1 and 2 were run with the real CLIP ViT-B/16 weights on five images from the repository (`figures/fig01`, `fig12`, `fig13`, `readme_figs/glmcm.png`, `readme_figs/setting.png`) and the 60 COCO_single class names. The global features and the text features were exactly equal. The largest difference in the local features was 1.9e-6, while the feature values go up to 7.3; this is float rounding. The images were only used to compare the two versions, not to measure OOD detection.
2. **Scores.** With the same weights and images the largest difference between the old one-line expressions and the new Block 3 was 3.7e-9 for T = 1 and 4.2e-7 for T = 0.01 (MCM exactly equal, L-MCM and GL-MCM float rounding).
3. **GL-MCM and metrics.** Block 3.3 and Block 4 were run on the raw values saved by the midterm run (`results_raw/`). FPR95, AUROC and AUPR equal the midterm CSV files for every OOD set:

| ID set | OOD set | FPR95 | AUROC | AUPR | Same as midterm |
|---|---|---|---|---|---|
| COCO_single | iNaturalist | 34.90 | 94.46 | 95.58 | yes |
| COCO_single | SUN | 62.32 | 88.53 | 90.09 | yes |
| COCO_single | Texture | 72.06 | 84.55 | 84.16 | yes |
| COCO_single | IN22k | 70.74 | 84.49 | 86.38 | yes |
| COCO_single | ood_voc | 71.67 | 87.71 | 91.66 | yes |
| ImageNet | iNaturalist | 17.50 | 96.44 | 99.21 | yes |
| ImageNet | SUN | 30.79 | 93.45 | 98.40 | yes |
| ImageNet | places365 | 37.67 | 90.64 | 97.63 | yes |
| ImageNet | Texture | 55.34 | 85.54 | 97.84 | yes |

4. **Whole script.** `glmcm_reimplemented.py` was run from start to end on CPU with a small random CLIP and a few random test images. It finished and wrote the three CSV files. This only shows that the script runs; the numbers of that run mean nothing.

The script was not run on the real datasets again: they are not in the repository (see `DATASETS.md`).

## Abbreviations

| Abbreviation | Meaning |
|---|---|
| Asst. Prof. Dr. | Assistant Professor Doctor |
| AUPR | Area Under the Precision-Recall curve |
| AUROC | Area Under the Receiver Operating Characteristic curve |
| CLIP | Contrastive Language-Image Pre-training |
| CLS | classification token (the first token of the Vision Transformer) |
| COCO | Common Objects in Context (dataset) |
| CPU | Central Processing Unit |
| CSV | Comma-Separated Values (file format) |
| et al. | et alii (and others) |
| FPR95 | False Positive Rate when the True Positive Rate is 95 % |
| GL-MCM | Global-Local Maximum Concept Matching |
| ID | In-Distribution |
| IJCV | International Journal of Computer Vision |
| IN22k | ImageNet-22k (dataset) |
| L-MCM | Local Maximum Concept Matching |
| L2 | Euclidean norm |
| MPS | Metal Performance Shaders (Apple graphics processor backend of PyTorch) |
| MCM | Maximum Concept Matching |
| MLP | Multi-Layer Perceptron |
| OOD | Out-Of-Distribution |
| RN50, RN101 | ResNet-50, ResNet-101 (Residual Network with 50 / 101 layers) |
| SUN | Scene UNderstanding (dataset) |
| TPR | True Positive Rate |
| ViT-B/16 | Vision Transformer, Base size, 16x16 pixel patches |
| VOC | PASCAL Visual Object Classes (dataset) |
