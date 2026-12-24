"""
Reimplementation of MCM, L-MCM and GL-MCM (Miyai et al., GL-MCM, IJCV 2025).

In the midterm version the key parts of GL-MCM were hidden inside other code:
  - the local features were produced inside the modified CLIP transformer layers (clip/model.py),
    every layer computed them although only the last layer's result was used,
  - the scores were one-line expressions inside extract() / scores_from_raw() of eval_all_scores.py.
Here every step of the method is its own function, so what GL-MCM does is visible in the code.
The functions are nested in the same way as the blocks of the block diagram (reimplementation/block_diagram.png):
  Block 1  encode_class_prompts()
  Block 2  encode_image()       -> 2.1 embed_patches(), 2.2 run_first_layers(), 2.3 global_feature(), 2.4 local_features()
  Block 3  gl_mcm_score()       -> 3.1 mcm_score(), 3.2 l_mcm_score(), 3.3 combine_scores()
           mcm_score() and l_mcm_score() each use cosine_similarity() and temperature_softmax()
  Block 4  evaluate()

The CLIP weights and the data loaders are the same as in the midterm code.
Outputs: results/<ID>/<SCORE>/CLIP_<ckpt>_T_<T>_ID_<name>/<name>.csv (same layout as before)
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from types import SimpleNamespace
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import clip
from utils.common import setup_seed, get_test_labels
from utils.detection_util import get_measures
from utils.file_ops import save_as_dataframe
from utils.train_eval_util import set_model_clip, set_val_loader, set_ood_loader_ImageNet

DEVICE = "mps"


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--in_dataset', default='COCO_single', choices=['COCO_single', 'COCO_multi', 'VOC_single', 'ImageNet'])
    p.add_argument('--root-dir', default='./datasets')
    p.add_argument('--name', default='reimpl')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('-b', '--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--CLIP_ckpt', default='ViT-B/16', choices=['ViT-B/16'])
    p.add_argument('--T', type=float, default=1.0, help='temperature tau')
    p.add_argument('--lambda_local', type=float, default=None, help='default 1.0 (COCO/VOC), 0.5 (ImageNet)')
    p.add_argument('--out_list', default='', help='comma separated OOD sets')
    p.add_argument('--num_ood_sumple', type=int, default=-1, help='random subset size for each OOD set (-1 = all), read by set_ood_loader_ImageNet')
    p.add_argument('--model', default='CLIP')
    a = p.parse_args()
    if a.lambda_local is None:
        a.lambda_local = 0.5 if a.in_dataset == 'ImageNet' else 1.0
    a.CLIP_ckpt_name = a.CLIP_ckpt.replace('/', '_')
    return a


# ==== Block 1: text encoder ======================================================================
def encode_class_prompts(net, class_names):
    """class names (K) -> text features g(c_i), L2-normalised, [K, D]
    step 1: one prompt per class, step 2: tokenize, step 3: CLIP text encoder, step 4: L2 normalisation"""
    prompts = [f"a photo of a {c}" for c in class_names]          # step 1
    tokens = clip.tokenize(prompts).to(net.visual.conv1.weight.device)   # step 2
    with torch.no_grad():
        text_features = net.encode_text(tokens).float()          # step 3
    return text_features / text_features.norm(dim=-1, keepdim=True)     # step 4


# ==== Block 2: image encoder (global feature for MCM and local features for L-MCM) =================
# ---- Block 2.1: image -> patch tokens -----------------------------------------------------------
def embed_patches(visual, images):
    """images [B, 3, 224, 224] -> tokens [B, 1 + 14*14, W] (CLS token first, then one token per 16x16 patch)"""
    x = visual.conv1(images.type(visual.conv1.weight.dtype))      # [B, W, 14, 14]
    grid = (x.shape[2], x.shape[3])
    x = x.flatten(2).permute(0, 2, 1)                             # [B, 196, W]
    cls = visual.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
    x = torch.cat([cls, x], dim=1)                                # [B, 197, W]
    x = x + visual.positional_embedding.to(x.dtype)
    return visual.ln_pre(x), grid


# ---- Block 2.2: all transformer layers except the last one --------------------------------------
def run_first_layers(visual, tokens):
    """tokens [B, 197, W] -> tokens [B, 197, W] after transformer layers 1-11 (normal CLIP: attention + MLP)"""
    x = tokens.permute(1, 0, 2)                                   # the CLIP layers expect [197, B, W]
    for layer in visual.transformer.resblocks[:-1]:
        x = x + layer.attention(layer.ln_1(x))
        x = x + layer.mlp(layer.ln_2(x))
    return x.permute(1, 0, 2)


# ---- Block 2.3: global feature (used by MCM) ----------------------------------------------------
def global_feature(visual, tokens):
    """tokens [B, 197, W] -> global feature f(x) [B, D]
    last transformer layer as in normal CLIP: every token is mixed with all others by attention, then the CLS token is taken"""
    last = visual.transformer.resblocks[-1]
    x = tokens.permute(1, 0, 2)
    x = x + last.attention(last.ln_1(x))
    x = x + last.mlp(last.ln_2(x))
    cls = x.permute(1, 0, 2)[:, 0, :]
    return visual.ln_post(cls) @ visual.proj


# ---- Block 2.4: local features (used by L-MCM) --------------------------------------------------
def local_features(visual, tokens, grid):
    """tokens [B, 197, W] -> local features [B, 14, 14, D], one feature per patch
    last transformer layer WITHOUT attention mixing: each patch keeps only its own value vector,
    so the feature describes only that region of the image"""
    last = visual.transformer.resblocks[-1]
    width = tokens.shape[-1]
    y = last.ln_1(tokens)
    w_v = last.attn.in_proj_weight[2 * width:]                    # value part of the q, k, v projection
    b_v = last.attn.in_proj_bias[2 * width:]
    v = F.linear(y, w_v, b_v)                                     # value of each token
    v = F.linear(v, last.attn.out_proj.weight, last.attn.out_proj.bias)
    v = v + tokens                                                # residual connection
    v = v + last.mlp(last.ln_2(v))
    v = visual.ln_post(v[:, 1:, :])                               # drop the CLS token, keep the 196 patches
    v = v @ visual.proj                                           # into the image-text space
    return v.reshape(v.shape[0], grid[0], grid[1], -1)


def encode_image(visual, images):
    """Block 2: images [B, 3, 224, 224] -> global feature f(x) [B, D], local features [B, 14, 14, D]"""
    tokens, grid = embed_patches(visual, images)                  # Block 2.1
    tokens = run_first_layers(visual, tokens)                     # Block 2.2
    f_global = global_feature(visual, tokens)                     # Block 2.3
    f_local = local_features(visual, tokens, grid)                # Block 2.4
    return f_global, f_local


# ==== Block 3: GL-MCM score =======================================================================
# ---- used inside Block 3.1 and Block 3.2: cosine similarity -------------------------------------
def cosine_similarity(image_features, text_features):
    """features [..., D], text features [K, D] -> s_i = cos(feature, g(c_i)) [..., K]"""
    image_features = image_features.float()
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    return image_features @ text_features.T


# ---- used inside Block 3.1 and Block 3.2: softmax with temperature ------------------------------
def temperature_softmax(similarities, T):
    """similarities [..., K] -> exp(s_i / T) / sum_j exp(s_j / T) over the K classes [..., K]"""
    return F.softmax(similarities / T, dim=-1)


# ---- Block 3.1: MCM (global) --------------------------------------------------------------------
def mcm_score(f_global, text_features, T):
    """global feature f(x) [B, D], text features [K, D] -> S_MCM [B]
    S_MCM = max_i  exp(s_i / T) / sum_j exp(s_j / T),  s_i = cos(f(x), g(c_i))"""
    s = cosine_similarity(f_global, text_features)               # step 1: s_i [B, K]
    p = temperature_softmax(s, T)                                 # step 2: class probabilities [B, K]
    return p.max(dim=-1).values                                   # step 3: highest class probability [B]


# ---- Block 3.2: L-MCM (local) -------------------------------------------------------------------
def l_mcm_score(f_local, text_features, T):
    """local features [B, 14, 14, D], text features [K, D] -> S_L-MCM [B]
    S_L-MCM = max over patches h, w and classes i of  exp(s_i^hw / T) / sum_j exp(s_j^hw / T)"""
    s = cosine_similarity(f_local, text_features)                # step 1: s_i per patch [B, 14, 14, K]
    p = temperature_softmax(s, T)                                 # step 2: class probabilities per patch [B, 14, 14, K]
    return p.flatten(1).max(dim=1).values                         # step 3: highest probability over patches and classes [B]


# ---- Block 3.3: global + local ------------------------------------------------------------------
def combine_scores(s_mcm, s_lmcm, lambda_local):
    """S_GL-MCM = S_MCM + lambda * S_L-MCM (higher = more in-distribution)"""
    return s_mcm + lambda_local * s_lmcm


def gl_mcm_score(f_global, f_local, text_features, T, lambda_local):
    """Block 3: features of B images -> S_MCM, S_L-MCM, S_GL-MCM, each [B]"""
    s_mcm = mcm_score(f_global, text_features, T)                 # Block 3.1
    s_lmcm = l_mcm_score(f_local, text_features, T)               # Block 3.2
    s_glmcm = combine_scores(s_mcm, s_lmcm, lambda_local)         # Block 3.3
    return s_mcm, s_lmcm, s_glmcm


# ==== Block 4: evaluation =========================================================================
def evaluate(id_scores, ood_scores):
    """ID scores, OOD scores -> FPR95, AUROC, AUPR (ID = positive class)
    get_measures() labels ID images 1 and OOD images 0 and computes the three metrics from the scores"""
    auroc, aupr, fpr95 = get_measures(id_scores, ood_scores)
    return fpr95, auroc, aupr


def score_images(net, loader, text_features, T, lambda_local):
    """runs Block 2 and Block 3 on every image of a loader -> {'MCM': [N], 'L-MCM': [N], 'GL-MCM': [N]}"""
    out = {'MCM': [], 'L-MCM': [], 'GL-MCM': []}
    with torch.no_grad():
        for images, *_ in tqdm(loader, total=len(loader)):
            images = images.to(DEVICE)
            f_global, f_local = encode_image(net.visual, images)
            s_mcm, s_lmcm, s_glmcm = gl_mcm_score(f_global, f_local, text_features, T, lambda_local)
            out['MCM'].append(s_mcm.cpu().numpy())
            out['L-MCM'].append(s_lmcm.cpu().numpy())
            out['GL-MCM'].append(s_glmcm.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    args = parse()
    setup_seed(args.seed)
    net, preprocess = set_model_clip(args)
    net.eval()

    if args.in_dataset in ['COCO_single', 'COCO_multi']:
        out_datasets = ['iNaturalist', 'SUN', 'Texture', 'IN22k', 'ood_voc']
    elif args.in_dataset == 'VOC_single':
        out_datasets = ['iNaturalist', 'SUN', 'Texture', 'IN22k', 'ood_coco']
    else:
        out_datasets = ['iNaturalist', 'SUN', 'places365', 'Texture']
    if args.out_list:
        out_datasets = args.out_list.split(',')

    text_features = encode_class_prompts(net, get_test_labels(args))

    id_loader = set_val_loader(args, preprocess)
    id_loader = DataLoader(id_loader.dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    id_scores = score_images(net, id_loader, text_features, args.T, args.lambda_local)

    res = {s: ([], [], []) for s in id_scores}
    for ood in out_datasets:
        print(f'=== OOD set: {ood}')
        loader = set_ood_loader_ImageNet(args, ood, preprocess, root=args.root_dir)
        loader = DataLoader(loader.dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        ood_scores = score_images(net, loader, text_features, args.T, args.lambda_local)
        for s in id_scores:
            fpr95, auroc, aupr = evaluate(id_scores[s], ood_scores[s])
            res[s][0].append(fpr95); res[s][1].append(auroc); res[s][2].append(aupr)

    for s in id_scores:
        d = os.path.join('results', args.in_dataset, s, f'{args.model}_{args.CLIP_ckpt_name}_T_{args.T:g}_ID_{args.name}')
        os.makedirs(d, exist_ok=True)
        save_as_dataframe(SimpleNamespace(log_directory=d, name=args.name, score=s), out_datasets, *res[s])
    print('done')


if __name__ == '__main__':
    main()
