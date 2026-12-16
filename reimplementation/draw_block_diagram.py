"""Draws reimplementation/block_diagram.png: one block per function of glmcm_reimplemented.py.
Run: python reimplementation/draw_block_diagram.py"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'block_diagram.png')
W, H = 0.27, 0.085   # box size in axes units

# name: (x centre, y centre, title, input, output)
BLOCKS = {
    'b2':  (0.50, 0.93, 'Block 2: embed_patches()', 'in: images [B, 3, 224, 224]', 'out: tokens [B, 197, W], grid 14x14'),
    'b3':  (0.50, 0.81, 'Block 3: run_first_layers()', 'in: tokens [B, 197, W]', 'out: tokens after transformer layers 1-11 [B, 197, W]'),
    'b4':  (0.17, 0.67, 'Block 4: global_feature()', 'in: tokens (last layer WITH attention)', 'out: global feature f(x) [B, D]'),
    'b1':  (0.50, 0.67, 'Block 1: encode_class_prompts()', 'in: K class names', 'out: text features g(c_i) [K, D]'),
    'b5':  (0.83, 0.67, 'Block 5: local_features()', 'in: tokens, grid (last layer, value only)', 'out: local features [B, 14, 14, D]'),
    'b6g': (0.17, 0.53, 'Block 6: cosine_similarity()', 'in: f(x), g(c_i)', 'out: s_i [B, K]'),
    'b6l': (0.83, 0.53, 'Block 6: cosine_similarity()', 'in: local features, g(c_i)', 'out: s_i per patch [B, 14, 14, K]'),
    'b7g': (0.17, 0.39, 'Block 7: temperature_softmax()', 'in: s_i [B, K], T', 'out: class probabilities [B, K]'),
    'b7l': (0.83, 0.39, 'Block 7: temperature_softmax()', 'in: s_i per patch, T', 'out: probabilities [B, 14, 14, K]'),
    'b8':  (0.17, 0.25, 'Block 8: mcm_score()', 'in: probabilities [B, K]', 'out: S_MCM [B]'),
    'b9':  (0.83, 0.25, 'Block 9: l_mcm_score()', 'in: probabilities [B, 14, 14, K]', 'out: S_L-MCM [B]'),
    'b10': (0.50, 0.16, 'Block 10: gl_mcm_score()', 'in: S_MCM, S_L-MCM, lambda', 'out: S_GL-MCM = S_MCM + lambda * S_L-MCM [B]'),
    'b11': (0.50, 0.03, 'Block 11: evaluate()', 'in: scores of ID images, scores of OOD images', 'out: FPR95, AUROC, AUPR'),
}

# (from, side of the start box, to, side of the end box, label on the arrow)
EDGES = [
    ('b2', 'bottom', 'b3', 'top', 'tokens'),
    ('b3', 'bottom', 'b4', 'top', 'tokens'), ('b3', 'bottom', 'b5', 'top', 'tokens'),
    ('b4', 'bottom', 'b6g', 'top', 'f(x)'), ('b5', 'bottom', 'b6l', 'top', 'local features'),
    ('b1', 'bottom', 'b6g', 'right', 'g(c_i)'), ('b1', 'bottom', 'b6l', 'left', 'g(c_i)'),
    ('b6g', 'bottom', 'b7g', 'top', 's_i'), ('b6l', 'bottom', 'b7l', 'top', 's_i'),
    ('b7g', 'bottom', 'b8', 'top', 'probabilities'), ('b7l', 'bottom', 'b9', 'top', 'probabilities'),
    ('b8', 'right', 'b10', 'left', 'S_MCM'), ('b9', 'left', 'b10', 'right', 'S_L-MCM'),
    ('b10', 'bottom', 'b11', 'top', 'S_GL-MCM'),
    ('b8', 'bottom', 'b11', 'left', 'S_MCM'), ('b9', 'bottom', 'b11', 'right', 'S_L-MCM'),
]


def anchor(name, side):
    """middle point of one side of a box"""
    x, y = BLOCKS[name][:2]
    return {'top': (x, y + H / 2), 'bottom': (x, y - H / 2),
            'left': (x - W / 2, y), 'right': (x + W / 2, y)}[side]


def main():
    fig, ax = plt.subplots(figsize=(15, 13))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.07, 1.03)
    ax.axis('off')

    for x, y, title, inp, out in BLOCKS.values():
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle='round,pad=0.004',
                                    facecolor='#eef3fb', edgecolor='#2b4c7e', linewidth=1.4))
        ax.text(x, y + 0.022, title, ha='center', va='center', fontsize=10.5, fontweight='bold')
        ax.text(x, y - 0.003, inp, ha='center', va='center', fontsize=8.8)
        ax.text(x, y - 0.024, out, ha='center', va='center', fontsize=8.8)

    for a, side_a, b, side_b, label in EDGES:
        start, end = anchor(a, side_a), anchor(b, side_b)
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='-|>', color='#444444', lw=1.2, shrinkA=0, shrinkB=0))
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my, label, ha='center', va='center', fontsize=8, color='#7a2e00',
                bbox=dict(facecolor='white', edgecolor='none', pad=1))

    ax.text(0.02, 1.025, 'GL-MCM, reimplemented version (reimplementation/glmcm_reimplemented.py)',
            fontsize=12, fontweight='bold', va='top')
    ax.text(0.02, -0.025, 'B = number of images, K = number of ID classes, W = 768 (token width), D = 512 (image-text space), '
            'T = temperature, lambda = weight of the local score.\nBlocks 2-10 run once for ID images and once for every OOD set; '
            'Block 11 compares the two score lists (for MCM, L-MCM and GL-MCM).',
            fontsize=9, va='top')
    fig.savefig(OUT, dpi=150, bbox_inches='tight')


if __name__ == '__main__':
    main()
