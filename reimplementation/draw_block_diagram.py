"""Draws reimplementation/block_diagram.png: one block per function of glmcm_reimplemented.py.
A function that calls other functions is drawn as a large block with the blocks of those functions inside it.
Run: python reimplementation/draw_block_diagram.py"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'block_diagram.png')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

INK, ARROW, LABEL = '#1b2a41', '#4a4a4a', '#9a3d00'
STYLE = {   # band colour, band text colour, body colour, edge colour, band height, title size
    1: ('#1f3556', 'white', '#f4f6fa', '#1f3556', 4.4, 11.5),     # functions called by main()
    2: ('#3f6ba6', 'white', '#ffffff', '#3f6ba6', 3.6, 10),       # functions called inside a block
    3: ('#dde7f4', INK, '#ffffff', '#8aa4c8', 3.2, 9.5),          # functions called inside Block 3.1 / 3.2
}
LINE = 2.05     # distance between two text lines
TEXT = 9        # size of the text inside the blocks


def block(ax, x0, y0, x1, y1, level, title, lines=(), align='left'):
    """block with a coloured title band; lines are written under the band"""
    band, band_text, body, edge, bh, ts = STYLE[level]
    lw = 1.8 if level == 1 else 1.2
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=body, edgecolor=edge, linewidth=lw, zorder=1))
    ax.add_patch(Rectangle((x0, y1 - bh), x1 - x0, bh, facecolor=band, edgecolor=edge, linewidth=lw, zorder=1))
    tx = x0 + 1.2 if align == 'left' else (x0 + x1) / 2
    ax.text(tx, y1 - bh / 2, title, ha='left' if align == 'left' else 'center', va='center',
            fontsize=ts, fontweight='bold', color=band_text, zorder=3)
    write(ax, tx, y1 - bh - 1.3, lines, 'left' if align == 'left' else 'center')


def step(ax, x0, y0, x1, y1, title, lines):
    """dashed box: a step written inside the function, not a separate function"""
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=0.8',
                                facecolor='white', edgecolor='#808080', linewidth=1.1, linestyle=(0, (4, 3)), zorder=1))
    ax.text((x0 + x1) / 2, y1 - 1.0, title, ha='center', va='top', fontsize=9.5, fontweight='bold', color=INK, zorder=3)
    write(ax, (x0 + x1) / 2, y1 - 1.0 - 2.4, lines, 'center')


def write(ax, x, y, lines, ha):
    for line in lines:
        ax.text(x, y, line, ha=ha, va='top', fontsize=TEXT, color=INK, zorder=3)
        y -= LINE


def arrow(ax, points, label=None, at=None):
    """arrow along the given points; the label is written at `at` (default: middle of the last segment)"""
    for (xa, ya), (xb, yb) in zip(points[:-2], points[1:-1]):
        ax.plot([xa, xb], [ya, yb], color=ARROW, lw=1.4, zorder=2, solid_capstyle='butt')
    ax.annotate('', xy=points[-1], xytext=points[-2], zorder=2,
                arrowprops=dict(arrowstyle='-|>', color=ARROW, lw=1.4, shrinkA=0, shrinkB=0, mutation_scale=13))
    if label:
        (xa, ya), (xb, yb) = points[-2], points[-1]
        x, y = at or ((xa + xb) / 2, (ya + yb) / 2)
        ax.text(x, y, label, ha='center', va='center', fontsize=TEXT, color=LABEL, zorder=4,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.5))


def main():
    fig, ax = plt.subplots(figsize=(9.6, 13.4))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 144)
    ax.axis('off')

    # ---------------- Block 1: text encoder ----------------
    block(ax, 1, 98, 27.5, 137, 1, 'Block 1', [
        r'$\bf{encode\_class\_prompts()}$', '', 'in: K class names', '',
        '1. prompt "a photo of a {class}"', '2. tokenize', '3. CLIP text encoder', '4. L2 normalisation', '',
        r'out: $g(c_i)$  [K, D]'])

    # ---------------- Block 2: image encoder ----------------
    block(ax, 30.5, 98, 99, 137, 1, 'Block 2   encode_image()', [
        'in: images [B, 3, 224, 224]', r'out: $f(x)$ [B, D],', '        local features [B, 14, 14, D]'])
    block(ax, 32.5, 113.5, 63.5, 123.5, 2, 'Block 2.1   embed_patches()', [
        '16x16 patches + CLS token + positions', 'out: tokens [B, 197, W]'], align='center')
    block(ax, 67, 113.5, 97, 123.5, 2, 'Block 2.2   run_first_layers()', [
        'transformer layers 1-11', 'out: tokens [B, 197, W]'], align='center')
    block(ax, 32.5, 100, 63.5, 110, 2, 'Block 2.3   global_feature()', [
        'last layer WITH attention, CLS token', r'out: global feature $f(x)$ [B, D]'], align='center')
    block(ax, 67, 100, 97, 110, 2, 'Block 2.4   local_features()', [
        'last layer, value only (no attention)', 'out: local features [B, 14, 14, D]'], align='center')

    # ---------------- Block 3: GL-MCM ----------------
    block(ax, 1, 31, 99, 94.5, 1, 'Block 3   gl_mcm_score()', [])
    write(ax, 2.5, 86.5, [r'$\bf{GL\text{-}MCM\ score}$', '', 'in:', r'  $f(x)$, local features', '  (Block 2)',
                          r'  $g(c_i)$ (Block 1)', r'  $T$, $\lambda$', '', 'out:', r'  $S_{MCM}$, $S_{L\text{-}MCM}$,',
                          r'  $S_{GL\text{-}MCM}$  [B]'], 'left')
    ax.text(2.5, 52, r'$S_{GL\text{-}MCM}=$' + '\n' + r'$S_{MCM}+\lambda\,S_{L\text{-}MCM}$', ha='left', va='top',
            fontsize=10, color=INK, linespacing=1.8)

    for x0, x1, name, feat, sim, shape in [
            (29.5, 63.5, 'Block 3.1   mcm_score()', r'$f(x)$', r'$s_i=\cos(f(x),\,g(c_i))$', '[B, K]'),
            (66, 97, 'Block 3.2   l_mcm_score()', 'local features', r'$s_i=\cos(\mathrm{patch\ feature},\,g(c_i))$',
             '[B, 14, 14, K]')]:
        block(ax, x0, 45, x1, 89.5, 2, name, [])
        xa, xb = x0 + 2, x1 - 2
        block(ax, xa, 72, xb, 84, 3, 'cosine_similarity()', [
            r'in: %s, $g(c_i)$' % feat, sim, 'out: ' + shape], align='center')
        block(ax, xa, 58.5, xb, 68.5, 3, 'temperature_softmax()', [
            r'$p_i=\exp(s_i/T)\,/\,\Sigma_j\,\exp(s_j/T)$', 'out: ' + shape], align='center')
    step(ax, 31.5, 47.5, 61.5, 55, 'max over the K classes', [r'out: $S_{MCM}=\mathrm{max}_i\,p_i$  [B]'])
    step(ax, 68, 47.5, 95, 55, 'max over patches and classes', [r'out: $S_{L\text{-}MCM}$  [B]'])
    block(ax, 66, 33.5, 97, 42, 2, 'Block 3.3   combine_scores()', [
        r'in: $S_{MCM}$, $S_{L\text{-}MCM}$, $\lambda$', r'out: $S_{GL\text{-}MCM}$  [B]'], align='center')

    # ---------------- Block 4: evaluation ----------------
    block(ax, 1, 9, 99, 26.5, 1, 'Block 4   evaluate()', [])
    write(ax, 2.5, 20.8, ['in: scores of the ID images and of the OOD images', '      (for MCM, L-MCM and GL-MCM)',
                          '', 'out: FPR95, AUROC, AUPR  (result CSV file)'], 'left')
    write(ax, 52, 20.8, ['1. ID images = label 1, OOD images = label 0', '2. FPR95: false positive rate at 95 % TPR',
                         '3. AUROC: area under the ROC curve', '4. AUPR: area under the precision-recall curve'], 'left')

    # ---------------- arrows ----------------
    arrow(ax, [(14.25, 142), (14.25, 137)], 'K class names', at=(14.25, 142.3))
    arrow(ax, [(59, 142), (59, 123.5)], 'images', at=(59, 142.3))
    arrow(ax, [(63.5, 118.5), (67, 118.5)])
    arrow(ax, [(70, 113.5), (60, 110)], 'tokens', at=(65.3, 111.9))
    arrow(ax, [(82, 113.5), (82, 110)])
    arrow(ax, [(58.5, 100), (58.5, 84)], r'$f(x)$', at=(58.5, 96.2))
    arrow(ax, [(93.5, 100), (93.5, 84)], 'local features', at=(93.5, 96.2))
    arrow(ax, [(26.3, 98), (26.3, 78), (31.5, 78)], r'$g(c_i)$', at=(26.3, 96.2))
    for xc in (46.5, 81.5):
        arrow(ax, [(xc, 72), (xc, 68.5)])
        arrow(ax, [(xc, 58.5), (xc, 55)])
    arrow(ax, [(46.5, 47.5), (46.5, 37.75), (66, 37.75)], r'$S_{MCM}$', at=(56, 37.75))
    arrow(ax, [(81.5, 47.5), (81.5, 42)])
    arrow(ax, [(81.5, 33.5), (81.5, 26.5)], 'scores of ID and OOD images', at=(81.5, 29))

    ax.text(1, 7.3, 'B = number of images, K = number of ID classes, W = 768 (token width), D = 512 (image-text space), '
            r'$T$ = temperature, $\lambda$ = weight of the local score.' + '\n'
            'A block inside a larger block is a function called by that function. Dashed box = a step written inside the '
            'function.\nBlocks 2 and 3 run once for the ID images and once for every OOD set; Block 4 compares the two '
            'lists of scores.', fontsize=8, va='top', color='#333333', linespacing=1.6)
    fig.savefig(OUT, dpi=170)


if __name__ == '__main__':
    main()
