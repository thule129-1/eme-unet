"""Boundary F1 (tolerance TAU px, 256x256) for the Table-2 ablation rows. Run with all_models/.venv python."""
import sys, ast, re, csv, types, glob
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage as ndi
EGE = Path('/home/thu/data/fsds/paper/ege-unet'); sys.path.insert(0, str(EGE))
for n in ['matplotlib', 'matplotlib.pyplot']: sys.modules[n] = types.ModuleType(n)
sys.modules['matplotlib'].pyplot = sys.modules['matplotlib.pyplot']
import os; os.chdir(EGE)
from models.emeunet import EMEUNet
from configs.config_setting import setting_config as C
TAU = 2
torch.set_num_threads(8)
ROWS = {
 'plain': 'results_ablation/plain', 'gma': 'results_ablation/plain_gma', 'egab': 'results_ablation/plain_gab_egab',
 'gma_egab': 'results_macro/gma_egab', 'gma_gab_tcr': 'results_macro/gma_tcr',
 'full': 'results_18_star/6-11/star_threshold_hinge_fg0025_bg0025_k30_margin03_choosen'}
ids = sorted(p.stem for p in (EGE / 'data/isic2018/test/images').glob('*.jpg'))
X, G = [], []
for i in ids:
    im = np.array(Image.open(EGE / f'data/isic2018/test/images/{i}.jpg').convert('RGB'))
    mk = np.expand_dims(np.array(Image.open(EGE / f'data/isic2018/test/masks/{i}_segmentation.png').convert('L')), 2) / 255
    x, y = C.test_transformer((im, mk)); X.append(x); G.append(y[0].numpy() >= 0.5)
X = torch.stack(X).float(); G = np.stack(G)
def boundary(m): return m & ~ndi.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=1)
def bf(p, g):
    bp, bg = boundary(p), boundary(g)
    if not bp.any() and not bg.any(): return 1.0
    if not bp.any() or not bg.any(): return 0.0
    dg = ndi.distance_transform_edt(~bg); dp = ndi.distance_transform_edt(~bp)
    prec = (dg[bp] <= TAU).mean(); rec = (dp[bg] <= TAU).mean()
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
out = {}
for name, d in ROWS.items():
    log = open(EGE / d / 'log/train.info.log').read()
    cfg = ast.literal_eval(re.search(r'model_config: (\{.*?\}),\n', log).group(1))
    ck = sorted(glob.glob(str(EGE / d / 'checkpoints/best-*.pth')))
    assert len(ck) == 1, (name, ck)
    m = EMEUNet(**cfg); m.load_state_dict(torch.load(ck[0], map_location='cpu')); m.eval()
    preds = []
    with torch.no_grad():
        for b in range(0, len(X), 25):
            o = m(X[b:b + 25]); o = o[1] if isinstance(o, tuple) else o
            preds.append(o[:, 0].numpy() >= 0.5)
    P = np.concatenate(preds)
    dice = np.array([2 * (p & g).sum() / (p.sum() + g.sum()) if (p.sum() + g.sum()) else 1.0 for p, g in zip(P, G)])
    ref = {r['image_id'].lower(): float(r['dice']) for r in csv.DictReader(open(EGE / d / 'test_per_image_metrics.csv'))}
    refv = np.array([ref[i.lower()] for i in ids])
    b = np.array([bf(p, g) for p, g in zip(P, G)])
    out[name] = b
    print(f'{name:12s} DSC recomputed {dice.mean()*100:.2f} vs csv {refv.mean()*100:.2f} (max per-image diff {np.abs(dice-refv).max():.4f}) | BF1 {b.mean()*100:.2f}', flush=True)
np.savez(sys.argv[1], ids=np.array(ids), **out)
