"""5-fold, subject-level cross-validation on the confound-matched cohort.

With only 80 subjects a single train/val split is noisy, so we cross-validate to
get a robust estimate of whether real imaging signal survives deconfounding.
Slices are loaded once and reused across folds; a fresh frozen-ResNet18 head is
trained per fold and evaluated on its held-out subjects.

    python scripts/cross_validate.py

Expected: mean AUC ~0.82 with low variance across folds.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score

from braindata import DATA, device, K, LABEL, preprocess_slice


class _SliceSet(Dataset):
    """Flattens a list of (subject, stacked-slices, label) into per-slice items."""

    def __init__(self, sids, cache):
        self.data = []
        for sid in sids:
            tens, y = cache[sid]
            for i in range(tens.shape[0]):
                self.data.append((tens[i], y, sid))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


def _fresh_model():
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for p in m.parameters():
        p.requires_grad = False
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m.to(device)


def main():
    matched = pd.read_csv(DATA / "matched_cohort.csv").reset_index(drop=True)

    # Preload every subject's slices once (80 subjects x 16 slices).
    cache = {}
    for _, r in matched.iterrows():
        vol = np.nan_to_num(nib.load(r["path"]).get_fdata())
        c = vol.shape[2] // 2
        sls = [preprocess_slice(vol[:, :, i]) for i in range(c - K // 2, c + K // 2)]
        cache[r["participant_id"]] = (torch.stack(sls), LABEL[r["diagnosis"]])

    sids = np.array(list(cache))
    ys = np.array([cache[s][1] for s in sids])
    oof, fold_auc = {}, []

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(sids, ys), 1):
        loader = DataLoader(_SliceSet(sids[tr_idx], cache), batch_size=32, shuffle=True)
        model = _fresh_model()
        opt = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        model.train()
        for _ in range(10):
            for xb, yb, _s in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()

        model.eval()
        probs = defaultdict(list)
        with torch.no_grad():
            for xb, yb, sb in DataLoader(_SliceSet(sids[va_idx], cache), batch_size=32):
                pp = torch.softmax(model(xb.to(device)), 1)[:, 1].cpu().numpy()
                for s, pi in zip(sb, pp):
                    probs[s].append(pi)
        yf, pf = [], []
        for s in probs:
            oof[s] = float(np.mean(probs[s]))
            yf.append(cache[s][1])
            pf.append(oof[s])
        a = roc_auc_score(yf, pf)
        fold_auc.append(a)
        print(f"fold {fold}: val AUC={a:.3f}")

    y_all = np.array([cache[s][1] for s in oof])
    p_all = np.array([oof[s] for s in oof])
    print("\n== 5-fold CV (matched cohort, subject-level) ==")
    print("per-fold AUC  :", [round(a, 3) for a in fold_auc])
    print("mean AUC      : %.3f +/- %.3f" % (np.mean(fold_auc), np.std(fold_auc)))
    print("pooled AUC    : %.3f" % roc_auc_score(y_all, p_all))
    print("pooled macroF1: %.3f" % f1_score(y_all, (p_all >= 0.5).astype(int), average="macro"))


if __name__ == "__main__":
    main()
