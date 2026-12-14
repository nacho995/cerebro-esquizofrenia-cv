"""Grad-CAM population map for the deconfounded model: WHERE does it look?

Averages the Grad-CAM heatmap (SCHZ logit) over the central slices of every
SCHZ subject, overlays it on the mean brain, and quantifies whether the heat
sits deep/central or on the skull edge (the artifact we need to rule out).

    python scripts/gradcam.py

Writes outputs/gradcam/gradcam_population_schz.png and prints the location stats.
"""
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import matplotlib

matplotlib.use("Agg")  # no window; save to disk only
import matplotlib.pyplot as plt  # noqa: E402

from braindata import DATA, PROJECT, device, K, MEAN, STD  # noqa: E402

OUT = PROJECT / "outputs" / "gradcam"
OUT.mkdir(parents=True, exist_ok=True)


def _prep(sl2d):
    """Like preprocess_slice, but also return the grayscale slice for the overlay."""
    sl = np.nan_to_num(sl2d)
    mn, mx = sl.min(), sl.max()
    sl = (sl - mn) / (mx - mn + 1e-8)
    t = torch.from_numpy(sl.astype(np.float32))[None, None]
    t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    norm = (t[0].repeat(3, 1, 1) - MEAN) / STD
    return norm, t[0, 0].numpy()


def _load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(PROJECT / "model_deconfounded.pth", map_location=device))
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(True)  # frozen backbone would block the graph; Grad-CAM needs grads
    return model


def main():
    model = _load_model()
    store = {}
    target = model.layer4[-1]  # last conv block, 7x7 feature maps
    target.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    target.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))

    def gradcam(x):
        model.zero_grad()
        model(x)[0, 1].backward()  # SCHZ logit
        A, G = store["act"][0], store["grad"][0]
        alpha = G.mean(dim=(1, 2))
        cam = torch.relu((alpha[:, None, None] * A).sum(0))
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam[None, None], size=(224, 224), mode="bilinear", align_corners=False)
        return cam[0, 0].detach().cpu().numpy()

    matched = pd.read_csv(DATA / "matched_cohort.csv")
    schz = matched[matched["diagnosis"] == "SCHZ"]

    cam_sum = np.zeros((224, 224), np.float32)
    gray_sum = np.zeros((224, 224), np.float32)
    n = 0
    for _, r in schz.iterrows():
        vol = np.nan_to_num(nib.load(r["path"]).get_fdata())
        c = vol.shape[2] // 2
        for i in range(c - K // 2, c + K // 2):
            norm, gray = _prep(vol[:, :, i])
            cam_sum += gradcam(norm[None].to(device))
            gray_sum += gray
            n += 1
    cam_mean, gray_mean = cam_sum / n, gray_sum / n
    print("slices processed:", n)

    # Where does the heat sit? Central/deep vs skull edge, and left/right.
    brain = gray_mean > 0.12
    ys, xs = np.where(brain)
    cy, cx = ys.mean(), xs.mean()
    ry = max(ys.max() - cy, cy - ys.min())
    rx = max(xs.max() - cx, cx - xs.min())
    yy, xx = np.mgrid[0:224, 0:224]
    rnorm = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)  # 0=center, 1=edge
    cam_b = cam_mean * brain
    tot = cam_b.sum() + 1e-8
    com_r = np.sqrt((((cam_b * yy).sum() / tot - cy) / ry) ** 2
                    + (((cam_b * xx).sum() / tot - cx) / rx) ** 2)
    print("central (inner half-radius) mass :", round(cam_b[rnorm <= 0.5].sum() / tot, 2))
    print("peripheral (outer ring) mass     :", round(cam_b[rnorm >= 0.8].sum() / tot, 2))
    print("center-of-mass radius (0=deep,1=edge):", round(float(com_r), 2))
    print("left / right brain mass          :",
          round(cam_b[:, : int(cx)].sum() / tot, 2), "/", round(cam_b[:, int(cx):].sum() / tot, 2))

    plt.figure(figsize=(5, 5))
    plt.imshow(gray_mean, cmap="gray")
    plt.imshow(cam_mean, cmap="jet", alpha=0.45)
    plt.axis("off")
    plt.title("Grad-CAM population map (SCHZ) - deconfounded model")
    plt.tight_layout()
    path = OUT / "gradcam_population_schz.png"
    plt.savefig(path, dpi=130, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
