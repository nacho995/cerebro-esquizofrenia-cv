"""Shared data plumbing for the schizophrenia MRI classifier.

Loads a subject's T1 volume, takes K central axial slices, and turns each slice
into a 3-channel, ImageNet-normalized tensor for a pretrained backbone. Importing
this module keeps the analysis scripts free of duplicated loading code.
"""
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
RAW = DATA / "raw"

LABEL = {"CONTROL": 0, "SCHZ": 1}
K = 16  # central axial slices per subject
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


def preprocess_slice(sl2d):
    """One 2D MRI slice -> a (3,224,224) tensor ready for an ImageNet backbone."""
    sl = np.nan_to_num(sl2d)
    mn, mx = sl.min(), sl.max()
    sl = (sl - mn) / (mx - mn + 1e-8)  # per-slice min-max to [0,1]
    t = torch.from_numpy(sl.astype(np.float32))[None, None]
    t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    t = t[0].repeat(3, 1, 1)  # gray -> 3 channels
    return (t - MEAN) / STD


class BrainSlices(Dataset):
    """K central axial slices per subject; each slice carries the subject's label.

    The dataset is built from a dataframe of SUBJECTS, so slices of one brain
    never split across train/val/test -> no subject-level leakage.
    """

    def __init__(self, df_split, k=K):
        self.items = []
        for _, r in df_split.iterrows():
            vol = np.nan_to_num(nib.load(r["path"]).get_fdata())
            c = vol.shape[2] // 2
            for i in range(c - k // 2, c + k // 2):
                self.items.append(
                    (vol[:, :, i].astype(np.float32), LABEL[r["diagnosis"]], r["participant_id"])
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        sl, y, sid = self.items[idx]
        return preprocess_slice(sl), y, sid
