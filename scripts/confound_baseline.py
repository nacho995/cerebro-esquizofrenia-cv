"""Can age + sex + scanner ALONE predict the diagnosis, with no image at all?

If a trivial logistic regression on the confounds matches the CNN, then the
CNN's apparent skill is explained by those confounds and not by brain anatomy.
This is the sanity check most "95% accuracy" neuroimaging papers skip.

Run it twice -- on the full cohort (confounds leak) and on the matched cohort
(confounds neutralized):

    python scripts/confound_baseline.py

Expected: full cohort AUC ~0.77 (confounds predict the diagnosis as well as the
image), matched cohort AUC ~0.50 (chance -- the confound is gone).
"""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

DATA = Path(__file__).resolve().parents[1] / "data"


def features(df):
    """Encode the three confounds as plain numeric columns; label = SCHZ."""
    X = pd.DataFrame(
        {
            "age": df["age"].values,
            "male": (df["gender"] == "M").astype(int).values,
            "scanner": (df["ScannerSerialNumber"] == 35426.0).astype(int).values,
        }
    )
    y = (df["diagnosis"] == "SCHZ").astype(int).values
    return X, y


def report(name, Xtr, ytr, Xva, yva):
    clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(Xtr, ytr)
    p = clf.predict_proba(Xva)[:, 1]
    print(f"{name}")
    print("  val AUC      :", round(roc_auc_score(yva, p), 3))
    print("  val macro-F1 :", round(f1_score(yva, (p >= 0.5).astype(int), average="macro"), 3))
    print("  coefficients :", dict(zip(Xtr.columns, clf.coef_[0].round(3))))


def main():
    # Full cohort: use the project's train/val split.
    splits = pd.read_csv(DATA / "splits.csv")
    tr, va = splits[splits.split == "train"], splits[splits.split == "val"]
    report("CONFOUNDS-ONLY, FULL cohort (age+sex+scanner, NO image)", *features(tr), *features(va))

    print()
    # Matched cohort: the confounds are balanced by design -> should drop to chance.
    matched = pd.read_csv(DATA / "matched_cohort.csv")
    mtr, mva = train_test_split(
        matched, test_size=0.3, stratify=matched["diagnosis"], random_state=42
    )
    report("CONFOUNDS-ONLY, MATCHED cohort", *features(mtr), *features(mva))


if __name__ == "__main__":
    main()
