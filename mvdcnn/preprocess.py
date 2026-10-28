"""Stage 1 - DICOM -> PNG preprocessing and patient-level case formation.

Thesis: Table 5.2 (format conversion, CLAHE, resize to 224x224, scale to [0,1])
and the "Case Formation & View Analysis" step of Fig. 4.1.

Inputs
  * The four CBIS-DDSM description files (mass/calc x train/test), e.g.
    mass_case_description_train_set.csv, found in `paths.meta_dir`.
  * DICOMs downloaded with the NBIA Data Retriever under `paths.raw_dir`.
    The full-mammogram folder for an image is named like
    `Mass-Training_P_00001_LEFT_CC` (ROI/crop folders end in `_1`, `_2`, ...).

Outputs (in `paths.work_dir`)
  * png/real/<patient>_<VIEW>.png  - 224x224 8-bit PNG (CLAHE applied)
  * images.csv  - one row per (patient, view) image
  * cases.csv   - one row per patient: 4 view paths, label, case type, n_missing
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import load_config, resolve, work_path

VIEW_COLS = ["LCC", "LMLO", "RCC", "RMLO"]
FOLDER_RE = re.compile(r"^(Mass|Calc)-(Training|Test)_(P_\d+)_(LEFT|RIGHT)_(CC|MLO)$", re.I)


# ----------------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------------
def _norm_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_") for c in df.columns]
    return df


def load_metadata(meta_dir: Path) -> pd.DataFrame:
    """Read and concatenate the CBIS-DDSM description CSVs (one row per finding)."""
    files = sorted(meta_dir.glob("*case_description*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No '*case_description*.csv' files in {meta_dir}. Download the four "
            "CBIS-DDSM description CSVs from TCIA and put them there."
        )
    frames = []
    for f in files:
        df = _norm_cols(pd.read_csv(f))
        df["source_csv"] = f.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # "breast density" (calc) vs "breast_density" (mass) both normalise to breast_density
    df = df.rename(columns={"left_or_right_breast": "side", "image_view": "view"})
    need = ["patient_id", "side", "view", "abnormality_type", "pathology", "image_file_path"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Description CSVs are missing columns: {missing}")

    df["side"] = df["side"].str.upper().str.strip()
    df["view"] = df["view"].str.upper().str.strip()
    df["view_key"] = df["side"].str[0] + df["view"]               # e.g. LCC, RMLO
    df["pathology"] = df["pathology"].str.upper().str.strip()
    df["abnormality_type"] = df["abnormality_type"].str.lower().str.strip()
    df["folder"] = df["image_file_path"].astype(str).str.split("/").str[0].str.strip()
    if "breast_density" not in df.columns:
        df["breast_density"] = np.nan
    return df[df["view_key"].isin(VIEW_COLS)]


# ----------------------------------------------------------------------------
# DICOM discovery and conversion
# ----------------------------------------------------------------------------
def index_dicom_folders(raw_dir: Path) -> dict[str, Path]:
    """Map full-mammogram folder name -> DICOM file (largest .dcm inside it)."""
    found: dict[str, Path] = {}
    for d in raw_dir.rglob("*"):
        if d.is_dir() and FOLDER_RE.match(d.name):
            dcms = list(d.rglob("*.dcm"))
            if dcms:
                found[d.name] = max(dcms, key=lambda p: p.stat().st_size)
    return found


def dicom_to_uint8(path: Path) -> np.ndarray:
    import pydicom

    try:
        from pydicom.pixels import apply_voi_lut  # pydicom >= 3
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_voi_lut  # pydicom 2.x

    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    try:
        arr = apply_voi_lut(arr, ds).astype(np.float32)
    except Exception:
        pass
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo + 1e-8)
    return (arr * 255.0).round().astype(np.uint8)


def preprocess_image(img_u8: np.ndarray, size: int, clip: float, tile: int) -> np.ndarray:
    """Table 5.2: CLAHE -> resize to size x size (still uint8; /255 happens in the loader)."""
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    img = clahe.apply(img_u8)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def _convert_one(src: Path, dst: Path, size: int, clip: float, tile: int) -> bool:
    if dst.exists():
        return True
    try:
        img = preprocess_image(dicom_to_uint8(src), size, clip, tile)
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img)
        return True
    except Exception as e:  # corrupt / unreadable DICOM
        print(f"[preprocess] failed {src}: {e}")
        return False


# ----------------------------------------------------------------------------
# Case table
# ----------------------------------------------------------------------------
def build_cases(images: pd.DataFrame, meta: pd.DataFrame, callback_as_benign: bool) -> pd.DataFrame:
    """One row per patient with up to four views (Eq. 3.1-3.5)."""
    malignant = meta["pathology"].eq("MALIGNANT")
    if not callback_as_benign:
        meta = meta[~meta["pathology"].eq("BENIGN_WITHOUT_CALLBACK")]
        malignant = meta["pathology"].eq("MALIGNANT")
    meta = meta.assign(malignant=malignant.astype(int))

    rows = []
    for pid, g in meta.groupby("patient_id"):
        types = set(g["abnormality_type"])
        case_type = "mixed" if len(types) > 1 else types.pop()
        dens = pd.to_numeric(g["breast_density"], errors="coerce").dropna()
        row = {
            "patient_id": pid,
            "label": int(g["malignant"].max()),          # malignant if any finding malignant
            "case_type": case_type,                     # mass / calcification / mixed
            "breast_density": float(dens.mode().iloc[0]) if len(dens) else np.nan,
        }
        imgs = images[images["patient_id"] == pid].set_index("view_key")["png_path"]
        for v in VIEW_COLS:
            row[v] = imgs.get(v, np.nan)
            row[f"{v}_synth"] = False
        rows.append(row)

    cases = pd.DataFrame(rows)
    cases["n_views"] = cases[VIEW_COLS].notna().sum(axis=1)
    cases["n_missing"] = 4 - cases["n_views"]
    return cases[cases["n_views"] > 0].reset_index(drop=True)


def run(cfg: dict) -> pd.DataFrame:
    pp = cfg["preprocess"]
    raw_dir, meta_dir = resolve(cfg["paths"]["raw_dir"]), resolve(cfg["paths"]["meta_dir"])
    png_dir = work_path(cfg, "png/real")
    png_dir.mkdir(parents=True, exist_ok=True)

    meta = load_metadata(meta_dir)
    print(f"[preprocess] {len(meta)} findings, {meta['patient_id'].nunique()} patients in metadata")

    folders = index_dicom_folders(raw_dir)
    print(f"[preprocess] found {len(folders)} full-mammogram DICOM folders under {raw_dir}")

    # one image per (patient, view); the same image can be listed in mass and calc CSVs
    imgs = meta.drop_duplicates(["patient_id", "view_key"])[["patient_id", "view_key", "folder"]].copy()
    imgs["dicom_path"] = imgs["folder"].map(folders)
    n_missing_files = imgs["dicom_path"].isna().sum()
    if n_missing_files:
        print(f"[preprocess] {n_missing_files} images listed in CSVs have no DICOM on disk (skipped)")
    imgs = imgs.dropna(subset=["dicom_path"])
    imgs["png_path"] = [str(png_dir / f"{p}_{v}.png") for p, v in zip(imgs["patient_id"], imgs["view_key"])]

    ok = Parallel(n_jobs=pp.get("n_jobs", 1))(
        delayed(_convert_one)(Path(s), Path(d), pp["image_size"], pp["clahe_clip_limit"], pp["clahe_tile_grid"])
        for s, d in zip(imgs["dicom_path"], imgs["png_path"])
    )
    imgs = imgs[np.array(ok, dtype=bool)]
    imgs.to_csv(work_path(cfg, "images.csv"), index=False)

    cases = build_cases(imgs, meta, pp.get("callback_as_benign", True))
    cases.to_csv(work_path(cfg, "cases.csv"), index=False)
    summarize_cases(cases)
    return cases


def summarize_cases(cases: pd.DataFrame) -> None:
    lab = cases["label"].value_counts().to_dict()
    print(f"[preprocess] {len(cases)} patient cases  (benign={lab.get(0, 0)}, malignant={lab.get(1, 0)})")
    for k in range(4):
        sub = cases[cases["n_missing"] == k]
        b, m = (sub["label"] == 0).sum(), (sub["label"] == 1).sum()
        print(f"             {k} missing view(s): {len(sub):5d}  ({b}B + {m}M)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. paths.raw_dir=...")
    a = ap.parse_args()
    run(load_config(a.config, a.set))


if __name__ == "__main__":
    main()
