"""Create a tiny fake CBIS-DDSM (DICOMs + description CSVs) in the real layout.

Only for checking that the code runs end-to-end; the images are simple
synthetic "breasts" and any metrics on them are meaningless.

    python scripts/make_dummy_cbis.py --out data/dummy --patients 160
    python run_pipeline.py --config configs/smoke_test.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

VIEWS = [("LEFT", "CC"), ("LEFT", "MLO"), ("RIGHT", "CC"), ("RIGHT", "MLO")]


def fake_mammogram(side: str, view: str, malignant: bool, rng: np.random.Generator, h=640, w=400) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, ry, rx = h / 2, h * rng.uniform(0.38, 0.46), w * rng.uniform(0.7, 0.9)
    x0 = 0 if side == "LEFT" else w
    breast = (((xx - x0) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    img = np.zeros((h, w), np.float32)
    tissue = rng.normal(0.45, 0.08, (h // 16, w // 16)).astype(np.float32)
    tissue = np.kron(tissue, np.ones((16, 16), np.float32))[:h, :w]
    img[breast] = tissue[breast]
    if view == "MLO":   # pectoral muscle triangle in the upper corner
        pect = (yy < h * 0.35 * (1 - np.abs(xx - x0) / (w * 0.5)))
        img[pect & breast] = 0.8
    if malignant:       # bright irregular lesion
        ly, lx = cy + rng.uniform(-0.2, 0.2) * h, abs(x0 - rx * rng.uniform(0.3, 0.6))
        r = rng.uniform(12, 25)
        ang = np.arctan2(yy - ly, xx - lx)
        rr = r * (1 + 0.3 * np.sin(7 * ang))
        img[((yy - ly) ** 2 + (xx - lx) ** 2 <= rr ** 2) & breast] = 0.95
    else:               # small smooth benign mass sometimes
        if rng.random() < 0.5:
            ly, lx = cy + rng.uniform(-0.2, 0.2) * h, abs(x0 - rx * rng.uniform(0.3, 0.6))
            img[((yy - ly) ** 2 + (xx - lx) ** 2 <= rng.uniform(8, 14) ** 2) & breast] = 0.7
    img = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
    return (img * 4095).astype(np.uint16)


def write_dicom(arr: np.ndarray, path: Path) -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality = "MG"
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = arr.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dummy")
    ap.add_argument("--patients", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    raw = out / "CBIS-DDSM"
    rows = {k: [] for k in ("mass_train", "mass_test", "calc_train", "calc_test")}

    for n in range(1, a.patients + 1):
        pid = f"P_{n:05d}"
        malignant = rng.random() < 0.45
        # rough CBIS-DDSM pattern: few complete, mostly 2 missing, some single-view
        n_views = rng.choice([4, 3, 2, 1], p=[0.15, 0.05, 0.6, 0.2])
        avail = [VIEWS[i] for i in sorted(rng.choice(4, n_views, replace=False))]
        ctype = rng.choice(["mass", "calcification"])
        split = "Training" if rng.random() < 0.8 else "Test"
        density = int(rng.integers(1, 5))
        for side, view in avail:
            folder = f"{'Mass' if ctype == 'mass' else 'Calc'}-{split}_{pid}_{side}_{view}"
            dcm = raw / folder / "07-20-2016-DDSM-NA-00000" / "1.000000-full mammogram images-00000" / "1-1.dcm"
            write_dicom(fake_mammogram(side, view, malignant, rng), dcm)
            path_benign = "BENIGN" if rng.random() < 0.7 else "BENIGN_WITHOUT_CALLBACK"
            r = {"patient_id": pid, "left or right breast": side, "image view": view, "abnormality id": 1,
                 "abnormality type": ctype, "assessment": 4 if malignant else 2,
                 "pathology": "MALIGNANT" if malignant else path_benign, "subtlety": 3,
                 "image file path": f"{folder}/1.3.6.1/1.3.6.1/000000.dcm",
                 "cropped image file path": f"{folder}_1/x/y/000000.dcm",
                 "ROI mask file path": f"{folder}_1/x/y/000001.dcm"}
            if ctype == "mass":
                r["breast_density"] = density
                rows["mass_train" if split == "Training" else "mass_test"].append(r)
            else:
                r["breast density"] = density
                rows["calc_train" if split == "Training" else "calc_test"].append(r)

    names = {"mass_train": "mass_case_description_train_set.csv", "mass_test": "mass_case_description_test_set.csv",
             "calc_train": "calc_case_description_train_set.csv", "calc_test": "calc_case_description_test_set.csv"}
    for k, r in rows.items():
        pd.DataFrame(r).to_csv(out / names[k], index=False)
    print(f"wrote {a.patients} fake patients to {out.resolve()}")


if __name__ == "__main__":
    main()
