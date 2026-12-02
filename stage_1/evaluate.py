"""Evaluate one checkpoint on the test sets: predicts every test volume, then scores it
against its ground truth (segmentation Dice, Table 2; subtype AUC with --cls, Table 3).

Usage:
  # paper evaluation: Dice on the 4 datasets + subtype AUC
  python evaluate.py --ckpt path/to/best.ckpt --config configs/final.yaml --name my_run --cls

  # Dice on MBH only, keeping the predicted masks
  python evaluate.py --ckpt path/to/best.ckpt --datasets mbh --save-nifti

  # AUC only (no segmentation dataset)
  python evaluate.py --ckpt path/to/best.ckpt --cls --datasets

Arguments:
  --ckpt         checkpoint to evaluate (required).
  --config       run config used to rebuild the model; default: config.yaml next to the
                 checkpoint, else configs/final.yaml. The weights must match it exactly
                 (strict loading, error otherwise).
  --name         run name, written in the 'run' column of the CSVs (default: run).
  --datasets     segmentation test sets among instance, in_house, mbh, physionet
                 (default: all four; a missing dataset is skipped).
  --cls          also compute the subtype AUC.
  --save-nifti   write the predicted masks to $ICH_OUTPUT_DIR/predictions/<name>/<ckpt>/<dataset>/.
  --no-postproc  raw MBH Dice, without the post-processing of the paper.
  --out          Dice CSV (default: $ICH_OUTPUT_DIR/dice_table_long.csv).

Paths: test data under $ICH_DATA_ROOT, outputs under $ICH_OUTPUT_DIR (see config.py).

Outputs:
  - printed: Dice per dataset (mean ± std across its classes) and
    Overall = mean ± std of INSTANCE, In-house and MBH (PhysioNet printed apart);
    with --cls, AUC per subtype and mean AUC over IPH, IVH, SAH, SDH.
  - CSVs, appended to: --out (default dice_table_long.csv), one Dice per volume and
    class; auc_table_long.csv, one AUC per subtype.
  EDH is not scored (MBH channel 1 is predicted but ignored, as in the paper).

What it does, per test volume:
  - same preprocessing as training (RAS, 1 mm, CropForeground, -10/140 HU, pad, normalize);
  - sliding window 96^3, overlap 0.5, gaussian; Invertd then argmax, so the Dice is
    computed in the original image space against the raw mask;
  - MBH: post-processing of postprocess_mbh.py (as in the paper and for every baseline);
  - PhysioNet: INSTANCE head, masks 0/255 binarized;
  - Dice per class, NaN when the class is absent from the ground truth; a class score
    is the mean over the volumes where it is present (support printed as n=).
  - --cls: classification test cohort (healthy included) + annotated MBH-Seg volumes;
    volume probability = max over dense 96^3 patches (same as predict.py).
"""
import argparse
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import monai.transforms as T
from monai.data import DataLoader, PersistentDataset, decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceHelper
from monai.networks.utils import one_hot
from torchmetrics.classification import MultilabelAUROC
from tqdm import tqdm

import config
import data.dataset as dataset
from models.lightning_module import load_trained_model
from postprocess_mbh import postprocess_mbh
from predict import TRANSFORMS as CLS_TRANSFORMS, sliding_window_cls

OUT_LONG = Path(config.PROJECT_ROOT) / "dice_table_long.csv"
OUT_AUC = Path(config.PROJECT_ROOT) / "auc_table_long.csv"
CACHE_ROOT = Path(os.environ.get("ICH_CACHE_DIR", Path(config.PROJECT_ROOT) / "cache")) / "test"
ROI_SIZE = (96, 96, 96)
IN_DOMAIN = ("instance", "in_house", "mbh")
CLS_SHORT = dict(zip(config.CLASS_NAMES, ["any", "EDH", "IPH", "IVH", "SAH", "SDH"]))
AUC_CLASSES = ("IPH", "IVH", "SAH", "SDH")   # subtypes reported (EDH and 'any' are not)

# The PersistentDataset cache depends only on the dataset and the transforms, not on
# the checkpoint: it is shared by all evaluations.
DATASETS = {
    "instance": dict(task="seg_instance", get_data=dataset.get_instance_segmentation_data,
                     num_classes=2, class_names=["Hematoma"]),
    "in_house": dict(task="seg_inhouse", get_data=dataset.get_inhouse_segmentation_data,
                     num_classes=4, class_names=["ICH", "IVH", "PHE"]),
    "mbh":      dict(task="seg_orig", get_data=dataset.get_segmentation_data,
                     num_classes=6, class_names=[None, "IPH", "IVH", "SAH", "SDH"], postproc=True),  # None = EDH, not scored
    "physionet": dict(task="seg_instance", get_data=dataset.get_physionet_segmentation_data,
                      num_classes=2, class_names=["Hematoma"], binarize_label=True),
}

TRANSFORMS = T.Compose([
    T.LoadImaged(keys=["image", "label"]),
    T.EnsureChannelFirstd(keys=["image", "label"]),
    T.Orientationd(keys=["image", "label"], axcodes="RAS"),
    T.Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=["trilinear", "nearest"]),
    T.CropForegroundd(keys=["image", "label"], source_key="image"),
    T.ScaleIntensityRanged(keys=["image"], a_min=-10, a_max=140, b_min=0.0, b_max=1.0, clip=True),
    T.SpatialPadd(keys=["image", "label"], spatial_size=config.img_size, mode="constant", value=0.0),
    T.NormalizeIntensityd(keys=["image"], channel_wise=True, nonzero=config.non_zero_norm),
])


def eval_dataset(model, device, ds_key, save_dir=None, postproc=True):
    """Dice per volume and per class, in the original image space."""
    cfg = DATASETS[ds_key]
    num_classes, class_names = cfg["num_classes"], cfg["class_names"]
    postproc = postproc and cfg.get("postproc", False)

    def seg_predictor(x):
        return model(x, task=cfg["task"])[0]

    cache_dir = CACHE_ROOT / ds_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_list = cfg["get_data"](split="test")
    if not data_list:
        print(f"  {ds_key}: no test volume found, skipped", flush=True)
        return []
    ds = PersistentDataset(data_list, transform=TRANSFORMS, cache_dir=str(cache_dir))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)

    inverter = T.Invertd(keys=["pred"], transform=TRANSFORMS, orig_keys=["image"],
                         nearest_interp=False, to_tensor=False)
    dice_helper = DiceHelper(include_background=False, softmax=False, reduction="none")

    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=ds_key, file=sys.stdout):
            images = batch["image"].to(device)
            batch["pred"] = sliding_window_inference(
                images, roi_size=ROI_SIZE, sw_batch_size=2,
                predictor=seg_predictor, overlap=0.5, mode="gaussian")

            decollated = decollate_batch(batch)
            pred = inverter(decollated[0])["pred"]          # [C, H, W, D] original space
            argmax_map = torch.argmax(pred, dim=0).cpu().numpy().astype(np.uint8)
            if postproc:
                argmax_map = postprocess_mbh(argmax_map)
            filename = Path(decollated[0]["image"].meta["filename_or_obj"]).name

            orig_seg = nib.load(decollated[0]["label"].meta["filename_or_obj"]).get_fdata()
            orig_seg = (orig_seg > 0) if cfg.get("binarize_label") else orig_seg
            orig_seg = orig_seg.astype(np.uint8)
            pred_t = torch.from_numpy(argmax_map).unsqueeze(0).unsqueeze(0).to(device)
            target_t = torch.from_numpy(orig_seg).unsqueeze(0).unsqueeze(0).to(device)
            scores, _ = dice_helper(one_hot(pred_t, num_classes=num_classes),
                                    one_hot(target_t, num_classes=num_classes))

            for i, name in enumerate(class_names):
                if name is None:
                    continue
                rows.append({"dataset": ds_key, "class": name, "filename": filename,
                             "postproc": postproc, "dice": float(scores[0, i]) * 100})

            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                nib.save(nib.Nifti1Image(argmax_map, pred.meta["affine"]),
                         str(save_dir / f"PRED_{filename}"))
            del images, pred_t, target_t
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return rows


def eval_classification(model, device):
    """Volume-level AUC per class on the test cases that have a case-level label."""
    cases = dataset.get_classification_data(split="test")
    cases += [d for d in dataset.get_segmentation_data(split="test") if d["task"] == "seg_multi"]
    if not cases:
        print("  cls: no test case found, skipped", flush=True)
        return []
    cache_dir = CACHE_ROOT / "cls"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ds = PersistentDataset([{"image": d["image"]} for d in cases], transform=CLS_TRANSFORMS,
                           cache_dir=str(cache_dir))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)

    probs = []
    for batch in tqdm(loader, desc="cls", file=sys.stdout):
        img = batch["image"]
        probs.append(sliding_window_cls(img.as_tensor() if hasattr(img, "as_tensor") else img, model, device))
    probs = torch.stack(probs)                                          # (N, 6)
    labels = torch.stack([d["class_label"] for d in cases]).int()       # (N, 6)
    aucs = MultilabelAUROC(num_labels=config.NUM_CLASSES, average=None)(probs, labels)
    return [{"class": CLS_SHORT[c], "auc": float(a), "n_pos": int(labels[:, i].sum()), "n": len(cases)}
            for i, (c, a) in enumerate(zip(config.CLASS_NAMES, aucs)) if CLS_SHORT[c] in AUC_CLASSES]


def report_seg(df, datasets):
    """Paper protocol (Table 2): dataset score = mean ± std across its classes;
    Overall = mean ± std across the three in-domain datasets (PhysioNet reported apart)."""
    print("\n  ----- segmentation, Dice -----")
    scores = {}
    for ds_key in datasets:
        sub = df[df.dataset == ds_key]
        if sub.empty:
            continue
        # per-class mean over the volumes where the class is present (NaN ignored),
        # then mean over classes.
        per_class = sub.groupby("class", sort=False)["dice"].mean()
        support = sub.groupby("class", sort=False)["dice"].count()
        scores[ds_key] = per_class.mean()
        std = f"±{per_class.std():5.2f}" if len(per_class) > 1 else " " * 6
        detail = " | ".join(f"{c}={v:.2f} (n={support[c]})" for c, v in per_class.items())
        print(f"  {ds_key:<9} {scores[ds_key]:6.2f} {std}   {detail}")
    in_domain = pd.Series({k: scores[k] for k in IN_DOMAIN if k in scores})
    if len(in_domain) == len(IN_DOMAIN):
        print(f"  {'overall':<9} {in_domain.mean():6.2f} ±{in_domain.std():5.2f}   (mean of {', '.join(IN_DOMAIN)})")


def report_cls(df):
    """Paper protocol (Table 3): mean AUC over IPH, IVH, SAH and SDH, ± std across subtypes."""
    auc = df.set_index("class")["auc"]
    print(f"\n  ----- subtype classification, AUC (n={df['n'].iloc[0]} cases) -----")
    print("  " + " | ".join(f"{c}={v:.4f}" for c, v in auc.items()))
    print(f"  mean AUC  {auc.mean():.4f} ±{auc.std():.4f}")


def append_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.4f")
    print(f"  -> {path} (+{len(df)} rows)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--config", type=Path, help="run config (default: config.yaml next to the checkpoint)")
    ap.add_argument("--name", default="run", help="name of the run (CSV column)")
    ap.add_argument("--datasets", nargs="*", default=["instance", "in_house", "mbh", "physionet"],
                    choices=list(DATASETS),
                    help="segmentation datasets to evaluate (missing ones are skipped; none with --cls = AUC only)")
    ap.add_argument("--out", type=Path, default=OUT_LONG,
                    help="long-format Dice CSV, appended to (default: $ICH_OUTPUT_DIR/dice_table_long.csv)")
    ap.add_argument("--save-nifti", action="store_true",
                    help="also write the predicted masks as NIfTI")
    ap.add_argument("--no-postproc", action="store_true",
                    help="raw Dice on MBH, without the post-processing of the paper")
    ap.add_argument("--cls", action="store_true",
                    help="also compute the subtype AUC (Table 3), written to $ICH_OUTPUT_DIR/auc_table_long.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.ckpt.exists():
        sys.exit(f"checkpoint not found: {args.ckpt}")
    model = load_trained_model(args.ckpt, args.config, map_location=device)
    model.eval().to(device)
    meta = {"run": args.name, "decoder_sharing": model.cfg["model"]["decoder_sharing"],
            "checkpoint": args.ckpt.name}

    seg_rows = []
    for ds_key in args.datasets:
        save_dir = (Path(config.PROJECT_ROOT) / "predictions" / args.name / args.ckpt.stem / ds_key
                    if args.save_nifti else None)
        seg_rows += eval_dataset(model, device, ds_key, save_dir, postproc=not args.no_postproc)
    cls_rows = eval_classification(model, device) if args.cls else []
    if not seg_rows and not cls_rows:
        sys.exit("no test volume found in any dataset (check ICH_DATA_ROOT)")

    if seg_rows:
        df = pd.DataFrame([{**meta, **r} for r in seg_rows])
        report_seg(df, args.datasets)
        append_csv(df, args.out)
    if cls_rows:
        df = pd.DataFrame([{**meta, **r} for r in cls_rows])
        report_cls(df)
        append_csv(df, OUT_AUC)


if __name__ == "__main__":
    main()
