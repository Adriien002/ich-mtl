"""Crop the baseline CT around the hemorrhage, for the expansion probe.

Input: a folder of baseline CT scans (NIfTI) and a folder of their lesion masks, here the
pseudo-masks of the Stage 1 in-house head (0 background, 1 ICH, 2 IVH, 3 perihematomal edema):

    python ../stage_1/predict.py --ckpt best.ckpt --head in_house --input ct_dir --output mask_dir

Each scan is reoriented to RAS, windowed to [-10, 140] HU and rescaled to [0, 1], resampled to
1 mm isotropic, cropped to the bounding box of ICH + IVH (labels 1, 2) with a 30-voxel margin,
then padded or center-cropped to 96^3. The mask goes through the same geometry.
An empty mask gives an all-zero crop.

Output: <output>/images/<id>.nii.gz (float32) and <output>/masks/<id>.nii.gz (uint8),
where <id> is the CT file name without .nii.gz.

Usage:
    python preprocessing/crop.py --images ct_dir --masks mask_dir --output crop_dir
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from monai.data import DataLoader, Dataset
from monai.transforms import (Compose, CropForegroundd, EnsureTyped, LoadImaged, Orientationd,
                              ResizeWithPadOrCropd, ScaleIntensityRanged, Spacingd)
from monai.utils import InterpolateMode

MARGIN_VOX = 30
CROP_SIZE = (96, 96, 96)
LESION_LABELS = (1, 2)   # ICH + IVH


def transforms():
    keys = ["img", "seg"]
    return Compose([
        LoadImaged(keys=keys, image_only=True, ensure_channel_first=True),
        EnsureTyped(keys=keys, data_type="tensor"),
        Orientationd(keys=keys, axcodes="RAS"),
        ScaleIntensityRanged(keys=["img"], a_min=-10.0, a_max=140.0, b_min=0.0, b_max=1.0, clip=True),
        Spacingd(keys=keys, pixdim=(1.0, 1.0, 1.0), mode=(InterpolateMode.BILINEAR, InterpolateMode.NEAREST)),
        # Bounding box computed on the mask, keeping only the ICH (1) and IVH (2) voxels: the edema (3)
        # and the background are ignored. One box encloses all these voxels, even distant foci.
        # The box gets a 30-voxel (30 mm) margin and is clipped at the image border; image and mask
        # are cropped with the same box.
        CropForegroundd(keys=keys, source_key="seg", margin=MARGIN_VOX, allow_smaller=True,
                        select_fn=lambda x: sum(x == lab for lab in LESION_LABELS) > 0),
        ResizeWithPadOrCropd(keys=keys, spatial_size=CROP_SIZE, mode="constant", value=0.0),
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="folder of baseline CT scans (.nii.gz)")
    ap.add_argument("--masks", required=True, type=Path, help="folder of the lesion masks")
    ap.add_argument("--mask-suffix", default="_seg",
                    help="mask file = <id><suffix>.nii.gz (default: the naming of stage_1/predict.py)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    files = []
    for img in sorted(args.images.glob("*.nii.gz")):
        case = img.name[:-len(".nii.gz")]
        seg = args.masks / f"{case}{args.mask_suffix}.nii.gz"
        if not seg.exists():
            raise FileNotFoundError(f"no mask for {img.name}: {seg}")
        files.append({"img": str(img), "seg": str(seg), "id": case})
    print(f"{len(files)} scans -> {args.output}")

    for sub in ("images", "masks"):
        (args.output / sub).mkdir(parents=True, exist_ok=True)
    loader = DataLoader(Dataset(files, transforms()), batch_size=1, num_workers=args.num_workers,
                        collate_fn=lambda x: x[0])
    for i, d in enumerate(loader):
        img, seg = d["img"], d["seg"]
        nib.save(nib.Nifti1Image(img[0].numpy().astype(np.float32), img.affine.numpy()),
                 str(args.output / "images" / f"{d['id']}.nii.gz"))
        nib.save(nib.Nifti1Image(seg[0].numpy().astype(np.uint8), seg.affine.numpy()),
                 str(args.output / "masks" / f"{d['id']}.nii.gz"))
        if not (seg > 0).any():
            print(f"  warning: empty mask for {d['id']}, the crop is all zeros")
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()
