"""Prepare MSSEG-2 / MICCAI 2021 extracted dataset folders for training.

Structure handled:
  <root>/<case_id>/
      flair_time01.nii.gz
      flair_time02.nii.gz
      ground_truth*.nii.gz (multiple raters/consensus)
"""

import os
import argparse
import shutil


def prepare_msseg2(src_dir, out_dir):
    img_dir = os.path.join(out_dir, "images")
    lbl_dir = os.path.join(out_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    print(f"[scanning] Source: {src_dir}")
    processed_count = 0

    for entry in sorted(os.listdir(src_dir)):
        case_path = os.path.join(src_dir, entry)
        if not os.path.isdir(case_path):
            continue

        case_id = entry
        tp1_img = None
        tp2_img = None
        gt_candidates = []

        # Parse patient folder contents
        for f in sorted(os.listdir(case_path)):
            if not f.endswith((".nii", ".nii.gz")):
                continue
            
            f_lower = f.lower()
            full_path = os.path.join(case_path, f)

            if "flair_time01" in f_lower or "flair_tp1" in f_lower:
                tp1_img = full_path
            elif "flair_time02" in f_lower or "flair_tp2" in f_lower:
                tp2_img = full_path
            elif "ground_truth" in f_lower or "consensus" in f_lower:
                gt_candidates.append(full_path)

        # Select primary label (prioritize consensus if available, else first ground_truth)
        label_img = None
        if gt_candidates:
            consensus_matches = [g for g in gt_candidates if "consensus" in os.path.basename(g).lower()]
            label_img = consensus_matches[0] if consensus_matches else gt_candidates[0]

        # Process complete cases
        if tp1_img and tp2_img and label_img:
            # Copy Timepoint 1 FLAIR
            ext1 = ".nii.gz" if tp1_img.endswith(".gz") else ".nii"
            shutil.copy(tp1_img, os.path.join(img_dir, f"{case_id}_tp1{ext1}"))

            # Copy Timepoint 2 FLAIR
            ext2 = ".nii.gz" if tp2_img.endswith(".gz") else ".nii"
            shutil.copy(tp2_img, os.path.join(img_dir, f"{case_id}_tp2{ext2}"))

            # Copy Ground Truth Label
            ext_lbl = ".nii.gz" if label_img.endswith(".gz") else ".nii"
            shutil.copy(label_img, os.path.join(lbl_dir, f"{case_id}{ext_lbl}"))

            processed_count += 1
            lbl_name = os.path.basename(label_img)
            print(f"  [ok] Case {case_id} | TP1 + TP2 + Label ({lbl_name})")
        else:
            missing = []
            if not tp1_img: missing.append("flair_time01")
            if not tp2_img: missing.append("flair_time02")
            if not label_img: missing.append("ground_truth")
            print(f"  [skip] Case {case_id}: Missing {missing}")

    print(f"\n[done] Processed {processed_count} cases into '{out_dir}'")


def main():
    p = argparse.ArgumentParser(description="Prepare MSSEG-2 dataset.")
    p.add_argument("src", nargs="?", help="Path to extracted dataset root directory")
    p.add_argument("--src", dest="src_flag", help="Path to extracted dataset root directory")
    p.add_argument("--out", default="./data", help="Output directory")
    args = p.parse_args()

    src = args.src or args.src_flag
    if not src or not os.path.exists(src):
        p.error("Valid source directory path required.")

    prepare_msseg2(src, args.out)


if __name__ == "__main__":
    main()