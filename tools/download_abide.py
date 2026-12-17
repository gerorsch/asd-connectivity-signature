"""
Clean, reproducible downloader for ABIDE I preprocessed ROI time series.

Source: Preprocessed Connectomes Project (PCP) on the FCP-INDI S3 bucket.
Default config matches the paper: C-PAC pipeline, filt_global strategy, AAL-116 atlas
(rois_aal .1D time series), plus the phenotypic CSV (age/sex/site/DX_GROUP).

Stdlib-only (urllib + csv + concurrent.futures) — no numpy/pandas/nilearn needed, so it
runs on a fresh machine before the project env is installed. Resumable (skips files that
already exist) and parallel.

Layout produced (so it matches data/data_loader.py expectations):
    <out>/<pipeline>/Phenotypic_V1_0b_preprocessed1.csv      # found by _find_pheno_file
    <out>/Phenotypic_V1_0b_preprocessed1.csv                 # convenience copy
    <out>/<pipeline>/<strategy>/<derivative>/<FILE_ID>_<derivative>.1D

Then point the trainer at the ROI dir, e.g.:
    export ABIDE_ROOT=<out>/cpac/filt_global/rois_aal

ABIDE II note: PCP does NOT host preprocessed ABIDE II ROI time series. Only raw ABIDE II
data exists on S3; obtaining comparable rois_aal requires running C-PAC yourself. See
docs/DATA_SETUP.md. This script intentionally covers ABIDE I only.

Usage:
    python data/download_abide.py --out /data/ABIDE_I
    python data/download_abide.py --out /data/ABIDE_I --site NYU UCLA --workers 16
    python data/download_abide.py --out /tmp/smoke --limit 3        # quick validation
"""
import argparse
import csv
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

S3_PREFIX = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative"
PHENO_NAME = "Phenotypic_V1_0b_preprocessed1.csv"
PHENO_URL = f"{S3_PREFIX}/{PHENO_NAME}"


def _ext_for(derivative):
    """ROI time-series derivatives are .1D; voxelwise maps (reho/alff/falff/vmhc/degree_*) are .nii.gz."""
    return ".1D" if derivative.startswith("rois_") else ".nii.gz"


def _download(url, dest, retries=3, timeout=60):
    """Download url -> dest with retries. Returns (status, msg).
    status in {'ok','skip','missing','error'}."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "skip", dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                f.write(r.read())
            if os.path.getsize(tmp) == 0:
                raise IOError("empty file")
            os.replace(tmp, dest)
            return "ok", dest
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):  # subject failed QC / derivative absent — expected, skip
                if os.path.exists(tmp):
                    os.remove(tmp)
                return "missing", f"{os.path.basename(dest)} (HTTP {e.code})"
            last = f"HTTP {e.code}"
        except Exception as e:  # noqa: BLE001 (network errors of many kinds)
            last = str(e)
        time.sleep(2 * attempt)
    if os.path.exists(tmp):
        os.remove(tmp)
    return "error", f"{os.path.basename(dest)}: {last}"


def read_file_ids(pheno_path, sites=None):
    """Read valid FILE_IDs (and their site) from the phenotypic CSV."""
    ids = []
    with open(pheno_path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            fid = (row.get("FILE_ID") or "").strip()
            if not fid or fid.lower() == "no_filename":
                continue
            site = (row.get("SITE_ID") or fid.split("_")[0]).strip()
            if sites and not any(fid.startswith(s) or site.startswith(s) for s in sites):
                continue
            ids.append(fid)
    return ids


def main():
    p = argparse.ArgumentParser(description="Download ABIDE I preprocessed ROI time series (PCP/S3)")
    p.add_argument("--out", required=True, help="Output root directory")
    p.add_argument("--pipeline", default="cpac", choices=["cpac", "ccs", "dparsf", "niak"])
    p.add_argument("--strategy", default="filt_global",
                   choices=["filt_global", "filt_noglobal", "nofilt_global", "nofilt_noglobal"])
    p.add_argument("--derivative", default="rois_aal",
                   help="ROI .1D (rois_aal, rois_cc200, rois_ho) or voxelwise .nii.gz "
                        "(reho, alff, falff, vmhc, degree_binarize, degree_weighted)")
    p.add_argument("--site", nargs="+", default=None, help="Optional site prefixes to include")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=0, help="Only download first N subjects (smoke test)")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 1. Phenotypic CSV (placed where data_loader._find_pheno_file looks + a root copy)
    pheno_pipeline = os.path.join(args.out, args.pipeline, PHENO_NAME)
    print(f"[1/2] Phenotypic CSV -> {pheno_pipeline}")
    st, msg = _download(PHENO_URL, pheno_pipeline)
    if st == "error":
        sys.exit(f"FATAL: could not download phenotypic CSV: {msg}")
    # convenience copy at out root
    root_copy = os.path.join(args.out, PHENO_NAME)
    if not os.path.exists(root_copy):
        try:
            with open(pheno_pipeline, "rb") as a, open(root_copy, "wb") as b:
                b.write(a.read())
        except OSError:
            pass

    # 2. ROI time series
    file_ids = read_file_ids(pheno_pipeline, sites=args.site)
    if args.limit:
        file_ids = file_ids[: args.limit]
    ext = _ext_for(args.derivative)
    roi_dir = os.path.join(args.out, args.pipeline, args.strategy, args.derivative)
    print(f"[2/2] {len(file_ids)} subjects -> {roi_dir}")
    print(f"      URL template: {S3_PREFIX}/Outputs/{args.pipeline}/{args.strategy}/{args.derivative}/<FILE_ID>_{args.derivative}{ext}")

    counts = {"ok": 0, "skip": 0, "missing": 0, "error": 0}
    errors = []

    def task(fid):
        fname = f"{fid}_{args.derivative}{ext}"
        url = f"{S3_PREFIX}/Outputs/{args.pipeline}/{args.strategy}/{args.derivative}/{fname}"
        return _download(url, os.path.join(roi_dir, fname))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(task, fid): fid for fid in file_ids}
        done = 0
        for fut in as_completed(futs):
            st, msg = fut.result()
            counts[st] = counts.get(st, 0) + 1
            if st == "error":
                errors.append(msg)
            done += 1
            if done % 50 == 0 or done == len(file_ids):
                print(f"  {done}/{len(file_ids)}  ok={counts['ok']} skip={counts['skip']} "
                      f"missing={counts['missing']} error={counts['error']}", flush=True)

    print("\n" + "=" * 60)
    print(f"Done. ok={counts['ok']} skip={counts['skip']} missing={counts['missing']} error={counts['error']}")
    n_files = len([f for f in os.listdir(roi_dir) if f.endswith(ext)]) if os.path.isdir(roi_dir) else 0
    print(f"{ext} files present: {n_files}")
    if errors:
        print(f"\n{len(errors)} errors (first 10):")
        for e in errors[:10]:
            print("  -", e)
    print("\nNext:")
    print(f"  export ABIDE_ROOT={roi_dir}")
    print("  python eval/loso_runner.py --epochs 50")


if __name__ == "__main__":
    main()
