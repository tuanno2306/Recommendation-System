"""Package preprocessed data and source code into clean Kaggle-ready ZIP bundles."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import List

from src.config import project_root

CODE_INCLUDE_DIRS = ["src", "configs", "notebooks", "scripts"]
CODE_INCLUDE_FILES = ["requirements_kaggle.txt", "README.md"]


def _collect_files(root: Path, include_data: bool) -> List[Path]:
    files: List[Path] = []
    for d in CODE_INCLUDE_DIRS:
        base = root / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                files.append(p)

    for f in CODE_INCLUDE_FILES:
        p = root / f
        if p.exists():
            files.append(p)

    if include_data:
        proc_dir = root / "data" / "processed"
        if not (proc_dir / "metadata.json").exists():
            raise FileNotFoundError(
                f"Processed data not found at {proc_dir}. Run `python3 -m src.data.preprocess` first."
            )
        for p in sorted(proc_dir.glob("*")):
            if p.is_file():
                files.append(p)

    return files


def build_zip(out_zip: Path, root: Path, include_data: bool) -> Path:
    files = _collect_files(root, include_data=include_data)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Creating {out_zip.name} ({len(files)} files, include_data={include_data})...", flush=True)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            arcname = f.relative_to(root).as_posix()
            zf.write(f, arcname=arcname)

    size_mb = out_zip.stat().st_size / (1024 ** 2)
    print(f"  Built {out_zip} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s", flush=True)
    return out_zip


def verify_zip(zip_path: Path, expect_data: bool) -> None:
    print(f"Verifying archive integrity & clean-directory import: {zip_path.name}...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupted file inside zip: {bad}")
        names = set(zf.namelist())

    assert "src/run_experiment.py" in names
    assert "configs/default.yaml" in names
    assert "notebooks/kaggle_train_all.ipynb" in names
    if expect_data:
        for req in ("data/processed/metadata.json", "data/processed/train_user.npy", "data/processed/probe_user.npy"):
            assert req in names, f"Missing expected data file in zip: {req}"

    # Extract code files into a clean temp dir and verify imports work standalone
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if not member.startswith("data/"):
                    zf.extract(member, tmp_path)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(tmp_path)
        cmd = [
            sys.executable,
            "-c",
            (
                "from src.config import load_config; "
                "from src.models.bias_baseline import BiasBaseline; "
                "from src.models.biased_mf import BiasedMF; "
                "from src.models.timesvdpp import TimeSVDPlusPlus; "
                "from src.models.deep_autorec import DeepAutoRec; "
                "from src.models.seq_transformer import CausalRatingTransformer; "
                "from src.models.ensemble import run_ensemble_blending; "
                "from src.evaluation.report import generate_full_report; "
                "cfg = load_config(); "
                "print('Clean-room import OK | project:', cfg['project']['name'])"
            ),
        ]
        subprocess.run(cmd, cwd=tmp_path, env=env, check=True)
    print(f"  [PASS] {zip_path.name} verified!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package project for Kaggle GPU training.")
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["full", "code", "both"],
        help="'full' (code + processed data), 'code' (code only), or 'both'.",
    )
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    root = project_root()
    dist_dir = root / "dist"

    if args.mode in ("code", "both"):
        code_zip = build_zip(dist_dir / "netflix_rcm_code.zip", root, include_data=False)
        if not args.no_verify:
            verify_zip(code_zip, expect_data=False)

    if args.mode in ("full", "both"):
        full_zip = build_zip(dist_dir / "netflix_rcm_full.zip", root, include_data=True)
        if not args.no_verify:
            verify_zip(full_zip, expect_data=True)


if __name__ == "__main__":
    main()
