#!/home/wkx/.conda/envs/py313/bin/python
"""Evaluate FCOS3D on nuScenes mini and save metrics to a txt file."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path("/tmp") / "xdg-cache"))
DEFAULT_REPO_ROOT = PROJECT_ROOT / "mmdetection3d-main"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "datasets" / "nuscenes_mini"
DEFAULT_ARCHIVE = DEFAULT_DATA_ROOT / "v1.0-mini.tgz"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_finetune_"
    "20210717_095645-8d806dc2.pth"
)
DEFAULT_CONFIG = (
    DEFAULT_REPO_ROOT
    / "configs/fcos3d/"
    "fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_nus-mono3d_finetune.py"
)
DEFAULT_WORK_DIR = PROJECT_ROOT / "work_dirs/fcos3d_nuscenes_mini_eval"
DEFAULT_METRICS_TXT = PROJECT_ROOT / "fcos3d_nuscenes_mini_metrics.txt"
_RUNTIME_CACHE: tuple[Any, Any] | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare nuScenes mini, evaluate the FCOS3D checkpoint with "
            "MMDetection3D, and write metrics to a txt file."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--metrics-txt", type=Path, default=DEFAULT_METRICS_TXT)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--extra-tag", default="nuscenes")
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu"],
        default="auto",
        help="Use cpu to force CUDA off before importing torch.",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Extract v1.0-mini.tgz even if the dataset directory exists.",
    )
    parser.add_argument(
        "--force-convert",
        action="store_true",
        help="Regenerate nuscenes_infos_*.pkl even if they already exist.",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip archive extraction and info-pkl generation.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only extract and generate info pkl files; do not run evaluation.",
    )
    return parser.parse_args()


def as_abs(path: Path) -> Path:
    return path.expanduser().resolve()


def fail(message: str) -> None:
    raise SystemExit(f"\nERROR: {message}\n")


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        fail(f"{label} not found: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        fail(f"{label} not found: {path}")


def prepend_pythonpath(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    old_pythonpath = os.environ.get("PYTHONPATH")
    paths = [str(repo_root)]
    if old_pythonpath:
        paths.append(old_pythonpath)
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)


@contextmanager
def working_directory(path: Path):
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def safe_extract_tgz(archive: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    dst_resolved = dst.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            target = (dst / member.name).resolve()
            if target != dst_resolved and dst_resolved not in target.parents:
                fail(f"Unsafe path inside archive: {member.name}")
        tar.extractall(dst, members=members)


def has_nuscenes_mini(data_root: Path, version: str) -> bool:
    needed = [
        data_root / version,
        data_root / "samples" / "CAM_FRONT",
        data_root / "samples" / "CAM_BACK",
    ]
    return all(path.exists() for path in needed)


def ensure_dataset_extracted(
    archive: Path, data_root: Path, version: str, force: bool
) -> None:
    if has_nuscenes_mini(data_root, version) and not force:
        print(f"Dataset already extracted under {data_root}")
        return

    require_file(archive, "nuScenes mini archive")
    print(f"Extracting {archive} to {data_root}")
    safe_extract_tgz(archive, data_root)

    if not has_nuscenes_mini(data_root, version):
        fail(
            "Archive extraction finished, but the expected nuScenes mini "
            f"folders were not found under {data_root}"
        )


def info_paths(data_root: Path, extra_tag: str) -> tuple[Path, Path]:
    return (
        data_root / f"{extra_tag}_infos_train.pkl",
        data_root / f"{extra_tag}_infos_val.pkl",
    )


def ensure_repo_nuscenes_link(repo_root: Path, data_root: Path) -> None:
    """Make update_infos_to_v2.py's hard-coded ./data/nuscenes path valid."""
    data_dir = repo_root / "data"
    link_path = data_dir / "nuscenes"
    data_dir.mkdir(parents=True, exist_ok=True)

    if link_path.is_symlink():
        if link_path.resolve() != data_root:
            link_path.unlink()
            link_path.symlink_to(data_root, target_is_directory=True)
        return

    if link_path.exists():
        if link_path.resolve() != data_root:
            fail(
                f"{link_path} already exists and does not point to {data_root}. "
                "Move it aside or pass --data-root that matches it."
            )
        return

    link_path.symlink_to(data_root, target_is_directory=True)


def ensure_info_files(
    repo_root: Path,
    data_root: Path,
    version: str,
    extra_tag: str,
    max_sweeps: int,
    force: bool,
) -> None:
    train_info, val_info = info_paths(data_root, extra_tag)
    if train_info.is_file() and val_info.is_file() and not force:
        print(f"Info files already exist: {train_info.name}, {val_info.name}")
        return

    ensure_repo_nuscenes_link(repo_root, data_root)
    try:
        from tools.dataset_converters import nuscenes_converter
        from tools.dataset_converters.update_infos_to_v2 import update_pkl_infos
    except ModuleNotFoundError as exc:
        fail(f"Missing dependency while preparing nuScenes info files: {exc.name}")

    print("Generating MMDetection3D nuScenes info files")
    print("Skipping GT database generation; it is only needed for training.")
    with working_directory(repo_root):
        nuscenes_converter.create_nuscenes_infos(
            str(data_root),
            extra_tag,
            version=version,
            max_sweeps=max_sweeps,
        )
        update_pkl_infos("nuscenes", out_dir=str(data_root), pkl_path=str(train_info))
        update_pkl_infos("nuscenes", out_dir=str(data_root), pkl_path=str(val_info))

    if not val_info.is_file():
        fail(f"Expected val info file was not generated: {val_info}")


def import_runtime(repo_root: Path) -> tuple[Any, Any]:
    global _RUNTIME_CACHE
    if _RUNTIME_CACHE is not None:
        return _RUNTIME_CACHE

    prepend_pythonpath(repo_root)
    try:
        from mmengine.config import Config
        from mmengine.registry import RUNNERS
        from mmengine.runner import Runner

        from mmdet3d.utils import register_all_modules
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        fail(
            f"Missing Python dependency: {missing}\n"
            "Activate an OpenMMLab environment first, then install the "
            "dependencies for this mmdetection3d-main checkout. Typical "
            "commands are:\n"
            "  /home/wkx/.conda/envs/py313/bin/python -m pip install -U openmim\n"
            "  /home/wkx/.conda/envs/py313/bin/mim install "
            "\"mmcv>=2.0.0rc4,<2.2.0\" "
            "\"mmdet>=3.0.0rc5,<3.4.0\" \"mmengine>=0.8.0,<1.0.0\"\n"
            "  /home/wkx/.conda/envs/py313/bin/python -m pip install "
            f"-r {repo_root / 'requirements.txt'}\n"
            "  /home/wkx/.conda/envs/py313/bin/python -m pip install "
            f"-v -e {repo_root}"
        )
    except (AssertionError, ImportError) as exc:
        fail(
            "OpenMMLab runtime import failed:\n"
            f"  {exc}\n"
            "Check that torch, mmcv, mmdet, mmengine, and mmdet3d match "
            "the versions required by this mmdetection3d-main checkout."
        )

    register_all_modules(init_default_scope=True)
    _RUNTIME_CACHE = (Config, (Runner, RUNNERS))
    return _RUNTIME_CACHE


def set_loader_dataset(
    loader_cfg: Any,
    data_root: Path,
    ann_file: str,
    batch_size: int,
    num_workers: int,
    version: str,
) -> None:
    loader_cfg.batch_size = batch_size
    loader_cfg.num_workers = num_workers
    if num_workers == 0:
        loader_cfg.persistent_workers = False

    dataset_cfg = loader_cfg.dataset
    dataset_cfg.data_root = str(data_root)
    dataset_cfg.ann_file = ann_file
    dataset_cfg.test_mode = True
    dataset_cfg.load_type = "mv_image_based"
    dataset_cfg.box_type_3d = "Camera"
    dataset_cfg.modality = dict(use_lidar=False, use_camera=True)
    metainfo = dict(dataset_cfg.get("metainfo", {}))
    metainfo["version"] = version
    dataset_cfg.metainfo = metainfo


def configure_eval_cfg(
    cfg: Any,
    data_root: Path,
    checkpoint: Path,
    work_dir: Path,
    extra_tag: str,
    batch_size: int,
    num_workers: int,
    version: str,
) -> Any:
    ann_file_name = f"{extra_tag}_infos_val.pkl"
    ann_file_path = data_root / ann_file_name
    require_file(ann_file_path, "MMDetection3D val info file")

    cfg.work_dir = str(work_dir)
    cfg.load_from = str(checkpoint)
    cfg.launcher = "none"

    set_loader_dataset(
        cfg.test_dataloader, data_root, ann_file_name, batch_size, num_workers, version
    )
    if "val_dataloader" in cfg:
        set_loader_dataset(
            cfg.val_dataloader,
            data_root,
            ann_file_name,
            batch_size,
            num_workers,
            version,
        )

    evaluator_cfg = cfg.test_evaluator
    evaluator_cfg.data_root = str(data_root)
    evaluator_cfg.ann_file = str(ann_file_path)
    evaluator_cfg.metric = "bbox"
    evaluator_cfg.modality = dict(use_lidar=False, use_camera=True)
    evaluator_cfg.jsonfile_prefix = str(work_dir / "nuscenes_eval")
    if "val_evaluator" in cfg:
        cfg.val_evaluator = evaluator_cfg

    return cfg


def to_builtin(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    return value


def format_metrics_txt(
    metrics: Mapping[str, Any],
    config: Path,
    checkpoint: Path,
    data_root: Path,
    work_dir: Path,
) -> str:
    plain_metrics = to_builtin(metrics)
    preferred = []
    preferred.extend(k for k in plain_metrics if k.endswith("/NDS"))
    preferred.extend(k for k in plain_metrics if k.endswith("/mAP"))
    remaining = sorted(k for k in plain_metrics if k not in set(preferred))
    ordered_keys = preferred + remaining

    lines = [
        "FCOS3D nuScenes mini evaluation",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"config: {config}",
        f"checkpoint: {checkpoint}",
        f"data_root: {data_root}",
        f"work_dir: {work_dir}",
        "",
        "metrics:",
    ]
    for key in ordered_keys:
        value = plain_metrics[key]
        if isinstance(value, float):
            lines.append(f"{key}: {value:.6f}")
        else:
            lines.append(f"{key}: {value}")
    lines.append("")
    lines.append("metrics_json:")
    lines.append(json.dumps(plain_metrics, indent=2, sort_keys=True))
    lines.append("")
    return "\n".join(lines)


def run_evaluation(args: argparse.Namespace) -> Mapping[str, Any]:
    Config, runner_tools = import_runtime(args.repo_root)
    Runner, RUNNERS = runner_tools

    cfg = Config.fromfile(args.config)
    cfg = configure_eval_cfg(
        cfg=cfg,
        data_root=args.data_root,
        checkpoint=args.checkpoint,
        work_dir=args.work_dir,
        extra_tag=args.extra_tag,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        version=args.version,
    )

    if "runner_type" not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        runner = RUNNERS.build(cfg)
    metrics = runner.test()
    return to_builtin(metrics)


def main() -> None:
    args = parse_args()
    args.repo_root = as_abs(args.repo_root)
    args.data_root = as_abs(args.data_root)
    args.archive = as_abs(args.archive)
    args.config = as_abs(args.config)
    args.checkpoint = as_abs(args.checkpoint)
    args.work_dir = as_abs(args.work_dir)
    args.metrics_txt = as_abs(args.metrics_txt)

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    require_dir(args.repo_root, "mmdetection3d repo")
    require_file(args.config, "FCOS3D config")
    require_file(args.checkpoint, "FCOS3D checkpoint")
    prepend_pythonpath(args.repo_root)

    if not args.skip_prepare:
        import_runtime(args.repo_root)
        ensure_dataset_extracted(
            args.archive, args.data_root, args.version, args.force_extract
        )
        ensure_info_files(
            args.repo_root,
            args.data_root,
            args.version,
            args.extra_tag,
            args.max_sweeps,
            args.force_convert,
        )

    if args.prepare_only:
        print("Preparation finished; evaluation skipped because --prepare-only was set.")
        return

    args.work_dir.mkdir(parents=True, exist_ok=True)
    metrics = run_evaluation(args)
    txt = format_metrics_txt(
        metrics, args.config, args.checkpoint, args.data_root, args.work_dir
    )
    args.metrics_txt.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_txt.write_text(txt, encoding="utf-8")
    print(f"Metrics written to {args.metrics_txt}")


if __name__ == "__main__":
    main()
