#!/home/wkx/.conda/envs/py313/bin/python
"""Run an input bit-flip attack on FCOS3D nuScenes mini evaluation."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import eval_fcos3d_nuscenes_mini as clean_eval


PROJECT_ROOT = clean_eval.PROJECT_ROOT
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "attack_input_bitflip"
DEFAULT_WORK_DIR = PROJECT_ROOT / "work_dirs" / "fcos3d_nuscenes_mini_input_bitflip"
DEFAULT_METRICS_TXT = DEFAULT_OUTPUT_DIR / "input_bitflip_metrics.txt"
DEFAULT_CLEAN_METRICS_TXT = clean_eval.DEFAULT_METRICS_TXT
SUMMARY_METRIC_SUFFIXES = ("NDS", "mAP", "mATE", "mASE", "mAOE", "mAVE", "mAAE")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply uint8 input bit-flip noise to nuScenes camera images, "
            "evaluate FCOS3D, and save attacked input/output images."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=clean_eval.DEFAULT_REPO_ROOT)
    parser.add_argument("--data-root", type=Path, default=clean_eval.DEFAULT_DATA_ROOT)
    parser.add_argument("--archive", type=Path, default=clean_eval.DEFAULT_ARCHIVE)
    parser.add_argument("--config", type=Path, default=clean_eval.DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=clean_eval.DEFAULT_CHECKPOINT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--metrics-txt", type=Path, default=DEFAULT_METRICS_TXT)
    parser.add_argument(
        "--clean-metrics-txt",
        type=Path,
        default=DEFAULT_CLEAN_METRICS_TXT,
        help="Clean evaluation txt used to write clean-vs-attack comparison.",
    )
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--extra-tag", default="nuscenes")
    parser.add_argument("--max-sweeps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu"],
        default="auto",
        help="Use cpu to force CUDA off before importing torch.",
    )
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--force-convert", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument(
        "--flip-pattern",
        choices=("random", "per_pixel"),
        default="per_pixel",
        help=(
            "random flips fixed random byte positions; per_pixel flips one "
            "random channel/bit at every pixel."
        ),
    )
    parser.add_argument(
        "--flips-per-image",
        type=int,
        default=5000,
        help="Used only when --flip-pattern=random.",
    )
    parser.add_argument(
        "--bit-mode",
        choices=("random", "lsb", "msb"),
        default="random",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save-limit",
        type=int,
        default=500,
        help="Save up to this many attacked input images and visualized outputs.",
    )
    parser.add_argument(
        "--score-thr",
        type=float,
        default=0.30,
        help="Prediction score threshold used only for saved output images.",
    )
    return parser.parse_args()


def sample_bits(
    rng: np.random.Generator,
    shape: int | tuple[int, ...],
    bit_mode: str,
) -> np.ndarray:
    if bit_mode == "lsb":
        return np.zeros(shape, dtype=np.uint8)
    if bit_mode == "msb":
        return np.full(shape, 7, dtype=np.uint8)
    return rng.integers(0, 8, size=shape, dtype=np.uint8)


def apply_random_bit_flips(
    image: np.ndarray,
    rng: np.random.Generator,
    flips_per_image: int,
    bit_mode: str,
) -> np.ndarray:
    attacked = np.ascontiguousarray(image).copy()
    flat = attacked.reshape(-1)
    if flat.size == 0 or flips_per_image <= 0:
        return attacked

    positions = rng.integers(0, flat.size, size=flips_per_image, dtype=np.int64)
    bits = sample_bits(rng, flips_per_image, bit_mode)
    masks = np.left_shift(np.ones(flips_per_image, dtype=np.uint8), bits)
    flat[positions] = np.bitwise_xor(flat[positions], masks)
    return attacked


def apply_per_pixel_bit_flips(
    image: np.ndarray,
    rng: np.random.Generator,
    bit_mode: str,
) -> np.ndarray:
    attacked = np.ascontiguousarray(image).copy()
    if attacked.ndim != 3 or attacked.shape[2] == 0:
        return attacked

    height, width, channels = attacked.shape
    rows = np.arange(height)[:, None]
    cols = np.arange(width)[None, :]
    channel_choices = rng.integers(
        0, channels, size=(height, width), dtype=np.int64
    )
    bits = sample_bits(rng, (height, width), bit_mode)
    masks = np.left_shift(np.ones((height, width), dtype=np.uint8), bits)
    attacked[rows, cols, channel_choices] = np.bitwise_xor(
        attacked[rows, cols, channel_choices], masks
    )
    return attacked


def register_input_bitflip_transform(repo_root: Path) -> None:
    clean_eval.prepend_pythonpath(repo_root)

    import mmcv
    from mmcv.transforms.base import BaseTransform

    from mmdet3d.registry import TRANSFORMS

    @TRANSFORMS.register_module(force=True)
    class InputBitFlipAttack3D(BaseTransform):
        def __init__(
            self,
            output_dir: str,
            flip_pattern: str = "per_pixel",
            flips_per_image: int = 5000,
            bit_mode: str = "random",
            seed: int = 0,
            save_limit: int = 500,
        ) -> None:
            self.output_dir = Path(output_dir).expanduser().resolve()
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.flip_pattern = flip_pattern
            self.flips_per_image = flips_per_image
            self.bit_mode = bit_mode
            self.seed = seed
            self.save_limit = save_limit

        def transform(self, results: dict) -> dict:
            image = results["img"]
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)

            sample_idx = int(results.get("sample_idx", 0))
            rng = np.random.default_rng(self.seed + sample_idx)

            if self.flip_pattern == "per_pixel":
                attacked = apply_per_pixel_bit_flips(image, rng, self.bit_mode)
                flip_count = int(attacked.shape[0] * attacked.shape[1])
            else:
                attacked = apply_random_bit_flips(
                    image, rng, self.flips_per_image, self.bit_mode
                )
                flip_count = int(self.flips_per_image)

            results["img"] = attacked
            results["input_bitflip"] = {
                "flip_pattern": self.flip_pattern,
                "bit_mode": self.bit_mode,
                "seed": self.seed,
                "num_flips": flip_count,
            }

            if 0 <= sample_idx < self.save_limit:
                cam_id = "CAM"
                if "images" in results and len(results["images"]) == 1:
                    cam_id = next(iter(results["images"]))
                filename = f"{sample_idx:05d}_{cam_id}_input_bitflip.png"
                attacked_path = self.output_dir / filename
                mmcv.imwrite(attacked, str(attacked_path))

                results["img_path"] = str(attacked_path)
                if "images" in results and len(results["images"]) == 1:
                    results["images"][cam_id]["img_path"] = str(attacked_path)

            return results


def set_pipeline_with_attack(cfg: Any, args: argparse.Namespace) -> None:
    attack_cfg = dict(
        type="InputBitFlipAttack3D",
        output_dir=str(args.output_dir / "input_images"),
        flip_pattern=args.flip_pattern,
        flips_per_image=args.flips_per_image,
        bit_mode=args.bit_mode,
        seed=args.seed,
        save_limit=args.save_limit,
    )

    def inject(dataset_cfg: Any) -> None:
        pipeline = list(dataset_cfg.pipeline)
        insert_idx = 1
        for idx, step in enumerate(pipeline):
            step_type = step.get("type") if isinstance(step, Mapping) else None
            if step_type == "LoadImageFromFileMono3D":
                insert_idx = idx + 1
                break
        pipeline.insert(insert_idx, attack_cfg)
        dataset_cfg.pipeline = pipeline

    inject(cfg.test_dataloader.dataset)
    if "val_dataloader" in cfg:
        inject(cfg.val_dataloader.dataset)


def configure_visual_outputs(cfg: Any, args: argparse.Namespace) -> None:
    cfg.default_hooks.visualization.draw = True
    cfg.default_hooks.visualization.interval = 1
    cfg.default_hooks.visualization.score_thr = args.score_thr
    cfg.default_hooks.visualization.draw_gt = False
    cfg.default_hooks.visualization.draw_pred = True
    cfg.default_hooks.visualization.vis_task = "mono_det"
    cfg.default_hooks.visualization.test_out_dir = "output_images"


def load_metrics_json_from_txt(metrics_txt: Path) -> dict[str, Any]:
    if not metrics_txt.is_file():
        return {}
    text = metrics_txt.read_text(encoding="utf-8")
    marker = "metrics_json:"
    if marker not in text:
        return {}
    json_text = text.split(marker, 1)[1].strip()
    if not json_text:
        return {}
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        return {}


def find_metric_key(metrics: Mapping[str, Any], suffix: str) -> str | None:
    wanted = f"/{suffix}"
    for key in metrics:
        if key.endswith(wanted):
            return key
    return None


def format_metric_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def append_clean_attack_comparison(
    lines: list[str],
    clean_metrics: Mapping[str, Any],
    attack_metrics: Mapping[str, Any],
) -> None:
    if not clean_metrics:
        lines.extend(
            [
                "clean_vs_attack_summary:",
                "clean metrics txt not found or has no metrics_json; comparison skipped.",
                "",
            ]
        )
        return

    lines.extend(
        [
            "clean_vs_attack_summary:",
            "metric\tclean\tattack\tdelta(attack-clean)\trelative_change",
        ]
    )
    for suffix in SUMMARY_METRIC_SUFFIXES:
        clean_key = find_metric_key(clean_metrics, suffix)
        attack_key = find_metric_key(attack_metrics, suffix)
        if clean_key is None or attack_key is None:
            continue
        clean_value = clean_metrics[clean_key]
        attack_value = attack_metrics[attack_key]
        if isinstance(clean_value, (int, float)) and isinstance(
            attack_value, (int, float)
        ):
            delta = float(attack_value) - float(clean_value)
            if float(clean_value) != 0:
                relative = delta / float(clean_value)
                relative_text = f"{relative:+.2%}"
            else:
                relative_text = "nan"
            lines.append(
                f"{suffix}\t{float(clean_value):.6f}\t"
                f"{float(attack_value):.6f}\t{delta:+.6f}\t{relative_text}"
            )
        else:
            lines.append(
                f"{suffix}\t{format_metric_value(clean_value)}\t"
                f"{format_metric_value(attack_value)}\t-\t-"
            )
    lines.append("")


def format_attack_metrics_txt(
    metrics: Mapping[str, Any],
    args: argparse.Namespace,
    output_images_dir: Path,
) -> str:
    plain_metrics = clean_eval.to_builtin(metrics)
    clean_metrics = load_metrics_json_from_txt(args.clean_metrics_txt)
    preferred = []
    preferred.extend(k for k in plain_metrics if k.endswith("/NDS"))
    preferred.extend(k for k in plain_metrics if k.endswith("/mAP"))
    remaining = sorted(k for k in plain_metrics if k not in set(preferred))

    lines = [
        "FCOS3D nuScenes mini input bit-flip attack evaluation",
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"config: {args.config}",
        f"checkpoint: {args.checkpoint}",
        f"data_root: {args.data_root}",
        f"work_dir: {args.work_dir}",
        f"clean_metrics_txt: {args.clean_metrics_txt}",
        f"input_images_dir: {args.output_dir / 'input_images'}",
        f"output_images_dir: {output_images_dir}",
        "",
        "attack:",
        f"flip_pattern: {args.flip_pattern}",
        f"flips_per_image: {args.flips_per_image}",
        f"bit_mode: {args.bit_mode}",
        f"seed: {args.seed}",
        f"save_limit: {args.save_limit}",
        "",
    ]
    append_clean_attack_comparison(lines, clean_metrics, plain_metrics)
    lines.append("metrics:")
    for key in preferred + remaining:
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


def run_attack_evaluation(args: argparse.Namespace) -> Mapping[str, Any]:
    Config, runner_tools = clean_eval.import_runtime(args.repo_root)
    Runner, RUNNERS = runner_tools
    register_input_bitflip_transform(args.repo_root)

    cfg = Config.fromfile(args.config)
    cfg = clean_eval.configure_eval_cfg(
        cfg=cfg,
        data_root=args.data_root,
        checkpoint=args.checkpoint,
        work_dir=args.work_dir,
        extra_tag=args.extra_tag,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        version=args.version,
    )
    set_pipeline_with_attack(cfg, args)
    configure_visual_outputs(cfg, args)

    if "runner_type" not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        runner = RUNNERS.build(cfg)
    return clean_eval.to_builtin(runner.test())


def newest_output_images_dir(work_dir: Path) -> Path | None:
    candidates = sorted(
        work_dir.glob("*/output_images"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def fill_missing_output_images(input_dir: Path, output_dir: Path | None) -> int:
    if output_dir is None:
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for input_path in input_dir.glob("*.png"):
        output_path = output_dir / input_path.name
        if not output_path.exists():
            shutil.copy2(input_path, output_path)
            copied += 1
    return copied


def main() -> None:
    args = parse_args()
    args.repo_root = clean_eval.as_abs(args.repo_root)
    args.data_root = clean_eval.as_abs(args.data_root)
    args.archive = clean_eval.as_abs(args.archive)
    args.config = clean_eval.as_abs(args.config)
    args.checkpoint = clean_eval.as_abs(args.checkpoint)
    args.work_dir = clean_eval.as_abs(args.work_dir)
    args.output_dir = clean_eval.as_abs(args.output_dir)
    args.metrics_txt = clean_eval.as_abs(args.metrics_txt)
    args.clean_metrics_txt = clean_eval.as_abs(args.clean_metrics_txt)

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    clean_eval.require_dir(args.repo_root, "mmdetection3d repo")
    clean_eval.require_file(args.config, "FCOS3D config")
    clean_eval.require_file(args.checkpoint, "FCOS3D checkpoint")
    clean_eval.prepend_pythonpath(args.repo_root)

    input_dir = args.output_dir / "input_images"
    input_dir.mkdir(parents=True, exist_ok=True)
    for image_path in input_dir.glob("*.png"):
        image_path.unlink()

    if not args.skip_prepare:
        clean_eval.import_runtime(args.repo_root)
        clean_eval.ensure_dataset_extracted(
            args.archive, args.data_root, args.version, args.force_extract
        )
        clean_eval.ensure_info_files(
            args.repo_root,
            args.data_root,
            args.version,
            args.extra_tag,
            args.max_sweeps,
            args.force_convert,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    metrics = run_attack_evaluation(args)
    output_images_dir = newest_output_images_dir(args.work_dir)
    filled_count = fill_missing_output_images(input_dir, output_images_dir)
    txt = format_attack_metrics_txt(
        metrics,
        args,
        output_images_dir if output_images_dir is not None else args.work_dir,
    )
    args.metrics_txt.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_txt.write_text(txt, encoding="utf-8")
    print(f"Metrics written to {args.metrics_txt}")
    print(f"Attacked input images: {input_dir}")
    if output_images_dir is not None:
        print(f"Visualized output images: {output_images_dir}")
        if filled_count:
            print(f"Filled empty-output images: {filled_count}")


if __name__ == "__main__":
    main()
