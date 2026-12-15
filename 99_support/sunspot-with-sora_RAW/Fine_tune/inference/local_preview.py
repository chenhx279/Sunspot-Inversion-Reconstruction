import argparse
import contextlib
import faulthandler
import json
import os
import sys
from pathlib import Path

faulthandler.enable()

# A parent process (e.g. a Jupyter kernel) may export an inline matplotlib
# backend that is unusable for a headless savefig script, so force Agg here.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGIN_ROOT = PROJECT_ROOT / "origin_opensora"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ORIGIN_ROOT))

from mmengine.config import Config

from opensora.registry import DATASETS, MODELS, SCHEDULERS, build_module


#: A pixel counts as a sunspot when it is this far below the quiet sun; the same
#: threshold ``SunspotsReconstruct`` uses (``sr_config.SPOT_THR``).
SPOT_THR = -0.60

#: Pixels of the disc rim to drop before counting spots: resampling 480 -> 240
#: leaves a 1-2 px ring that crosses ``SPOT_THR`` all the way round.
RIM_ERODE = 8


# ``ema.pt`` is a 4.5 GB fp32 checkpoint and ``load_checkpoint`` unpickles all of
# it into RAM before copying it into the parameters, so loading needs ~9 GB of
# committed memory at once -- more than a 16 GB laptop can spare next to a
# browser and VS Code.  Mapping the file keeps the weights in the file cache,
# where they can be evicted, and halves the peak.
if sys.platform == "win32":
    _torch_load = torch.load

    def _mmap_load(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and str(path).endswith(
            (".pt", ".pth")
        ):
            kwargs.setdefault("mmap", True)
        return _torch_load(path, *args, **kwargs)

    torch.load = _mmap_load


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a 15-sample solar reconstruction preview."
    )
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "ema.pt")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--vae-path", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "local_inference_15_samples.png",
    )
    parser.add_argument("--num-samples", type=int, default=15)
    parser.add_argument(
        "--sample-names",
        help="Comma-separated sequence names to render instead of even spacing.",
    )
    parser.add_argument(
        "--save-arrays",
        type=Path,
        help="Optional directory to dump ground-truth/prediction frames as .npz.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-sampling-steps", type=int, default=10)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    return parser.parse_args()


def resolve_dataset_root(dataset_root):
    candidates = [dataset_root] if dataset_root else [
        PROJECT_ROOT / "dataset_report_v2",
        PROJECT_ROOT.parent / "sunspot_Sora" / "sunspot-with-sora-reproduce" / "dataset_report_v2",
        PROJECT_ROOT.parent
        / "sunspot_Sora"
        / "transfer_unpacked"
        / "sunspot-with-sora-reproduce"
        / "dataset_report_v2",
    ]
    for candidate in candidates:
        if (
            candidate is not None
            and (candidate / "validation" / "brightness" / "L16-S8").is_dir()
            and (candidate / "validation" / "figure" / "360p" / "L16-S8").is_dir()
        ):
            return candidate
    raise FileNotFoundError(
        "Could not find validation data. Pass --dataset-root pointing to "
        "dataset_report_v2."
    )


def resolve_vae_path(vae_path):
    candidates = [vae_path] if vae_path else [
        PROJECT_ROOT / "saved-model" / "OpenSora-VAE-v1.3",
        PROJECT_ROOT.parent / "sunspot_Sora" / "saved-model" / "OpenSora-VAE-v1.3",
    ]
    for candidate in candidates:
        if candidate is not None and (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find OpenSora-VAE-v1.3 locally. Pass --vae-path pointing "
        "to its directory."
    )


def to_display_image(frame):
    return (
        frame.detach()
        .float()
        .clamp(-1, 1)
        .add(1)
        .div(2)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )


@contextlib.contextmanager
def mmap_checkpoint_loads():
    """Map the checkpoint instead of reading it into RAM.

    ema.pt is 4.5 GB and ``opensora.utils.ckpt_utils.load_checkpoint`` hardcodes
    ``torch.load(path, map_location=device)``, so on a machine where the model
    and the checkpoint do not both fit in RAM the build dies inside the loader
    (an access violation on Windows, not a Python MemoryError).  Mapping the
    file lets ``load_state_dict`` copy it into the module page by page.
    """
    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("mmap", True)
        return original(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


def frame_metrics(target, reconstruction):
    """MAE/PSNR/Pearson r between two frames in the VAE's [-1, 1] range."""
    target = target.detach().float().reshape(-1)
    reconstruction = reconstruction.detach().float().reshape(-1)
    mse = torch.mean((target - reconstruction) ** 2)
    mae = torch.mean(torch.abs(target - reconstruction)).item()
    if mse.item() <= 0:
        psnr = float("inf")
    else:
        psnr = (10.0 * torch.log10(torch.tensor(2.0**2) / mse)).item()
    centered_target = target - target.mean()
    centered_reconstruction = reconstruction - reconstruction.mean()
    denominator = centered_target.norm() * centered_reconstruction.norm()
    if denominator.item() <= 0:
        correlation = 0.0
    else:
        correlation = (centered_target @ centered_reconstruction / denominator).item()
    return mae, psnr, correlation


def pick_display_frame(n_common, gt_frames):
    """Frame with the most sunspot pixels, as ``SunspotsReconstruct`` picks it.

    ``viz_30`` labels the displayed frame ``fNN``, marks it with a dashed line on
    the light curve and uses it for the observation/reconstruction panels, taking
    ``argmax`` over the per-frame rim-free spot count.  The count is taken over
    the rim-free disc only: the limb ring darkens in every frame, so a raw
    threshold count is dominated by the ring rather than by actual spots.

    ``n_common`` bounds the search to frames the model also produced (the VAE
    decodes 16 input frames into 13), so ground truth and prediction can always
    be shown at the same index.
    """
    from scipy import ndimage

    frames = np.asarray(gt_frames, dtype=np.float32)
    disc = frames.max(axis=0) > -0.9
    inner = ndimage.binary_erosion(disc, iterations=RIM_ERODE)
    counts = np.array(
        [int(((frames[i] <= SPOT_THR) & inner).sum()) for i in range(n_common)]
    )
    return int(np.argmax(counts)), counts


def main():
    args = parse_args()
    if args.num_samples < 1:
        raise ValueError("--num-samples must be positive.")
    if args.num_sampling_steps < 1:
        raise ValueError("--num-sampling-steps must be positive.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(args.checkpoint))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this model locally.")

    dataset_root = resolve_dataset_root(args.dataset_root)
    vae_path = resolve_vae_path(args.vae_path)
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    config_path = PROJECT_ROOT / "Fine_tune" / "configs" / "train" / "fine_tune_stage3.py"
    cfg = Config.fromfile(str(config_path))
    cfg.model.from_pretrained = str(args.checkpoint.resolve())
    # Sunspot_STDiT3-XL/2 only calls load_checkpoint when training is False; with the
    # training-config default (True) and no freeze/init flags it silently returns a
    # randomly initialised model.
    cfg.model.training = False
    # The checkpoint carries a 256-d Fourier caption projection
    # (y_embedder.y_embedding is [64, 256]) while fine_tune_stage3.py was later
    # bumped to 1024, so match the weights that were actually trained.
    cfg.text_encoder.mapping_size = 256
    cfg.vae.from_pretrained = str(vae_path.resolve())
    cfg.vae.force_huggingface = True
    cfg.vae.micro_frame_size = None
    cfg.vae.temporal_overlap = False
    cfg.scheduler.num_sampling_steps = args.num_sampling_steps
    cfg.scheduler.cfg_scale = args.cfg_scale

    text_encoder = build_module(cfg.text_encoder, MODELS, device=str(device))
    vae = build_module(cfg.vae, MODELS).to(device, dtype).eval()
    image_size = (240, 240)
    num_frames = 16
    latent_size = tuple(vae.get_latent_size((num_frames, *image_size)))
    if not latent_size or any(size < 1 for size in latent_size):
        raise RuntimeError("Invalid VAE latent size: {}".format(latent_size))

    with mmap_checkpoint_loads():
        model = build_module(
            cfg.model,
            MODELS,
            input_size=latent_size,
            in_channels=vae.out_channels,
            caption_channels=text_encoder.output_dim,
            model_max_length=text_encoder.model_max_length,
            enable_sequence_parallelism=False,
        ).to(device, dtype).eval()
    text_encoder.y_embedder = model.y_embedder
    scheduler = build_module(cfg.scheduler, SCHEDULERS)

    # The custom __init__ zero-initialises the temporal blocks, so an all-zero
    # projection here means load_checkpoint never ran and the weights are random.
    if not model.temporal_blocks[0].attn.proj.weight.abs().any():
        raise RuntimeError(
            "Checkpoint was not applied to the model (temporal blocks are still "
            "zero-initialised). Check cfg.model.training is False and that "
            "{} exists.".format(args.checkpoint)
        )

    dataset_config = dict(
        type="SunObservationDataset",
        transform_name="center",
        time_series_dir=str(
            dataset_root / "validation" / "figure" / "360p" / "L16-S8"
        ),
        brightness_dir=str(
            dataset_root / "validation" / "brightness" / "L16-S8"
        ),
        num_frames=num_frames,
        image_size=image_size,
    )
    dataset = build_module(dataset_config, DATASETS)
    dataset.sequence_dirs.sort()
    if args.sample_names:
        available = {name: index for index, name in enumerate(dataset.sequence_dirs)}
        selected = [name.strip() for name in args.sample_names.split(",") if name.strip()]
        missing = [name for name in selected if name not in available]
        if missing:
            raise ValueError("Unknown sequence(s): {}".format(", ".join(missing)))
        sample_indices = [available[name] for name in selected]
        args.num_samples = len(sample_indices)
    else:
        if len(dataset) < args.num_samples:
            raise ValueError(
                "Requested {} samples, but validation data contains only {}.".format(
                    args.num_samples, len(dataset)
                )
            )
        sample_indices = np.linspace(
            0, len(dataset) - 1, num=args.num_samples, dtype=int
        ).tolist()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        args.num_samples,
        3,
        figsize=(13, 2.8 * args.num_samples),
        squeeze=False,
        gridspec_kw={"width_ratios": [1, 1, 1.35]},
    )
    column_titles = ("Original observation", "Model reconstruction", "Brightness window")
    metrics = []

    with torch.inference_mode():
        for row, sample_index in enumerate(sample_indices):
            sample = dataset[sample_index]
            sequence_name = dataset.sequence_dirs[sample_index]
            ground_truth = sample["video"].unsqueeze(0).to(device, dtype)
            brightness = np.asarray(sample["text"], dtype=np.float32).reshape(-1)
            if brightness.size != num_frames:
                raise ValueError(
                    "{} has {} brightness values; expected {}.".format(
                        sequence_name, brightness.size, num_frames
                    )
                )

            torch.manual_seed(args.seed + sample_index)
            torch.cuda.manual_seed_all(args.seed + sample_index)
            z = torch.randn(
                (1, vae.out_channels, *latent_size),
                device=device,
                dtype=dtype,
            )
            model_kwargs = {
                "height": torch.tensor([image_size[0]], device=device),
                "width": torch.tensor([image_size[1]], device=device),
                "num_frames": torch.tensor([num_frames], device=device),
                "fps": torch.tensor([8], device=device),
            }
            latent = scheduler.sample(
                model,
                text_encoder,
                z=z,
                prompts=[brightness.tolist()],
                device=device,
                additional_args=model_kwargs,
                progress=True,
            )
            prediction = vae.decode(latent.to(dtype))
            # The VAE maps 16 input frames onto 13 decoded ones (4k+1 temporal
            # upsampling), and decode frame j reproduces input frame j, so the
            # displayed frame has to be one the model actually produced.
            gt_frames = ground_truth[0, 0].float().cpu().numpy()
            pred_frames = prediction[0, 0].float().cpu().numpy()
            n_common = min(gt_frames.shape[0], pred_frames.shape[0])
            frame_index, spot_counts = pick_display_frame(n_common, gt_frames)
            target_frame = ground_truth[0, :, frame_index]
            predicted_frame = prediction[0, :, frame_index]
            mae, psnr, correlation = frame_metrics(target_frame, predicted_frame)
            if args.save_arrays is not None:
                # Only the displayed frame is kept: all 16 frames of 30 windows
                # would be ~450 MB of arrays nobody plots.
                args.save_arrays.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    args.save_arrays / "{}.npz".format(sequence_name),
                    ground_truth=target_frame.float().cpu().numpy(),
                    prediction=predicted_frame.float().cpu().numpy(),
                    brightness=brightness,
                    frame_index=np.int64(frame_index),
                    spot_counts=spot_counts.astype(np.int64),
                )
            metrics.append(
                {
                    "sequence": sequence_name,
                    "frame_index": int(frame_index),
                    "gt_spot_px": int(spot_counts[frame_index]),
                    "mae": mae,
                    "psnr_db": psnr,
                    "pearson_r": correlation,
                }
            )

            axes[row, 0].imshow(to_display_image(ground_truth[0, :, frame_index]))
            axes[row, 1].imshow(to_display_image(prediction[0, :, frame_index]))
            axes[row, 1].text(
                0.5,
                -0.04,
                "MAE {:.3f} | PSNR {:.1f} dB | r {:.2f}".format(mae, psnr, correlation),
                transform=axes[row, 1].transAxes,
                ha="center",
                va="top",
                fontsize=7,
            )
            axes[row, 0].set_ylabel(
                "{}\nf{:02d}".format(sequence_name, frame_index),
                rotation=0,
                labelpad=62,
                va="center",
                fontsize=8,
            )
            axes[row, 2].plot(np.arange(brightness.size), brightness, marker="o", linewidth=1)
            axes[row, 2].axvline(
                frame_index, color="0.30", linewidth=0.9, linestyle="--"
            )
            axes[row, 2].set_xlim(0, brightness.size - 1)
            axes[row, 2].set_xticks([0, 4, 8, 12, 15])
            axes[row, 2].grid(alpha=0.25)
            axes[row, 2].set_ylabel("Brightness")

            for col in range(3):
                axes[row, col].set_title(column_titles[col] if row == 0 else "")
                if col < 2:
                    axes[row, col].set_axis_off()

            print(
                "Generated {}/{}: {} (f{:02d}, {} GT spot px, MAE {:.4f}, "
                "PSNR {:.2f} dB, r {:.3f})".format(
                    row + 1,
                    args.num_samples,
                    sequence_name,
                    frame_index,
                    int(spot_counts[frame_index]),
                    mae,
                    psnr,
                    correlation,
                )
            )

    fig.suptitle(
        "Solar reconstruction preview — {} evenly spaced validation samples".format(
            args.num_samples
        ),
        y=1,
        fontsize=14,
    )
    fig.tight_layout(rect=(0.07, 0, 1, 0.99))
    fig.savefig(args.output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "num_sampling_steps": args.num_sampling_steps,
        "cfg_scale": args.cfg_scale,
        "mean_mae": float(np.mean([entry["mae"] for entry in metrics])),
        "mean_psnr_db": float(np.mean([entry["psnr_db"] for entry in metrics])),
        "mean_pearson_r": float(np.mean([entry["pearson_r"] for entry in metrics])),
        "samples": metrics,
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "Mean over {} samples: MAE {:.4f}, PSNR {:.2f} dB, Pearson r {:.3f}".format(
            len(metrics),
            summary["mean_mae"],
            summary["mean_psnr_db"],
            summary["mean_pearson_r"],
        )
    )
    print("Saved preview to {}".format(args.output.resolve()))
    print("Saved metrics to {}".format(summary_path.resolve()))


if __name__ == "__main__":
    main()
