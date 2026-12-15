# -*- coding: utf-8 -*-
"""Command line entry point.

    python -m SunspotsReconstruct [input] [options]

Inputs (exactly one)
--------------------
``--npz PATH``            a window npz (``data`` key), e.g. from
                          ``dataset_report_v2/*/brightness/L16-S8/``
``--dataset NAME``        ``report_v2`` or ``sora_export``; combined with
                          ``--split`` and ``--window`` to pick a window by index
                          or by stem
``--json PATH``           ``{"z"|"brightness"|"values": [...], "timestamps"|"start": ...}``
``--csv PATH``            ``timestamp,value`` rows, or a single column of values
``--values "a,b,c"``      ad-hoc numbers; needs ``--unit z|brightness|deficit``

Batch: add ``--batch`` to a ``--dataset`` selection, optionally with ``--limit``.
"""
from __future__ import annotations

import argparse
import os
import sys

from . import sr_config, sr_paths


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m SunspotsReconstruct_DDPM",
        description="Light curve window -> sunspot parameters -> reconstructed "
                    "disk (pixel-space DDPM renderer).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)

    src = p.add_argument_group("input (choose one)")
    src.add_argument("--npz", default="", help="window npz with a 'data' key")
    src.add_argument("--json", default="", help="window JSON")
    src.add_argument("--csv", default="", help="window CSV")
    src.add_argument("--values", default="", help="comma separated numbers")
    src.add_argument("--unit", default="z", choices=("z", "brightness", "deficit"),
                     help="unit of --values (default: z)")
    src.add_argument("--start", default="20240711_120000",
                     help="start timestamp for --values / --json without timestamps")
    src.add_argument("--step-hours", type=float,
                     default=12.0,
                     help="sample spacing when timestamps must be synthesised "
                          "(default 12, the L16-S8 cadence)")
    src.add_argument("--dataset", default="",
                     help="preset name (report_v2 / sora_export) to select a "
                          "window from")
    src.add_argument("--split", default="validation",
                     choices=("training", "validation"))
    src.add_argument("--window", default="", help="index or stem inside the split")
    src.add_argument("--preset", default="",
                     help="override the format preset (report_v2 / sora_export)")

    mod = p.add_argument_group("models")
    mod.add_argument("--profile", default=sr_config.PINN_PROFILE,
                     choices=("d1", "d2p", "d2"),
                     help="PINN profile; d1 is the calibrated physical one")
    mod.add_argument("--n-max", type=int, default=sr_config.PINN_N_MAX)
    mod.add_argument("--refine-epochs", type=int,
                     default=sr_config.PINN_REFINE_EPOCHS)
    mod.add_argument("--mu-min", type=float, default=sr_config.PINN_MU_MIN)
    mod.add_argument("--snr-min", type=float, default=sr_config.PINN_SNR_MIN)
    mod.add_argument("--pinn-ckpt", default="", help="amortized prior checkpoint")
    mod.add_argument("--ddpm-ckpt", default="",
                     help="pixel DDPM checkpoint (default: DDPM/evaluation/out/"
                          "ddpm.pt)")
    mod.add_argument("--ddpm-steps", type=int, default=sr_config.RENDER_STEPS,
                     help="DDIM sampling steps (default %(default)s)")
    mod.add_argument("--seed", type=int, default=sr_config.RENDER_SEED,
                     help="sampler seed; the DDIM sampler is deterministic "
                          "(default %(default)s)")
    mod.add_argument("--mask-scale", type=float,
                     default=sr_config.RENDER_MASK_SCALE,
                     help="spot_raster area_scale; 1.0 is what the DDPM was "
                          "trained on (default %(default)s)")
    mod.add_argument("--seed-avg", type=int,
                     default=sr_config.RENDER_SEED_AVG,
                     help="average this many deterministic DDIM draws (seeds "
                          "seed..seed+N-1); 1 is one sample, >1 is the "
                          "conditional mean and paints less spot area "
                          "(default %(default)s)")
    mod.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))

    out = p.add_argument_group("output")
    out.add_argument("--out", default="", help="output folder (or batch root)")
    out.add_argument("--no-gt", action="store_true",
                     help="do not look for ground-truth frames")
    out.add_argument("--no-save", action="store_true",
                     help="print only, write nothing")
    out.add_argument("--n-frames", type=int, default=4,
                     help="frames shown in the panel (default 4)")
    out.add_argument("--save-frames", action="store_true",
                     help="also write one PNG per reconstructed frame")
    out.add_argument("--json-out", default="",
                     help="write the result JSON here as well")

    bat = p.add_argument_group("batch")
    bat.add_argument("--batch", action="store_true",
                     help="run every window of the split (or --limit of them)")
    bat.add_argument("--offset", type=int, default=0, help="first window index")
    bat.add_argument("--limit", type=int, default=0, help="0 = all")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    sr_paths.setup()

    from . import sr_pipeline, sr_report, sr_window

    # --------------------------------------------------------------- inputs
    if args.dataset:
        preset = args.preset or args.dataset
        root = sr_config.resolve_data_root(preset)
        stems = sr_window.list_windows(root, args.split, preset)
        if not stems:
            raise SystemExit(
                f"no windows in {root}/{args.split} and no DDPM cache for "
                f"split {args.split!r}")
        if args.batch:
            picked = stems[args.offset:]
            if args.limit:
                picked = picked[:args.limit]
            windows = [sr_window.from_dataset(root, args.split, s, preset=preset)
                       for s in picked]
        else:
            if not args.window:
                raise SystemExit("--dataset needs --window (or --batch)")
            stem = sr_window.resolve_stem(root, args.split, args.window, preset)
            windows = [sr_window.from_dataset(root, args.split, stem,
                                              preset=preset)]
    elif args.npz:
        windows = [sr_window.from_npz(args.npz, preset=args.preset or None,
                                      step_hours=args.step_hours)]
    elif args.json:
        windows = [sr_window.from_json(args.json, preset=args.preset or None,
                                       step_hours=args.step_hours)]
    elif args.csv:
        windows = [sr_window.from_csv(args.csv, preset=args.preset or None,
                                      step_hours=args.step_hours)]
    elif args.values:
        vals = [v for v in args.values.replace(" ", "").split(",") if v]
        windows = [sr_window.from_values(
            vals, unit=args.unit, start=args.start,
            preset=args.preset or sr_config.DEFAULT_PRESET,
            step_hours=args.step_hours)]
    else:
        build_parser().print_help()
        return 2

    # ---------------------------------------------------------------- model
    rec = sr_pipeline.LightCurveReconstructor(
        pinn_profile=args.profile, n_max=args.n_max,
        refine_epochs=args.refine_epochs, device=args.device,
        render_ckpt=args.ddpm_ckpt or None, pinn_ckpt=args.pinn_ckpt or None,
        mu_min=args.mu_min, snr_min=args.snr_min,
        mask_scale=args.mask_scale, ddim_steps=args.ddpm_steps,
        seed=args.seed, seed_avg=args.seed_avg)

    # ---------------------------------------------------------------- batch
    if args.batch:
        out_root = args.out or sr_config.OUT_DIR
        results = rec.run_batch(windows, out_root=out_root,
                                with_gt=not args.no_gt,
                                save=not args.no_save)
        stats = sr_pipeline.summarise_batch(results)
        print()
        print("=" * 78)
        print(f"batch: {stats['n_windows']} windows  "
              f"({stats['n_with_gt']} scored against ground truth)")
        print(f"  IoU        mean {_f(stats['iou_mean'], '.3f')}  "
              f"median {_f(stats['iou_median'], '.3f')}")
        print(f"  contrast   mean {_f(stats['contrast_mean'], '+.3f')}  "
              f"(upstream frame_metrics, limb-inclusive)")
        print(f"  disc PSNR  mean {_f(stats['psnr_mean'], '.2f')} dB")
        print(f"  flux R^2   mean {_f(stats['flux_r2_mean'], '.3f')}")
        print(f"  N counts   {stats['n_counts']}")
        print(f"  empty mask {stats['empty_mask_windows']} windows")
        print("  flags:")
        for code, n in stats["flags"].items():
            print(f"    {code:<32} {n}")
        print("=" * 78)
        if not args.no_save:
            sr_report.write_json(os.path.join(out_root, "batch_summary.json"),
                                 stats)
            print(f"-> {os.path.join(out_root, 'batch_summary.json')}")
        return 0

    # -------------------------------------------------------------- single
    out_dir = args.out or None
    result = rec.run(windows[0], out_dir=out_dir, save=not args.no_save,
                     with_gt=not args.no_gt, n_frames=args.n_frames,
                     save_frames=args.save_frames)
    print()
    print(result.summary())

    if args.json_out:
        sr_report.write_json(args.json_out, result.to_dict())
        print(f"\n-> {args.json_out}")
    if result.artifacts:
        print("\nartifacts")
        for k, v in result.artifacts.items():
            print(f"  {k:<8} {v}")
    return 0


def _f(v, spec):
    return "n/a" if v is None else format(float(v), spec)


if __name__ == "__main__":
    sys.exit(main())
