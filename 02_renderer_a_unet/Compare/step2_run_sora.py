# -*- coding: utf-8 -*-
"""Step 2: run the sunspot_Sora (STDiT3-XL/2 + Fourier encoder) on the 15 windows.

Why this drives ``transfer_unpacked/local_inference.py`` instead of
``Fine_tune/inference/inference.py``
--------------------------------------------------------------------------
The authoritative sampler for this machine is the one documented in
``transfer_unpacked/LOCAL_INFERENCE.md``: it is the only path that uses the
training VAE configuration (``micro_frame_size=17`` + tiled conv3d, so 16 pixel
frames compress to latent ``T=4``), ``cfg_scale=1.0`` and a per-window seed
average.  ``Fine_tune/configs/train/inference.py`` as shipped still points at a
different VAE and the default ``cfg_scale`` of the scheduler, both of which
change the output materially (``LOCAL_INFERENCE.md`` §3.4, §5).

This script reuses ``local_inference``'s builders and ``sample_window``
**unmodified** and only replaces the input/output plumbing:

* one model load for all 15 windows instead of 15 processes (each reload costs
  about a minute);
* the raw ``(3, T, H, W)`` prediction is written as float16 ``pred`` in
  ``work/sora_pred/<stem>.npz``, because the figure needs a clean 240x240 frame
  per window, not the two-panel ``*_gt_vs_pred.png`` composite;
* finished windows are skipped on re-run, so an interrupted batch resumes.

Outputs
-------
``work/sora_pred/<stem>.npz``  ``pred`` -> (T, 240, 240) float16, ``curve``
``work/sora_pred/run.json``    settings actually used + per-window stats
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import compare_common as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _load_local_inference():
    """Import the authoritative sampler from the unpacked transfer tree."""
    if C.SORA_LOCAL not in sys.path:
        sys.path.insert(0, C.SORA_LOCAL)
    import local_inference as LI                      # noqa: E402
    return LI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-steps", type=int, default=50, help="DDIM steps (default 50)")
    ap.add_argument("--cfg-scale", type=float, default=1.0,
                    help="keep at 1.0; 4.0 costs ~2.3 dB (LOCAL_INFERENCE.md 3.4)")
    ap.add_argument("--seed", type=int, default=0, help="base seed")
    ap.add_argument("--seed-avg", type=int, default=4,
                    help="independent noise draws averaged per window (default 4)")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--only", default="",
                    help="comma separated window stems, for a quick probe")
    ap.add_argument("--force", action="store_true",
                    help="re-sample windows whose npz already exists")
    args = ap.parse_args(argv)

    C.ensure_dirs()
    if args.device != "auto":
        # sample_window() hard-binds tensors to whatever build_everything chose,
        # so a --device flag here would only pretend to work.
        raise SystemExit("--device is not configurable; the sampler selects cuda "
                         "itself (see transfer_unpacked/local_inference.py)")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: 15 windows on CPU would take hours. "
                         "Re-run on the machine with the RTX 4060.")
    with open(os.path.join(C.IN_DIR, "index.json"), "r", encoding="utf-8") as fh:
        index = json.load(fh)["rows"]
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        index = [e for e in index if e["window"] in want]
        if not index:
            raise SystemExit(f"--only matched none of the 15 windows: {sorted(want)}")

    for path, what in ((C.SORA_CKPT, "checkpoint"), (C.SORA_CFG, "config"),
                       (C.SORA_VAE, "VAE"), (C.SORA_SPOT_CSV, "spot csv")):
        if not os.path.exists(path):
            raise SystemExit(f"sora {what} not found: {path}")

    LI = _load_local_inference()
    LI.bootstrap_env()
    # The transfer tree ships its own dataset copy; make sure the env points at
    # it rather than at whatever a previous shell exported.
    os.environ.setdefault("SUNSPOT_DATA_ROOT", C.SORA_DATA)
    os.environ.setdefault("SUNSPOT_SPOT_CSV", C.SORA_SPOT_CSV)
    os.environ.setdefault("SUNSPOT_VAE_CKPT", C.SORA_VAE)

    todo = [e for e in index
            if args.force or not os.path.exists(
                os.path.join(C.SORA_OUT, e["window"] + ".npz"))]
    print(f"windows: {len(index)} total, {len(todo)} to sample")
    if not todo:
        print("nothing to do; every window already has a prediction")
        return 0

    t0 = time.time()
    (cfg, device, dtype, text_encoder, vae, model, scheduler,
     num_frames, latent_t, decoded_frames) = LI.build_everything(
        C.SORA_CFG, C.SORA_CKPT, args.cfg_scale, args.num_steps)
    print(f"[build] {time.time() - t0:.0f}s  device {device}  dtype {dtype}  "
          f"latent T={latent_t}  decodes to {decoded_frames} of {num_frames} frames")
    if num_frames != C.SORA_NUM_FRAMES:
        raise SystemExit(f"{C.SORA_CFG} has num_frames={num_frames}, but the "
                         f"prompts hold {C.SORA_NUM_FRAMES} values per window")

    from opensora.datasets.spot_condition import SpotTokenTable
    spot_table = SpotTokenTable(os.environ["SUNSPOT_SPOT_CSV"])
    print(f"[cond] spot table: {len(spot_table)} frames, "
          f"{spot_table.token_dim} tokens/frame")

    # Exact latent shape for this resolution, measured instead of assumed.
    import torch
    with torch.no_grad():
        probe = torch.zeros(1, 3, num_frames, C.RES, C.RES,
                            device=device, dtype=dtype)
        z_probe = vae.encode(probe)
    latent_shape = tuple(z_probe.shape[1:])
    del probe, z_probe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[build] latent {latent_shape}")

    model_args = dict(
        fps=torch.tensor([8.0], device=device),
        height=torch.tensor([C.RES], device=device),
        width=torch.tensor([C.RES], device=device),
        num_frames=torch.tensor([num_frames], device=device),
    )

    done, failed = [], []
    for n, e in enumerate(todo):
        stem = e["window"]
        npz = os.path.join(C.IN_DIR, stem + ".npz")
        if not os.path.exists(npz):
            raise SystemExit(f"prompt missing: {npz} (run step1 first)")
        with np.load(npz) as z:
            curve = np.asarray(z["data"], dtype=np.float32).reshape(-1)

        ts = time.time()
        cond = LI.build_condition(curve, spot_table, e["start_ts"], num_frames)
        if cond.size != num_frames * (1 + spot_table.token_dim):
            raise SystemExit(f"{stem}: condition {cond.size} values, expected "
                             f"{num_frames * (1 + spot_table.token_dim)}")
        placeholder = torch.zeros(1, *latent_shape, device=device, dtype=dtype)
        seed = args.seed + 997 * e["row"]
        pred = LI.sample_window(model, text_encoder, vae, scheduler, cond,
                                placeholder, device, dtype, num_frames,
                                seed, args.seed_avg, model_args)
        pred_np = pred[0].float().cpu().numpy()          # (3, T, H, W)
        del pred, placeholder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        frames = pred_np.mean(0).astype(np.float16)      # (T, H, W), RGB-averaged
        np.savez_compressed(os.path.join(C.SORA_OUT, stem + ".npz"),
                            pred=frames, curve=curve,
                            start_ts=np.array(e["start_ts"]),
                            seed=np.array(seed),
                            num_steps=np.array(args.num_steps),
                            cfg_scale=np.array(args.cfg_scale),
                            seed_avg=np.array(args.seed_avg))
        stats = dict(frames=int(frames.shape[0]),
                     min=float(frames.min()), max=float(frames.max()),
                     mean=float(frames.mean()))
        print(f"[{n + 1}/{len(todo)}] {stem}  f{frames.shape[0]}  "
              f"range {stats['min']:+.3f}..{stats['max']:+.3f}  "
              f"{time.time() - ts:.0f}s", flush=True)
        done.append(dict(window=stem, row=e["row"], seed=seed, **stats))

    run = dict(
        mode="sunspot_Sora STDiT3-XL/2 (Fourier condition)",
        checkpoint=C.SORA_CKPT, config=C.SORA_CFG, vae=C.SORA_VAE,
        cfg_scale=args.cfg_scale, num_steps=args.num_steps,
        seed=args.seed, seed_avg=args.seed_avg,
        latent_frames=latent_t, decoded_frames=decoded_frames,
        num_frames=num_frames, windows=done, failed=failed,
        elapsed_s=None,
    )
    path = os.path.join(C.SORA_OUT, "run.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(run, fh, indent=2, ensure_ascii=False)
    print(f"\n{len(done)} windows sampled in {time.time() - t0:.0f}s")
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
