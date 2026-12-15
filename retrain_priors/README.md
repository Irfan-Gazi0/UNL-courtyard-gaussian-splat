# Retrain with geometry priors, sky model and Difix (2026-12-11)

This folder retrains the courtyard splat with depth and normal priors, a sky model, people masking and
Difix pseudo-views. It starts from `../clean_20261207-163024/step-000050000.ckpt/splat.ply` and the photos and
poses in `../Main Stuff/COLMAP_ALL/clean`. Nothing outside this folder was changed.

## Results

Files in `output/` (all in the same frame as the original splat):

| File | What it is |
|---|---|
| `splat_retrained.ply` | The retrained splat (1.88 M splats). No sky: in a plain viewer the sky is black. |
| `splat_retrained_with_sky.ply` | The same, plus the sky baked into a dome of flat splats 150 units out. |
| `splat_retrained_clean.ply` | Cleaned with `../clean_splat.py`, using the settings in `../difix_offpath/README.md` (90.5% kept, see `clean.log`). |
| `splat_retrained_clean_with_sky.ply` | Cleaned, plus the sky dome. Superseded by the final run on all photos (next section). |
| `sky_dome.ply` | The sky dome on its own (300 k splats). |
| `offpath_old_vs_new.jpg` | Off-path views: old splat on the left, retrained splat on the right. |
| `photos_old_gt_new.jpg` | Held-out photos: old splat, photo, retrained splat. |
| `metrics.json` | Held-out PSNR numbers. |

Held-out photos (every 8th photo, 203 photos; PSNR after a per-photo colour fit):

| Splat | All pixels | Non-sky pixels |
|---|---|---|
| Old splat | 21.95 | 21.75 |
| Retrained, with sky model | 21.16 | 21.11 |

- Off-path, the retrained splat is clearly cleaner in most test views. The haze in the overview views is
  mostly gone, the parked cars and the ground in front of the buildings are much less smeared, and floaters in
  front of hedges thin out.
- Some views are still bad, mainly where the camera sits inside vegetation. In one view the ground gets new
  streaks. Some sky splats near building edges also show artefacts.
- On the capture path, quality drops by about 0.6 dB, and the ground is a little softer. Part of this gap is
  not real. The old splat was probably trained on these held-out photos. The retrain never saw them: it holds
  out every 8th photo so that it can be measured.
- The depth error against the prior fell from 0.46 to about 0.2. This is the mean relative error of inverse
  depth. It means the geometry is much closer to real surfaces.

## Final run on all photos (2026-12-12)

`run_full.sh` is `run_all.sh` with `--holdout-every 0`, so it trains on all 1617 photos. Its Difix rounds are
new (`work/pseudo1_full`: 242 kept, `work/pseudo2_full`: 244 kept). Work files are in `work/run_full/` and
`work/compare_full/`, and the log is `work/run_full.log`. Results in `output/`:

- `splat_retrained_full.ply`: 1.88 M splats.
- `splat_retrained_full_clean.ply`: cleaned with the same settings (90.6% kept, see `clean_full.log`).
- `splat_retrained_full_with_sky.ply`: not cleaned, plus the sky dome. **Best one to look at.**
- `splat_retrained_full_clean_with_sky.ply`: cleaned, plus the sky dome. Cleaning also removed faint splats that
  filled the ground and the horizon. Away from the photo path, this leaves black patches on the ground and a grey
  band behind the buildings. The version that is not cleaned looked better in most off-path views, but some dark
  ground remains there too.
- `sky_dome_full.ply`, `metrics_full.json`, `offpath_old_vs_new_full.jpg`, `photos_old_gt_new_full.jpg`.

PSNR on the same 203 photos (every 8th). This run trained on them, like the old splat:

| Splat | All pixels | Non-sky pixels |
|---|---|---|
| Old splat | 21.95 | 21.75 |
| Retrained, holdout run | 21.16 | 21.11 |
| Retrained, all photos | 21.81 | 21.78 |

The capture-path gap is now about 0.1 dB on all pixels, and the new splat is level on non-sky pixels.
Off-path views stay much cleaner than the old splat. The held-out eval in `train.log` prints `nan`,
because there are no held-out photos.

## What was done

1. `scripts/prep_priors.py`: priors for every photo, written to `data/`.
   - Depth Anything V2 Large gives depth. Each map is fitted to the COLMAP points seen in that photo, so it is
     in scene units. Median error against those points: 2.8%. 1592 of 1617 maps fitted.
   - SegFormer-B5 (ADE20K) gives masks: sky, and people or other moving objects. Parked cars count as scene.
   - The photos are stored sideways, with no EXIF tag. Each one is turned upright, using its pose, before the
     models see it. On the sideways photos the depth error was about 8%.
2. `scripts/train.py`: the trainer (gsplat 1.6, MCMC). On top of the photo loss it adds:
   - the depth prior;
   - normal consistency: splat normals against normals from the rendered depth and from the prior depth;
   - a flatness term;
   - an equirectangular sky texture behind the splats. Sky pixels push alpha to 0, and only sky pixels train
     the texture.
   - people masked out of the loss;
   - a per-photo colour correction;
   - Difix pseudo-views.

   It trains in a normalised frame (the median camera distance is 1, as in gsplat) and writes PLYs in world
   units.
3. `run_all.sh`: the whole pipeline.
   - Start from the old splat. Train to step 15000.
   - Difix round 1: 288 off-path views from 16 positions. 242 are kept by the automatic LPIPS filter
     (`scripts/filter_pseudo.py`).
   - Train to step 22000.
   - Difix round 2: a new seed. 243 views kept.
   - Train to step 30000. Then run `scripts/compare.py`.

   Off-path camera positions are found from the old splat (`--layout`). The trainer runs at about 0.05 s per
   step; the whole pipeline takes about 40 minutes.

Training settings: `--sh-start 3 --lr-scale 0.5 --means-lr-scale 0.1`. The learning rates are lower than
gsplat's from-scratch rates, because the run starts from a trained splat.

## What did not work

- **Training from scratch.** Vanilla 3DGS gets only about PSNR 17 on this capture after 7000 steps, and gsplat's
  own `simple_trainer.py mcmc` gets the same. The near ground stays foggy. The original Windows trainer had
  PPISP, a bilateral grid and revised densification, which this machine does not have. So the retrain starts
  from the existing splat instead. Logs are in `work/ablations/`; the first run's folder (`work/failed_run1/`) was deleted on 2026-12-12.
- **First from-scratch run.** It trained in raw COLMAP units (scene radius 14.5). MCMC noise and the scale
  regulariser assume roughly unit scale, so the splats collapsed. This is fixed: the trainer now normalises.
- **gsplat's from-scratch learning rates on a trained splat.** They drop it from 21.6 to 17.7 PSNR within 1500
  steps.
- **Meshroom for depth.** It was not used. Importing 1617 COLMAP poses into it is fiddly, and multi-view stereo
  would take hours. The local COLMAP 3.7 has no CUDA, so it cannot run dense stereo either.

## Rerun

```bash
cd retrain_priors
./run_all.sh          # skips stages whose outputs exist; delete work/run to start over
```

`run_all.sh` sets `CUDA_HOME` to the gsplat conda env. Without that, gsplat rebuilds its CUDA code, which takes
about 23 minutes.

## Folder

- `venv/`: Python venv on top of the `gsplat` conda env, plus transformers 4.57, pillow, ninja, plyfile and
  scipy. The conda env was not changed.
- `hf_cache/`: the Depth Anything V2 Large and SegFormer-B5 weights. Difix uses `../difix_offpath/hf_cache`.
- `data/`: depth (`depth/`), masks (`masks/`), `depth_fit.json` and `plane.npy` (a copy from
  `../difix_offpath/work/`). The first, sideways priors (`*_sideways`) were deleted on 2026-12-12.
- `work/run/`: checkpoints at steps 15000, 22000 and 30000, which can be resumed with `--resume`, plus PLYs and
  sky textures.
- `work/pseudo1/`, `work/pseudo2/`: the Difix rounds. Each has `renders/`, `fixed/`, `compare/`,
  `filter.json` and `dropped.jpg`.

## Ideas for next steps

- Keep the old splat for views on the capture path, and use this one for free navigation.
- Strengthen the depth prior for the ground only, using the ground plane, where streaks remain.
