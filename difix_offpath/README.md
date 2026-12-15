# Difix test on off-path views

This folder tests NVIDIA Difix3D+ (single-step diffusion artifact removal) on renders of the splat in
`../clean_20261207-163024/step-000050000.ckpt/splat.ply`, taken from viewpoints away from the capture path.
Nothing outside this folder was changed.

## Contents

- `venv/`: Python venv built on the `gsplat` conda env (`--system-site-packages`), plus diffusers 0.25.1,
  transformers 4.38.0, peft 0.9.0 and plyfile. The `gsplat` env itself was not modified.
- `Difix3D/`: clone of https://github.com/nv-tlabs/Difix3D (commit c76edc5).
- `hf_cache/`: the `nvidia/difix` model weights (5.2 GB). Check the model's license on Hugging Face before any
  commercial use.
- `scripts/splat_io.py`: reads a 3DGS PLY (read-only).
- `scripts/analyze_scene.py`: finds the ground plane and up direction from the splats.
- `scripts/render_offpath.py`: places cameras over open floor, away from walls, at three heights
  (0.6, 1.5 and 2.5 scene units above the floor) and six directions each, and renders them with gsplat.
  The COLMAP poses are not on this machine, so the camera positions come from the splats themselves.
- `scripts/run_difix.py`: runs Difix on each render.
- `work/renders/`: 180 renders and `cameras.json` (world-to-camera matrices in the OpenCV convention, plus intrinsics).
- `work/difix/fixed/`: Difix output. `work/difix/compare/`: render on the left, Difix on the right.

## Rerun

```bash
cd difix_offpath
E=~/miniforge3/envs/gsplat
export PATH=$E/bin:$PATH CUDA_HOME=$E HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1
venv/bin/python scripts/analyze_scene.py SPLAT.ply work/plane.npy
venv/bin/python scripts/render_offpath.py SPLAT.ply work/plane.npy work/renders
venv/bin/python scripts/run_difix.py work/renders work/difix
```

`CUDA_HOME` must point at the conda env, or gsplat recompiles its CUDA code (about 25 minutes).

## Findings

- Floaters, streaks and smeared ground disappear in most views, and the sky and distant buildings get sharper.
- Where the camera sits inside a cloud of floaters (for example the `p03_*` views), Difix turns the needles into
  sharp "scaffolding". Such views must be filtered out before they are used for training.
- Difix fixes each image on its own, so fine detail can differ slightly between neighbouring views. When the
  splat is fine-tuned on many views, that detail averages out.

## Fine-tuning the splat on the fixed views

Inputs: the photos and poses in `../Main Stuff/COLMAP_ALL/clean` (`images/`, `sparse/0/` in COLMAP text format).
This is the scene the splat was trained on. Its frame matches the splat frame exactly (`scene_transform.json` is
the identity), and its photos are already undistorted (PINHOLE). Do not apply EXIF rotation to the photos: the
intrinsics match the stored pixel layout.

- `scripts/colmap_text.py`: reads `cameras.txt` and `images.txt`.
- `scripts/finetune.py`: fine-tunes the splat (no densification). Each step uses a Difix view (probability 0.3,
  loss weight 0.5) or a real photo (L1 + SSIM). Each photo gets its own learnable 3x4 colour correction, because
  the original training used per-photo exposure and colour models (PPISP + bilateral grid) that the PLY does not
  store. Every 8th photo and every 10th kept Difix view are held out. The script reports PSNR before and after,
  writes comparison sheets, prunes splats with opacity below 0.005 and saves `splat_finetuned.ply`.

Bad Difix views must be excluded by name. They were picked by eye from the contact sheet: `p03_*_y0/y1/y5`
(scaffolding and floater smear) and `p04_*_y5` (glass shards). A depth-based filter is also built in
(`--max-near-frac`), but on this scene it dropped nothing: the floater clouds sit about 2.7 units away, not
right at the camera.

```bash
cd difix_offpath
E=~/miniforge3/envs/gsplat
export PATH=$E/bin:$PATH CUDA_HOME=$E
venv/bin/python scripts/finetune.py ../clean_20261207-163024/step-000050000.ckpt/splat.ply \
    "../Main Stuff/COLMAP_ALL/clean" work/finetune --steps 10000 \
    --exclude 'p03_*_y0.png' 'p03_*_y1.png' 'p03_*_y5.png' 'p04_*_y5.png'
```

Outputs in `work/finetune/`: `splat_finetuned.ply`, `report.json` (metrics, learning rates), `train.log`,
`difix_filter.json`, `difix_dropped.jpg`, `compare_offpath.jpg` (before | Difix target | after, held-out
off-path views) and `compare_photos.jpg` (before | photo | after, held-out photos).

Speed: about 0.045 s per step on the RTX 4090 Laptop, so 10000 steps take about 8 minutes.

For a further round, render new off-path views from `splat_finetuned.ply`, run Difix on them, and fine-tune
again from the new PLY.

### Results (10000 steps, on 2026-12-11)

| Run | Held-out photos PSNR (after colour fit) | Held-out Difix views PSNR | Splats pruned |
|---|---|---|---|
| Input splat | 21.95 | 24.26 | - |
| `work/finetune` (default settings) | 21.90 | 25.17 | 5,911 |
| Strong settings (`--difix-prob 0.5 --difix-weight 1.0 --lr-scale 2`, output deleted) | 21.60 | 25.10 | 14,386 |

The default run is the better one: off-path views gain 0.9 dB, and on-path quality stays the same. By eye the
off-path improvement is modest: some floaters and smears thin out, but most remain. One round of 151 views from
10 positions is not enough to remove them. More off-path positions and a second render, Difix and fine-tune
round should help more than stronger settings.

### Round 2 (2026-12-11)

`work/round2/`: 288 new off-path views (16 positions, `--seed 1`) were rendered from the round-1 PLY and run
through Difix. 12 bad views were excluded by eye (`p05_*_y0/y1`, `p01_*_y4`, `p01_h2.5_y3`, `p07_h2.5_y2`,
`p14_h2.5_y2`). The round-1 PLY was then fine-tuned for 10000 steps with default settings. Scripts:
`work/round2/run.sh` (render + Difix) and `work/round2/finetune.sh`. Output: `work/round2/finetune/splat_finetuned.ply`.

| Splat | Held-out photos | Round-2 held-out Difix views | Round-1 held-out Difix views |
|---|---|---|---|
| Input | 21.95 | - | 24.26 |
| Round 1 | 21.90 | 25.67 | 25.17 |
| Round 2 | 21.82 | 26.15 | 24.74 |

Round 2 helps on its own new views (+0.5 dB), but scores lower than round 1 on round 1's views. Difix gives
slightly different detail each time, so each round partly fits its own targets. By eye the off-path gain is
small: cars and ground streaks stay smeared. The fine-tuning approach is near its limit here. Bigger gains need
a stronger method, such as retraining the splat from scratch with the Difix views added (Difix3D+ style,
progressive), or a regularised retrain (for example with depth priors), not more rounds of this.

### Cleaned copies (2026-12-11)

`work/finetune/splat_finetuned_clean.ply` and `work/round2/finetune/splat_finetuned_clean.ply` were made with
`../clean_splat.py`. The inputs are unchanged, and the counts are in `clean.log` next to each file.

```bash
cd ..   # Outputs/
/usr/bin/python3 clean_splat.py IN.ply OUT.ply --crop-plane difix_offpath/work/plane.npy \
    --crop-cameras "Main Stuff/COLMAP_ALL/clean/sparse/0" --crop-margin 20 --crop-below 5 --crop-above 15 \
    --max-scale 3.0 --knn-factor 6 --min-cluster 200
```

The crop is a box aligned with the ground: it covers the camera footprint plus 20 units on each side
(64.6 x 54.3 units), from 5 units below the floor to 15 above. The scene's tallest splats sit about 7 units up.
Inside the box, the floater tests are gentle. About 4% of the splats are removed. A 10-unit margin was tried first and cut surrounding streets and
buildings (about 31,000 opaque splats).

- The old autoclean box followed the COLMAP axes and was very wide sideways (about -39 to 73 units), so a lot
  of junk around the scene survived.
- A first try that kept everything beyond 25 units as background kept the far sky shell too. Seen from
  outside, that shell is the haze around the scene.

Trade-off: the sky is made of that far shell, so from the photo positions the sky now renders black.
`--crop-margin 15` sits between the two.
