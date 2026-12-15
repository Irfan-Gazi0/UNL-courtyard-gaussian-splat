# UNL Courtyard Gaussian Splat

A 3D Gaussian Splat of a courtyard on the University of Nebraska–Lincoln campus, built from 1617 phone
photos. The first splat looked good only along the path where the photos were taken. This repo retrains it
with depth and normal priors, a separate sky model, people masks and AI-repaired extra views (NVIDIA Difix),
so it holds up when the camera leaves that path.

![Before and after: the old splat on the left, the retrained splat on the right](docs/media/hero_before_after.gif)

**[Open the live 3D viewer](https://irfan-gazi0.github.io/UNL-courtyard-gaussian-splat/)**: walk through the
splat in your browser (2.18 M splats, 50 MB download, works on phones).

![Flythrough of the retrained splat](docs/media/flythrough.gif)

## Results

| | Old splat (Dec 7) | Retrained splat (Dec 12) |
|---|---|---|
| On the photo path: PSNR on 203 photos, higher is better | 21.95 | 21.81 (about the same) |
| Away from the path | haze, floaters, smeared walls | much cleaner, sharper edges |
| Depth error against the depth prior | 0.46 | about 0.2 |

Still weak: views from inside vegetation, some streaks on the ground, and some dark ground far from the path.

More views: [`retrain_priors/output/offpath_old_vs_new_full.jpg`](retrain_priors/output/offpath_old_vs_new_full.jpg)
(off-path views, old vs new) and
[`retrain_priors/output/photos_old_gt_new_full.jpg`](retrain_priors/output/photos_old_gt_new_full.jpg)
(old splat, photo, new splat).

## How the best splat was made

```
   1617 photos + COLMAP poses + old splat (Dec 7)
               |
               v
   Depth maps (Depth Anything V2) and sky/people masks (SegFormer)
               |
               v
   Retrain from the old splat with gsplat MCMC     (to step 15k)
               |
               v
   Difix round 1: render views away from the path,
   repair them with Difix, keep the ones it changed little (LPIPS)
               |
               v
   Keep training with those views                  (to step 22k)
               |
               v
   Difix round 2: same, with new views
               |
               v
   Keep training                                   (to step 30k)
               |
               v
   Bake the sky model into a dome of splats  -->  BEST SPLAT
```

| Tool | Use |
|---|---|
| [COLMAP](https://colmap.github.io/) | Camera pose of each photo and sparse 3D points. |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | Depth map per photo, scaled to the COLMAP points. Keeps surfaces at the right distance. |
| [SegFormer](https://huggingface.co/docs/transformers/model_doc/segformer) | Sky and people masks. People are ignored in training; sky is kept out of the scene splats. |
| [gsplat](https://github.com/nerfstudio-project/gsplat) (MCMC) | Training and rendering. |
| [Difix3D+](https://github.com/nv-tlabs/Difix3D) | Repairs rendered views from places with no photos; they become extra training images. |
| LPIPS | Drops Difix views that changed too much (Difix may have invented detail). About 240 of 288 kept per round. |
| [Spark](https://sparkjs.dev/) | The web viewer in `docs/`. |

What did not work: cleaning the old splat (removes floaters, cannot repair smears), fine-tuning it with Difix
views only (small gain), training from scratch (PSNR about 17), and cleaning the retrained splat (removed faint
splats and left dark patches on the ground).

## Repository layout

```
├── clean_splat.py            floater removal for any splat PLY (opacity, scale, needle, box, kNN, cluster filters)
├── retrain_priors/           MAIN PIPELINE: retrain with priors, sky model and Difix views
│   ├── run_full.sh           final run on all 1617 photos (made the best splat)
│   ├── run_all.sh            same, holding out every 8th photo for measurement
│   ├── scripts/              prep_priors, train, render_offpath, run_difix, filter_pseudo, compare
│   ├── data/                 ground plane and depth-fit numbers (per-photo priors are regenerated)
│   ├── output/               metrics and comparison images (splat PLYs are not in git)
│   └── README.md             full details, settings and ablations
├── difix_offpath/            first Difix test: fine-tune the old splat with repaired off-path views
│   ├── scripts/              analyze_scene (ground plane), render_offpath, run_difix, finetune
│   ├── Difix3D/              NVIDIA Difix3D (git submodule)
│   └── README.md
├── showcase/                 before/after video renderer and camera paths
├── docs/                     GitHub Pages site: live viewer (index.html, courtyard.spz) and GIFs
└── clean_*/ COLMAP_clean_*/  training settings of the original splats (config.json, scene_transform.json)
```

## Running it

Not in git: the photos and COLMAP poses (about 5 GB), the splat PLYs and checkpoints (0.4 to 1.8 GB each), the
Python environments and the model weights. The scripts expect this layout:

```
Main Stuff/COLMAP_ALL/clean/           undistorted PINHOLE photos (images/) and COLMAP text model (sparse/0/)
clean_20261207-163024/step-000050000.ckpt/splat.ply    the old splat to start from
```

Setup (Linux, NVIDIA GPU):

```bash
git clone --recursive https://github.com/Irfan-Gazi0/UNL-courtyard-gaussian-splat.git
cd UNL-courtyard-gaussian-splat
conda create -n gsplat python=3.11 && conda activate gsplat
pip install -r requirements.txt
export CUDA_HOME=$CONDA_PREFIX     # otherwise gsplat recompiles its CUDA code (about 25 minutes)

# retrain_priors expects venvs that reuse the conda env; Difix needs its own (see requirements.txt)
python -m venv --system-site-packages retrain_priors/venv
python -m venv --system-site-packages difix_offpath/venv
difix_offpath/venv/bin/pip install -r difix_offpath/Difix3D/requirements.txt
```

Run the pipeline (each stage is skipped if its output exists):

```bash
retrain_priors/run_full.sh
```

Other tools:

```bash
python clean_splat.py --help                                 # remove floaters from a splat
python showcase/render_video_marked.py video out.mp4         # before/after video
```

Make the web viewer file from a splat (needs Node.js):

```bash
npx @playcanvas/splat-transform input.ply -r 180,0,0 -N docs/courtyard.spz
```

The photos are stored sideways with no EXIF tag. Do not apply EXIF rotation: the intrinsics match the stored
pixel layout.

## Credits

Built with gsplat, Difix3D+ (NVIDIA), Depth Anything V2, SegFormer, COLMAP, splat-transform (PlayCanvas) and
Spark (World Labs). Each keeps its own licence.

## Licence

- Code: [MIT](LICENSE).
- Splat, GIFs and images of the scene: [CC BY 4.0](LICENSE-DATA). You can reuse them with credit.
- `difix_offpath/Difix3D` is NVIDIA's code, under its own licence.
