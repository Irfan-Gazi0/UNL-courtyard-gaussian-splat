# Courtyard splat: summary (2026-12-12)

**Best splat:** `retrain_priors/output/splat_retrained_full_with_sky.ply`

**Video:** `showcase/before_after.mp4` (before = old splat from Dec 7, after = best splat, same camera path)

## Problem

The old splat looked good only on the path where the photos were taken. Away from it there was haze and
smearing, because no photo showed the scene from there and nothing corrected wrong depth.

## How it was made

```
   1617 photos + COLMAP poses + old splat (Dec 7)
               |
               v
   Make depth maps and masks from the photos
               |
               v
   Retrain, starting from the old splat    (to step 15k)
               |
               v
   Difix round 1: render new views, fix them, add them to training
               |
               v
   Keep training                           (to step 22k)
               |
               v
   Difix round 2: same, with new views
               |
               v
   Keep training                           (to step 30k)
               |
               v
   Add sky dome  -->  BEST SPLAT
```

## Tools and how they were used

| Tool | How we used it |
|---|---|
| **COLMAP** | Gave the camera position of each photo and sparse 3D points. |
| **Depth Anything V2** | Predicted a depth map for each photo, scaled to match the COLMAP points. Training uses it to put surfaces at the right distance. |
| **SegFormer** | Marked sky and people in each photo. People are ignored in training. Sky is kept out of the scene splats. |
| **gsplat** (MCMC) | Trained the splat to match the photos and the depth maps. Also renders the views and the video. |
| **Difix** (NVIDIA) | Cleaned up rendered views from places with no photos. The cleaned views were then used as extra training images. |
| **LPIPS** | Measured how much Difix changed each view. Views changed too much were dropped, because Difix may have invented things. About 240 of 288 were kept per round. |
| **Sky dome** (our `train.py`) | Learned the sky as a separate image, then turned it into a dome of splats around the scene. |

## Result

| | Old splat | Best splat |
|---|---|---|
| On the photo path (PSNR, higher is better) | 21.95 | 21.81 (about the same) |
| Away from the path (judged by eye) | haze, floaters, smears | much cleaner |

Still bad: views from inside vegetation, streaks on the ground, and some dark ground far from the path.

## What did not work

| Try | Outcome |
|---|---|
| Cleaning the old splat (`clean_splat.py`) | removes floaters, cannot repair smears |
| Fine-tuning the old splat with Difix views only | small gain |
| Training from scratch | failed (PSNR about 17) |
| Cleaning the retrained splat | also removed useful faint splats, which left dark patches on the ground |

## Next step

Use a stronger depth prior on the ground, to remove the streaks.

Details: `retrain_priors/README.md` and `difix_offpath/README.md`.
