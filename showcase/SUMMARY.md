# Courtyard splat: Before to After

```
 INPUT
 +------------------------------------------------------------------+
 | 1617 photos (.jpg)                                               |
 | COLMAP poses (.txt)   where each photo was taken + sparse points |
 | Old splat (.ply)      good on the photo path, smeared off it     |
 +------------------------------------------------------------------+
                                  |
                                  v
 1. PREPARE: learn more from each photo
 +-------------------------------+  +-------------------------------+
 | Depth Anything V2             |  | SegFormer                     |
 | Estimates how far away each   |  | Labels each pixel by what it  |
 | pixel is. Scaled to match     |  | shows. Gives masks for sky    |
 | the COLMAP points. (.npy)     |  | and people. (.png)            |
 |                               |  |                               |
 | Why: surfaces sit at the      |  | Why: sky stays out of the     |
 | right distance, less smearing |  | buildings, people are ignored |
 +-------------------------------+  +-------------------------------+
                                  |
                                  v
 2. RETRAIN: start from the old splat, 30k steps
 +------------------------------------------------------------------+
 | gsplat (MCMC)                                                    |
 | Trains the splat to match the photos and depth maps. MCMC moves  |
 | nearly invisible splats to where they are needed. (.pt, .ply)    |
 +------------------------------------------------------------------+
            |                                        ^
            | at 15k and 22k steps                   | good views become
            v                                        | extra training images
 3. FILL THE GAPS: views that no photo shows (2 rounds)
 +------------------------------------------------------------------+
 | Render    288 views away from the photo path (.png)              |
 |    |                                                             |
 |    v                                                             |
 | Difix     AI model that removes blur, haze and floaters (.png)   |
 |    |                                                             |
 |    v                                                             |
 | LPIPS     scores how much Difix changed each view. Big changes   |
 |           may be invented, so they are dropped (~240 kept)       |
 +------------------------------------------------------------------+

 4. FINISH: after step 30k
 +------------------------------------------------------------------+
 | Sky dome                                                         |
 | Sky is learned separately, then placed as a dome of splats       |
 | behind the scene, not in front of the buildings. (.ply)          |
 +------------------------------------------------------------------+
                                  |
                                  v
 OUTPUT
 +------------------------------------------------------------------+
 | New splat (.ply)      same quality on the photo path,            |
 |                       much cleaner away from it                  |
 +------------------------------------------------------------------+
```

**In one line:** depth maps fix the shape, masks separate the sky, and Difix fills in views the photos missed.

| | Before | After |
|---|---|---|
| On photo path (PSNR) | 21.95 | 21.81 (about same) |
| Off photo path (by eye) | smears, haze | much cleaner |

Still weak: blurry trees, some ground streaks.
