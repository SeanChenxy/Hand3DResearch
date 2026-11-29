# MetricHand: Geometry-Aware Flow Matching for 4D Hand Reconstruction in Metric World Space

**Authors:** Yibo Bai, Likui Zhang, Jinglei Zhang, Zhengbin Pang, Xingshen Song, Xiaoqing Yin, Jinsheng Deng  
**Date:** 2026-11-16  
**Identifier:** [arXiv:2611.21060](https://arxiv.org/abs/2611.21060)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text arXiv HTML extraction (arXiv 2611.21060v1).  

## Summary

MetricHand reconstructs two-hand 4D motion in a metric world frame from monocular egocentric video by keeping depth-based geometric evidence available throughout temporal generation. A WiLoR-initialized encoder is fused with depth from a frozen monocular metric geometry model (Metric3D v2 or MoGe-2), a metric head refines wrist translation in ray and log-depth coordinates, and frozen DROID-SLAM, rescaled against the depth prior, lifts the result to world coordinates. Topology-aware sampling then gathers RGB-D appearance and hand-object surface geometry around the 21 projected joints, and quality-weighted joint tokens with a cross-window memory queue condition every step of a flow-matching DiT that jointly generates translation, orientation, articulation, and shape. Relative to HaWoR it lowers camera-space MPJPE by 49.3% and 52.9%, absolute world MPJPE by 28.7% and 21.7%, and world acceleration error by 44.2% and 64.3% on HOT3D and ARCTIC.

## Background and Problem

Wrist position, orientation, and finger articulation recovered from egocentric video serve as motion supervision for dexterous manipulation and VLA pretraining, so they must be accurate and temporally coherent in a metric world frame. Two-stage pipelines lift per-frame image estimates (HaMeR, WiLoR) into world coordinates with temporal models such as HaWoR or HandFlow, but these frame estimates are produced under weak perspective. At close range this ignores joint-dependent depth variation and couples errors in translation, orientation, and articulation, which persist after world lifting and grow under occlusion. The task is to reconstruct MANO translation, global orientation, articulation, and shape for both hands in a common metric world frame from a monocular video with intrinsics, using estimated depth and camera poses.

## Method

A trainable WiLoR-initialized encoder extracts hand-object appearance features, a frozen monocular geometry model supplies full-frame metric depth, and frozen DROID-SLAM supplies relative camera motion; DROID-SLAM scale is recovered by matching its depth to the metric prior on static pixels after masking dynamic hand-object regions. A depth encoder over normalized log depth, validity, and spatial gradients is injected into the RGB feature map through a spatially gated residual. A temporal MANO module predicts coarse pose, camera translation, and shared shape, and a metric head corrects translation in viewing-ray and clipped log-depth coordinates using fused features, crop geometry, and absolute depth statistics.

Condition generation uses the 21 projected coarse joints as anchors. Each joint query samples multi-scale RGB-D features at learned offsets, with attention biased by image distance, log-depth difference, and back-projected surface distance, so object surfaces near a joint inform its pose under occlusion. Hand- and joint-level quality scores, learned without explicit targets, blend tokens with a placeholder, and a FIFO memory queue lets each joint attend across the current window and earlier timestamps. A DiT-style flow model with cross-attention to these conditions and AdaLN-style modulation transports Gaussian noise to the two-hand motion state in three Euler steps; windows share initial noise on overlapping timestamps and are blended with triangular weights. Training combines per-component flow matching with metric translation, pose, and acceleration-matching losses.

## Contributions

- A topology-aware representation that ties the spatial structure and metric scale of hand-object depth priors to individual hand joints, used as a shared condition for metric localization and occlusion-robust pose estimation.
- Geometry-aware temporal flow matching that combines quality-weighted conditions with an overlapping memory queue to jointly generate translation, global orientation, articulation, and shape.
- State-of-the-art results under a shared protocol on HOT3D and ARCTIC; the paper also claims results on DexYCB, HO3D, and zero-shot HOI4D, which are not shown in the main text.

## Experimental Setup

Evaluation follows HaWoR's observed-track convention on HOT3D and ARCTIC. Metrics are camera MPJPE, root-aligned RA-MPJPE, PA-MPJPE, camera-space wrist error, absolute world ABS-W-MPJPE (rigid camera alignment only), W-MPJPE and WA-MPJPE with blockwise similarity alignment, and world acceleration error. Baselines are HaMeR, WiLoR, and HMP lifted with SLAM, plus Dyn-HaMR, HaWoR, HandFlow, ACE-EgoHand (with known or free intrinsics), and MINT. Ablations compare depth representations on ARCTIC and remove topology-aware sampling, flow matching, the memory queue, HOI region context, quality weighting, or persistent geometry conditioning on both datasets.

## Results

- HOT3D: camera MPJPE 8.60 mm, PA-MPJPE 3.18 mm, wrist error 7.72 mm, ABS-W-MPJPE 20.58 mm, and acceleration error 3.11 m/s^2, versus 16.97, 5.77, 14.99, 28.88, and 5.57 for HaWoR.
- ARCTIC: 17.54 mm, 5.18 mm, 20.02 mm, 120.86 mm, and 4.39 m/s^2, versus 37.26, 7.10, 32.23, 154.36, and 12.28 for HaWoR; W-MPJPE is 37.40 mm versus 54.66 mm for the best baseline (ACE-EgoHand, known intrinsics).
- Depth representation on ARCTIC: MPJPE drops from 36.34 mm (RGB only) to 31.65 mm (concatenation), 29.64 mm (cross-attention), 19.98 mm (topology-aware regression), and 17.54 mm with flow matching.
- Removing topology-aware sampling raises ARCTIC MPJPE to 38.91 mm; using depth only for coarse estimation raises it to 38.95 mm, and supplying geometry only at the first flow step gives 28.95 mm. Every component removal worsens all reported metrics on both datasets.

## Limitations

The authors note that world-space accuracy depends on the estimated camera trajectory and the monocular depth prior. Errors in DROID-SLAM rotation, translation, or recovered metric scale propagate to the hands and can cause large world-space offsets even when camera-space pose is accurate; on ARCTIC camera MPJPE is 17.54 mm while absolute world MPJPE remains 120.86 mm. Results on DexYCB, HO3D, and HOI4D mentioned in the contributions are not reported in the main paper.
