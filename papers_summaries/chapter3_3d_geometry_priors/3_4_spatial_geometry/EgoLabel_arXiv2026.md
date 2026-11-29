# EgoLabel: Zero-Shot Egocentric Auto-Labeling with Cross-Modal Consistency

**Authors:** Xiaozhi Zhang, Changjia Xu, Yaoyuan Yan, Haoxiang Jie, Bingjie Fu  
**Date:** 2026-11-09  
**Identifier:** [arXiv:2611.12149](https://arxiv.org/abs/2611.12149)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2611.12149v1).  

## Summary

EgoLabel is a zero-shot egocentric auto-labeling pipeline that composes off-the-shelf models, with no target-domain labeled training, and makes their cross-modal registration explicit. MonST3R provides depth and camera poses, LocateAnything with GMC-BoT-SORT and SAM 2 provides open-vocabulary object tracks and masks, and V-HPOT provides 3D hand keypoints; FisheyeViT is shown separately for whole-body compatibility. The paper documents unit conversion, coordinate conventions, and per-hand depth anchoring, and audits agreement through a hand-depth residual, an object-trajectory smoothness score, and control experiments. On 20 H2O sequences, per-hand anchoring lowers the mean per-sequence median residual by 23% relative to one global scale (pooled median 84.6 mm against a 20.5 mm ground-truth reference), while PA-MPJPE of 14.53 mm versus absolute MPJPE of 119.1 mm exposes a large remaining metric error.

## Background and Problem

Egocentric datasets such as Ego4D, EPIC-KITCHENS, H2O, AssemblyHands, and HOT3D need separate capture or processing for depth, camera trajectories, hands, objects, and body motion, which makes annotation expensive. Foundation models can fill each role without retraining, but they use different units (millimetres, metres, focal-normalized depth), axis conventions, and reference frames, so individually plausible outputs can be geometrically inconsistent when combined. Per-module accuracy does not show that streams agree. The task is to produce, for each frame of an egocentric RGB video with known intrinsics and optional sensor depth, a consistent set of depth, camera pose, object boxes and masks, two-hand 3D keypoints, and body pose, and to measure how well these streams agree.

## Method

MonST3R runs sliding-window global alignment at 320x176 to estimate depth, focal length, and camera-to-world poses; in sensor-assisted mode, H2O sensor depth is written into its depth parameters. Objects are detected by the 3B LocateAnything VLM from a category prompt, tracked by BoT-SORT with global motion compensation and the ReID head disabled, and segmented by SAM 2 from per-frame box prompts. V-HPOT, run frozen without test-time optimization, predicts 42 camera-space keypoints whose virtual-camera depth is converted to metric depth with the dataset focal length and image height.

Each hand is then anchored to depth by scaling its skeleton so the wrist matches the median depth inside the hand box, with Gaussian temporal smoothing. Consistency is measured by the hand-depth residual (difference between each anchored joint depth and the depth map at its projection) and by the median second difference of back-projected object box centres in world coordinates. Controls include naive stacking without unit conversion, a single global scale, reprojected ground-truth hands, wrist-excluded anchoring, holdout scale fitting, and synthetic depth-scale perturbations. A downstream demonstration feeds the video to ASID-Captioner for structured hand, object, and action captions, using ground-truth hands for holder and mover attribution.

## Contributions

- A zero-shot egocentric auto-labeling pipeline that integrates geometry, object, and hand foundation models into jointly registered annotations.
- Documented registration (unit conversion, coordinate alignment, per-hand depth anchoring) with consistency diagnostics and internal controls.
- An evaluation that separates component accuracy, cross-modal diagnostics, and qualitative demonstrations, including the finding that the implemented sensor-depth initialization is not held fixed during sliding-window optimization.

## Experimental Setup

Quantitative evaluation uses H2O: hand accuracy and hand-depth consistency on 20 subject-1 egocentric sequences (12,032 frames, 21,876 hand samples), camera ATE on three sequences (1,233 frames), and object smoothness plus a single-object case study on one sequence. Metrics are PA-MPJPE, scale-aligned and absolute MPJPE, camera ATE under Sim(3) and SE(3) alignment, the hand-depth residual, and object acceleration. ML-EgoDex (in-house) and HOT3D are used only for qualitative compatibility checks, and SceneEgo for the whole-body demonstration. No competing end-to-end auto-labeling system is evaluated.

## Results

- Hands (frozen V-HPOT, 20 sequences): PA-MPJPE 14.53 ± 1.29 mm, scale-aligned MPJPE 26.46 ± 4.40 mm, absolute MPJPE 119.1 ± 31.3 mm; the Procrustes scale of about 0.71 shows the anchored skeleton is roughly 37% too large.
- Hand-depth residual: the pooled median falls from 101.1 mm (one global scale) to 84.6 mm (per-hand anchoring), and the mean per-sequence median from 111.7 to 86.4 mm, improving 17 of 20 sequences; ground-truth hands give 20.5 mm, and 42.0% of joints exceed 100 mm.
- Camera: RGB-only MonST3R reaches 1.40 ± 0.29 cm ATE (Sim(3)) and 1.60 ± 0.51 cm (SE(3)); sensor-depth initialization is worse (2.11 / 3.81 cm), because 96% of pixels drift by more than 1 cm during optimization.
- Objects on one sequence: nine tracks, median acceleration 3.67 mm/frame^2; the GT-assisted single-object case gives a held-out trajectory-shape error of 12.7 mm. End-to-end processing takes about 10 to 15 minutes per sequence, dominated by MonST3R.

## Limitations

The authors state that hand anchoring and the residual share the same sensor depth, so the residual measures internal consistency rather than independent accuracy. RGB-only depth is scale-ambiguous and the sensor-depth initialization does not preserve depth, which limits world-frame object trajectories. Quantitative evaluation covers only H2O and one subject, object results come from a single sequence, detection and segmentation lack mask-based evaluation, whole-body pose and captioning are qualitative, and no competing auto-labeling system is compared.
