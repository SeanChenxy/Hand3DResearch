# EgoFound3R: End-to-End Egocentric Hand Reconstruction in World Space with Point-Wise Interaction Attributes

**Authors:** Hongming Fu, Jingcheng Shi, Wenjia Wang, Binhua Zuo, Bo Zhao  
**Date:** 2026-10-01  
**Identifier:** [arXiv:2610.01210](https://arxiv.org/abs/2610.01210)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2610.01210v2).  

## Summary

EgoFound3R is a single feed-forward model that reconstructs two-hand geometry in world space, at a metric scale shared with the scene, from monocular egocentric video, and in the same pass predicts point-wise visibility, contact, and distance to the contact surface. It keeps a VGGT-Ω geometry backbone frozen, using its built-in DINOv3 features, and lets the hands read from it through structured root, joint, and surface prompts, so no external detector, crop stage, depth, calibration, or object template is needed. Hand geometry is decoded as explicit points rather than MANO parameters, and a shared-parameter multi-rate design aggregates the scene at a lower rate than hand observation. On OakInk-v2, TACO, and HOI4D it reduces MPJPE by 43.2%, 22.4%, and 11.6% relative to the strongest baseline and runs at 28.69 FPS, 5.97x the rate of WiLoR.

## Background and Problem

Egocentric video is a main supervision source for dexterous manipulation, world models, and vision-language-action policies, and that supervision depends on world-space hand motion. Camera egomotion and hand-object occlusion corrupt monocular cues, and a single view carries no absolute scale. Existing pipelines chain a detector, a camera-space hand model (HaMeR, WiLoR), camera tracking (HaWoR, Dyn-HaMR), and separate contact predictors; errors accumulate across stages, priors are not shared, and repeated encoding lowers throughput, which limits annotation at the 10^5 to 10^6 hour scale of current collections. No prior reconstruction model estimates interaction attributes such as visibility and contact itself. The task is to recover world-space hand geometry and per-point interaction attributes from monocular egocentric RGB video and to place the hands in the scene.

## Method

The frozen VGGT-Ω backbone supplies shared visual features. An adapter builds structured hand prompts (root queries for location, joint queries for articulation, surface queries for what the hand touches), and a bidirectional temporal Transformer lets the two hands exchange information over the clip; 2D heatmaps and in-view scores computed on the same features replace an external detector. Only prompts, adapters, and heads are trained (212.64M trainable of 1.356B total parameters). Hand observations run at rate H, while global scene aggregation runs on sparser anchors G with a stride of 1 to 5; neighboring hand prompts are pooled into each anchor through a zero-initialized gated residual, and a second bridge returns scene context to the hand rate.

An explicit hand decoder regresses root-relative joints and 195 surface points, supervised through MANO topology, and a small head assigns each point visibility, contact (object and opposite-hand contact merged), and point-to-surface distance. The hand root is recovered from observed 2D rays and predicted relative joints with a learned depth prior; a metric head predicts scene scale from scene and hand features, refined at inference by agreement between projected hand vertices and raw depth, rescaling only depth and camera translation. Deterministic interpolation produces outputs at arbitrary requested times, densifies the 195 points to the 778-vertex MANO mesh, and rescales overlapping clips to a shared scale, which makes the method offline. Training uses H2O, HOT3D Aria, OakInk-v2, TACO, HOI4D, ARCTIC, and STERA-10M.

## Contributions

- An end-to-end model that reconstructs world-space hands and predicts point-wise visibility, contact, and distance in one pass, replacing the chain of hand estimation, camera tracking, and contact prediction.
- Evidence that interaction attributes can be decoded inside the reconstruction model from the same point features as the geometry, without object meshes at inference.
- A shared-parameter multi-rate design that gives about 6x the throughput of WiLoR while improving world-space accuracy on three datasets.

## Experimental Setup

Evaluation uses 2,378 held-out 2 s windows; the main tables report OakInk-v2, TACO, and HOI4D, and the default stride is 5. Geometry is measured by MPJPE and MPVPE under raw, root-relative, Procrustes, Sim(3), world, and world-aligned conventions; contact and visibility by precision, recall, and F1; distance by mean absolute error. Hand baselines are WiLoR, PAD-Hand, and EgoForce placed with ground-truth extrinsics, HaWoR, Dyn-HaMR (on 100-window subsets), and ReViV. Contact baselines are InteractVLM, S2Contact, and ContactOpt (the latter two given ground-truth geometry); the visibility baseline is HVD. Ablations on TACO vary hand-module capacity, remove the backbone, restrict hand-scene exchange to one direction, and replace points with MANO parameters.

## Results

- Raw MPJPE (OakInk-v2 / TACO / HOI4D) is 51.81 / 54.64 / 47.28 mm, versus 174.73 / 74.28 / 53.46 mm for HaWoR and 253.68 / 91.19 / 357.46 mm for ReViV; with ground-truth intrinsics it drops to 39.45 / 50.44 / 43.43 mm.
- Joint-level contact F1 is 0.493 / 0.697 / 0.675, the highest precision, recall, and F1 on all three subsets; joint-visibility F1 exceeds HVD on all three datasets (for example 0.880 versus 0.853 on TACO).
- Ablation on TACO: removing the frozen VGGT-Ω raises raw MPJPE from 54.64 to 82.59 mm; one-way exchange reduces contact F1 from 0.697 to 0.628; MANO-parameter regression is the weakest structural variant in geometry, visibility, and distance.
- Throughput is 28.69 hand-rate FPS at 512x512 on an NVIDIA H20, 5.97x the 4.81 FPS of WiLoR.

## Limitations

The paper does not include a dedicated limitations section. From the method description, temporal interpolation uses future frames and clip stitching compares whole clips, so EgoFound3R runs offline. Dyn-HaMR and InteractVLM are evaluated only on 100-window subsets, and the compared contact methods use different contact conventions. The main quantitative tables cover OakInk-v2, TACO, and HOI4D; other training datasets appear only qualitatively.
