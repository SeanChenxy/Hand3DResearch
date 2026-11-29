# InfiniHand: Streaming World-Space Hand Motion Estimation from Egocentric Video

**Authors:** Kerui Ren, Kaiwen Song, Weiguang Zhao, Yuxi Wang, Yufei Liu, Bo Dai, Haoyu Guo, Chunhua Shen, Mulin Yu, Tao Lu, Junting Dong  
**Date:** 2026-09-28  
**Identifier:** [arXiv:2609.35743](https://arxiv.org/abs/2609.35743)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2609.35743v1).  

## Summary

World-space hand motion estimation from egocentric video is usually solved by cascading a hand detector, a camera-space hand reconstructor, and a SLAM system with metric-depth scaling, which accumulates errors and is slow. InfiniHand replaces this cascade with one streaming feed-forward model that jointly predicts per-hand masks, MANO parameters, and camera trajectories from uncalibrated egocentric video. It is built on the pretrained streaming 3D reconstruction model LingBot-Map, whose full-image geometric features drive hand localization and are fused with hand-centered WiLoR appearance features for MANO regression, while the same streaming memory predicts camera poses that a lightweight sparse bundle adjustment refines. Trained in two stages on a cleaned corpus of about 5,000 hours aggregated from nine public datasets, it reports the lowest PA-MPJPE with missed-hand penalties on ARCTIC, HOT3D, HOI4D, and EgoDex (for example 7.72 mm versus 9.82 mm for ViDiHand on ARCTIC), the lowest world-frame W-MPJPE on ARCTIC, HOT3D, and EgoDex, and 11.19 FPS throughput, about twice that of HaWoR.

## Background and Problem

Recovering 3D articulated hands in a consistent world frame from egocentric video requires disentangling hand motion from camera egomotion. Current systems such as HaWoR and Dyn-HaMR combine separate hand detection and tracking, a camera-space hand reconstruction network, and DROID-SLAM with Metric3D for metric camera motion; detection jitter, camera drift, and scale inconsistencies propagate through these stages, and coordinating several models adds computational and engineering overhead. The authors also argue that established estimators such as WiLoR and HaWoR lack pretraining on diverse, unconstrained egocentric video, limiting generalization under complex interactions and rapid camera motion. The task is: given an uncalibrated egocentric RGB sequence, predict per-frame camera intrinsics and camera-to-world poses together with, for each visible hand, MANO pose, shape, global orientation, and root translation in world coordinates, processed in a streaming fashion.

## Method

InfiniHand uses the pretrained LingBot-Map streaming 3D foundation model (a streaming context transformer with anchor context, a pose-reference window, and trajectory memory) as a shared spatiotemporal backbone. In Stage I (camera-space reconstruction), a DPT decoder initialized from LingBot-Map's pretrained depth head, with a new two-channel mask head, predicts left- and right-hand masks from full-image backbone features; thresholded masks become expanded hand boxes. For each box, a geometric adapter crops and re-embeds the backbone patch features while a WiLoR encoder processes the RGB crop; the two streams are fused and regressed to MANO pose, shape, orientation, and log root depth, plus 2D landmarks. Lateral translation is then solved by a differentiable least-squares projection that aligns projected 3D joints with the predicted 2D landmarks under the predicted depth (following ViDiHand), and the hand-frame result is rotated into camera coordinates.

In Stage II (streaming world-space reconstruction), the pretrained hand modules are jointly optimized with the camera pose head on clips of four anchor frames followed by two consecutive 16-frame windows, with streaming state carried across windows and a 1:1 mix of ground-truth and predicted boxes to expose the reconstructor to localization noise. At inference, keyframe camera poses are refined by a sparse bundle adjustment with a DROID backend, and camera-space hands are transformed to world coordinates. The training corpus aggregates ARCTIC, HOT3D, EgoDex, DexYCB, HO3D, H2O3D, EgoVerse, EgoLive, and Xperience-10M (about 5,000 hours sampled at 10 FPS); MANO is fitted where only 3D keypoints exist, masks are rendered from MANO meshes, and Sapiens 2 2D keypoints are used to discard sequences whose annotations disagree with the visible hands, removing roughly 30-40 percent of candidate data.

## Contributions

- A streaming feed-forward framework that unifies hand localization, MANO parameter prediction, and camera trajectory estimation on top of a pretrained streaming 3D reconstruction backbone, removing the separate detector and SLAM stages.
- A cleaned, standardized egocentric training corpus of about 5,000 hours aggregated from nine public datasets, with a two-stage training scheme (camera-space hand priors, then joint world-space hand-camera training).
- Evaluations showing state-of-the-art camera-space and world-space accuracy with more than twice the throughput of HaWoR, plus qualitative in-the-wild generalization on Ego4D.

## Experimental Setup

Camera-space evaluation follows ViDiHand's protocol on 34 ARCTIC, 10 HOT3D, and 166 HOI4D test scenes, plus 100 EgoDex test scenes; ARCTIC, HOT3D, and EgoDex also support world-space evaluation, and Ego4D test videos are used qualitatively. Detection is measured by frame accuracy, recall, and F1 on hand presence; camera-space reconstruction by MP-p (root-relative joint error), PA-p (Procrustes-aligned joint error), EPE-p (2D projection error), GO-p (global orientation error), and CT-p (camera-space wrist error), where the suffix -p adds penalties for missed hands; world-space reconstruction by PA-MPJPE, W-MPJPE (no alignment), and WA-MPJPE (one sequence-level alignment shared by both hands). Camera-space baselines are InterWild, HaMeR, Hamba, WildHands, OmniHands, WiLoR, Dyn-HaMR, HaWoR, and ViDiHand; world-space baselines are HaWoR, Dyn-HaMR, and WiLoR-SLAM (WiLoR hands placed with DROID-SLAM poses scaled by Metric3D v2). Ablations on ARCTIC remove WiLoR features, the least-squares projection, bundle adjustment, Stage II, or the learned mask head.

## Results

- Camera space: InfiniHand has the lowest PA-p on all four datasets, reducing it from 9.82 to 7.72 mm on ARCTIC relative to ViDiHand (21.4 percent) and from 17.22 to 7.29 mm on EgoDex (57.7 percent); ViDiHand retains higher detection scores on ARCTIC (frame accuracy 0.997 versus 0.993).
- World space (PA-MPJPE / W-MPJPE / WA-MPJPE, mm): ARCTIC 7.07 / 59.21 / 43.59 versus WiLoR-SLAM 7.23 / 65.86 / 46.31; HOT3D 5.71 / 87.37 / 35.76 versus HaWoR 5.86 / 93.70 / 35.02; EgoDex 4.91 / 28.77 / 16.47 versus Dyn-HaMR 11.58 / 78.41 / 37.11. W-MPJPE is lowest on all three datasets, while HaWoR has a slightly lower WA-MPJPE on HOT3D.
- Ablations (ARCTIC): removing WiLoR crop features raises MP-p from 17.09 to 33.31 mm; disabling sparse bundle adjustment raises W-MPJPE from 59.21 to 80.48 mm with unchanged camera-space metrics; omitting Stage II raises W-MPJPE to 185.76 mm and WA-MPJPE to 111.05 mm; replacing the learned mask head with HaWoR masks raises PA-p from 7.72 to 25.50 mm.
- Efficiency: 11.19 FPS, versus 8.53 FPS for WiLoR-SLAM, 5.48 FPS for HaWoR, and 0.81 FPS for Dyn-HaMR (a 2.04x speedup over HaWoR), achieved by reusing streaming features and pipelining execution across windows.

## Limitations

The authors note that LingBot-Map has no inherent metric scale, so an auxiliary post-processing alignment model is required and its errors propagate to hand positions and global trajectories. High-quality egocentric data with large two-hand interactions and strong camera dynamics remain scarce, limiting generalization to sequences with rapid viewpoint changes, severe occlusion, and intermittent hand visibility. Training targets derived from monocular annotations can carry time-varying scale drift, which harms long-sequence trajectory accuracy and smoothness. In-the-wild generalization is shown only qualitatively on Ego4D.
