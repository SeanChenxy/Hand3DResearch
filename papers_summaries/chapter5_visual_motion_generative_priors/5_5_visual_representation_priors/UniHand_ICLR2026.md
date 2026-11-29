# UniHand: A Unified Model for Diverse Controlled 4D Hand Motion Modeling

**Authors:** Zhihao Sun, Tong Wu, Ruirui Tu, Daoguo Dong, Zuxuan Wu  
**Date:** 2026-02-25  
**Identifier:** [arXiv:2602.21631](https://arxiv.org/abs/2602.21631)  
**Zotero item:** `Y654UG5U` ([Zotero](zotero://select/library/items/Y654UG5U))  
**Evidence status:** Zotero metadata, abstract, and PDF extraction were verified.  

## Summary

UniHand treats 4D hand motion estimation and generation as one conditional motion synthesis problem solved by a latent diffusion model. A joint VAE aligns MANO motion, 2D keypoints, and 3D keypoints in a shared latent space, each with a per-frame availability mask, so structured conditions can be fused directly with the noisy motion latent. Visual input is encoded from full frames by a frozen DINOv2 backbone, and a hand perceptron with 3D RoPE cross-attends to the dense tokens to produce one hand token per frame, removing detection and cropping. Motion is generated in a canonical space defined by the first frame's camera, and the model reaches 4.08 mm PA-MPJPE on DexYCB, 6.7 mm on HO3D, and 4.76 mm on HOT3D.

## Background and Problem

Hand motion estimation reconstructs motion from images or video but degrades under occlusion, missing frames, and editing needs, while hand motion generation synthesizes or infills motion from structured signals such as skeletons. The two lines use separate models, so heterogeneous and temporally incomplete conditions cannot be combined and motion priors are not shared. Multi-stage systems such as HaWoR and Dyn-HaMR use generative priors only to refine or infill estimated sequences and rely on detection pipelines and external SLAM. The paper asks for a single model that accepts any subset of video, 2D keypoints, 3D keypoints, and MANO parameters, each possibly missing in some frames.

## Method

Each condition is paired with a binary per-frame mask. Motion is represented by MANO pose, shape, global orientation, and root translation in a canonical coordinate system equal to the first frame's camera space, which keeps sequences continuous under moving cameras without extrinsics. Stage I trains the joint VAE: a motion encoder produces per-frame latent tokens plus a sampled global token regularized by KL divergence, condition encoders map 2D and 3D keypoints into the same token space, and an autoregressive decoder reconstructs motion segment by segment from latent tokens, the global token, and an anchor token for the segment's initial state.

Stage II trains a latent diffusion denoiser that predicts the clean latent. Structured condition latents are fused with the noisy latent, and per-frame hand tokens from the hand perceptron enter the denoiser through cross-attention at every step. The hand perceptron uses trainable per-frame hand queries and an initial-pose token, which binds attention to the correct hand when several are present, over frozen DINOv2 tokens with 3D RoPE in time, height, and width. Classifier-free guidance uses learned unconditional tokens for motion and condition latents. Most experiments use video plus 2D keypoints as conditions; training runs on four H800 GPUs.

## Contributions

- A unified diffusion framework that formulates hand motion estimation and generation as conditional motion synthesis over heterogeneous, partially missing conditions.
- A joint VAE that aligns MANO motion and keypoint conditions in a shared latent space, and a hand perceptron that extracts hand-specific tokens from full-frame features of a frozen backbone.
- Evaluation in camera and world coordinates under occlusion and incomplete inputs on DexYCB, HO3D, and HOT3D.

## Experimental Setup

DexYCB is used for camera-space evaluation and is split by an occlusion ratio computed from visible and rendered full-hand masks. HO3D tests generalization to unseen interaction scenes. HOT3D-Clips (Aria main RGB view, 1,272 training and 244 test clips from the official training set) tests world-space recovery under a moving camera. Metrics are PA-MPJPE and AUC, F@5 and F@15 on HO3D, and PA-MPJPE, G-MPJPE, GA-MPJPE, and acceleration error on HOT3D. Baselines include MeshGraphormer, HandOccNet, WiLoR, Deformer, HaWoR, HaMeR, and AMVUR, plus HaMeR, WiLoR, and HMP combined with DROID-SLAM and Dyn-HaMR in world space.

## Results

- DexYCB: PA-MPJPE 4.08 mm and AUC 0.918 overall versus 4.76 and 0.905 for HaWoR and 5.01 and 0.900 for WiLoR; at 75 to 100% occlusion it gives 4.26 mm versus 5.07 (HaWoR) and 5.68 (WiLoR).
- HO3D: PA-MPJPE 6.7 mm versus 7.5 for WiLoR and 7.7 for HaMeR.
- HOT3D world space: PA-MPJPE 4.76 mm and acceleration error 4.93, the best in both columns. G-MPJPE 63.97 mm and GA-MPJPE 25.24 mm beat the SLAM-lifted camera-space methods (best 128.56 and 38.25) but trail HaWoR (47.35 and 18.14) and Dyn-HaMR (59.04 and 23.57).
- Ablations on DexYCB: replacing the hand perceptron with average pooling raises PA-MPJPE from 4.08 to 7.81 mm, an unpretrained vision backbone gives 6.52, MLP condition encoders give 5.21, and 1D RoPE gives 4.65.
- Condition ablations: 2D keypoints alone give 4.75 mm on DexYCB but 98.17 mm G-MPJPE on HOT3D; video plus 3D keypoints give the best DexYCB result (3.48 mm).

## Limitations

The authors state that because motion is modeled in the first-frame canonical space without camera extrinsics, visual and structured signals alone cannot guarantee globally consistent trajectories under large camera motion. Its world-space global alignment scores are therefore below those of methods that use camera extrinsics explicitly, and they suggest adding camera estimation in future work.
