# DexSIM: Real-Time Dexterous Simulation with Unified Causal Video Diffusion

**Authors:** Adam Lee  
**Date:** 2026-05-23  
**Identifier:** [arXiv:2605.24630](https://arxiv.org/abs/2605.24630)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2605.24630v1, ICLR 2026 2nd Workshop on World Models).  

## Summary

DexSIM is an action-conditioned video world model for egocentric dexterous manipulation: given an initial image, its depth map, and a stream of hand keypoint trajectories, it generates future frames in which the hands interact with objects in the scene. It is trained in two stages from a Wan 1.3B base with LoRA. Stage 1 trains a bidirectional model whose hand condition is a 42-channel Gaussian heatmap of MediaPipe keypoints embedded in the same feature space as the noise. Stage 2 distills it into a causal 4-step autoregressive generator with self-rollout DMD and a depth-initialized, updatable spatial cache used as an attention sink. The causal model runs at 15.24 FPS and outperforms the InterDyn baseline on SSv2 in SSIM, PSNR, LPIPS, motion fidelity, and PCK@20.

## Background and Problem

Interactive causal video diffusion has been applied to game navigation, drag-based motion control, and live avatars, but the paper states that no earlier work offered real-time interactive video generation for dexterous manipulation. Hand-conditioned methods such as InterDyn (2D masks with a ControlNet), DWM, and DexWM are bidirectional or lack 3D scene awareness, memory, and real-time interactivity, and 2D mask conditions are ambiguous for grasping. The goal is a low-latency, spatially consistent simulator usable for interactive applications and synthetic robot data.

## Method

The task is to predict future latent states from the initial state, its depth latent, and per-frame hand actions. MediaPipe gives 42 2D keypoints for both hands, which are rendered as Gaussian heatmaps and encoded by a convolutional encoder into 1536-channel latents. The hand latent is fused with the noise latent in a unified feature space, the hand pose is added to the initial noise, keypoint trajectories are projected into the noise token space, and the initial depth map is projected into the joint latent space. Stage 1 trains this bidirectional model with a standard diffusion loss.

Stage 2 converts it to a causal generator: first teacher forcing with causal attention, then self-rollout training with a DMD loss in which the bidirectional model is the teacher. The depth map is encoded into 256 spatial-cache tokens that are updated by cross-attention with each newly generated frame block, and an initial-scene sink adds another 256 tokens, giving 512 extra condition tokens alongside sliding-window attention over recent frames. Training uses 81 frames at 768x512, LoRA rank 64, 5K steps for stage 1 and 2K for stage 2 on 8 H100 GPUs, with SSv2 clips filtered for continuous hand visibility.

## Contributions

- A two-stage framework for real-time dexterous manipulation simulation, with a unified feature space and Gaussian heatmap hand encoding.
- An updatable spatial cache initialized from depth that serves as an attention sink for spatial memory and long-term consistency, giving a 4-step causal model at 15.24 FPS.
- Comparisons against InterDyn and a demonstration of hand motion transfer to new reference images.

## Experimental Setup

Training and testing use Something-Something-v2. The baseline is InterDyn, with condition masks obtained by prompting SAM with keypoints. Metrics are SSIM, PSNR, LPIPS, PCK@20 (percentage of keypoints within 20 pixels of the target), and a CoTracker-based motion fidelity score that correlates tracklets of hand-mask pixels between generated and ground-truth videos. The spatial cache is ablated, and runtime is reported as number of function evaluations, FPS, and time to first frame.

## Results

- Bidirectional DexSIM: SSIM 0.573, PSNR 15.92, LPIPS 0.322, motion fidelity 0.613, and PCK@20 71, versus 0.506, 11.64, 0.388, 0.576, and 61 for InterDyn.
- Causal DexSIM: 0.526, 12.21, 0.362, 0.594, and 65, below the bidirectional model, which the author attributes to multi-stage training and autoregressive error accumulation.
- Removing the spatial cache lowers SSIM from 0.526 to 0.506 and PSNR from 12.21 to 11.58, raises LPIPS from 0.362 to 0.374, and leaves PCK@20 at 65.
- Runtime: the causal model uses 4 NFEs at 15.24 FPS with a 2.12 time to first frame, versus 50 NFEs, 1.44 FPS, and 57.24 for the bidirectional model; the unit for time to first frame is not reported in the paper.

## Limitations

The author states that dataset scale and model size limit overall realism and appearance, and suggests a stronger base model, joint video and step distillation, data-free distillation, and spatial-cache updates based on optical flow. From the experiments, the evaluation has one baseline on a single dataset (SSv2), the hand condition is 2D keypoints only, and absolute pixel metrics are low (PSNR 12.21 for the causal model). The GPU used for the FPS measurement is not reported in the paper.
