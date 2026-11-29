# The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction

**Authors:** Yuxi Wang, Chengkai Jin, Yufei Liu, Wenqi Ouyang, Tianyi Wei, Zhiwei Zeng, Siyuan Huang, Zhiqi Shen, Xingang Pan  
**Date:** 2026-06-29  
**Identifier:** [arXiv:2606.30308](https://arxiv.org/abs/2606.30308)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text arXiv HTML extraction (arXiv 2606.30308v2).  

## Summary

ViDiHand reconstructs 4D two-hand motion from egocentric video by decoding MANO pose and camera translation from the internal features of a pretrained video diffusion model. Only the VACE branch of Wan2.1-VACE (1.3B) is fine-tuned, with the base DiT frozen, on a hand-overlay rendering pretext that regenerates the clip with rendered hand skeletons and then MANO meshes blended onto each hand, including through occlusion. A dual-branch decoder reads layer-15 activations at normalized denoising step about 0.7 and solves in-plane translation in closed form against predicted joint heatmaps. The pipeline runs on full frames with no hand detector, motion infiller, or test-time optimization, and ranks first on 26 of 27 coverage-aware metrics across ARCTIC, HOT3D, and held-out HOI4D.

## Background and Problem

Image-based hand regressors depend on an upstream detector, so detection failures under heavy occlusion become reconstruction failures. Video-based methods either add cross-frame attention trained on limited hand-pose labels or apply motion priors and infillers learned from hand trajectories alone, without scene or interaction context. Video generative models trained at internet scale must already handle spatiotemporal consistency, 3D structure, and occluded content, and their features have been used for tracking and dense prediction, but the paper states that no earlier work had used them for 4D hand reconstruction. It also argues that per-hand metrics on true positives favor methods that skip hard frames, and introduces a coverage-aware protocol.

## Method

Backbone adaptation trains the VACE branch with the standard flow-matching loss to regenerate the input clip with a semi-transparent hand overlay alpha-blended onto every hand in every frame, with no MANO-parameter loss at this stage. Stage 1a renders 2D joint skeletons on EgoDex, which provides joint-only egocentric supervision, and Stage 1b switches to MANO mesh overlays. Features are taken from block 15 of the 30 DiT blocks at a normalized denoising step of about 0.7, giving 21 latent-frame activations per 81-frame clip. The decoder is trained on these features without backpropagating into the backbone.

Feature tokens receive learned spatial and temporal embeddings plus a ray-space embedding of camera azimuth and elevation computed from the clip intrinsics, so one decoder serves different cameras. A hand-token branch uses two slot queries, one per hand, to regress holistic articulated pose, which removes the need for a handedness classifier. A joint-heatmap branch produces per-joint soft-argmax 2D anchors and pooled descriptors. One mutual cross-attention layer couples the branches. A mixed-projection head regresses MANO orientation, pose, shape, log-depth, and an on-screen probability; the in-plane translation is then obtained by a differentiable, visibility-weighted least-squares fit of the projected MANO joints to the refined anchors. The loss has MANO, camera, image-residual, visibility BCE, and training-time temporal terms.

## Contributions

- A first use of a pretrained video diffusion model as the representation for 4D two-hand reconstruction from egocentric video, according to the authors.
- Hand-overlay rendering as an adaptation objective that specializes the backbone to hands while keeping the base DiT and its scene priors frozen.
- A dual-branch decoder with a closed-form in-plane translation solve, and a coverage-aware evaluation protocol that charges missed hands a fixed placeholder error.

## Experimental Setup

Benchmarks are ARCTIC, HOT3D (a random 5% hold-out of validation sequences, since the official test set lacks MANO ground truth), and HOI4D, which no method uses for explicit supervised training. Metrics are frame accuracy, recall, and F1 for detection; coverage-aware MPJPE-p and PA-MPJPE-p; 2D end-point error, global orientation error, and camera translation error; and jitter. Baselines are HaMeR, WiLoR, Hamba, InterWild, WildHands, OmniHands, Dyn-HaMR, and HaWoR, all run on the same 81-frame segments. Ablations train the decoder on ARCTIC only.

## Results

- ARCTIC: frame accuracy 0.997 versus 0.919 for WiLoR, MPJPE-p 21.67 mm versus 22.01, EPE-p 12.41 px versus 50.52 for WildHands, and jitter 3.18 versus 12.84 for Dyn-HaMR.
- HOT3D: MPJPE-p 21.51 mm versus 30.97 for WiLoR, and PA-MPJPE-p 11.38 versus 19.98.
- HOI4D (held out): MPJPE-p 30.09 mm versus 33.71 for WiLoR, EPE-p 24.46 versus 41.58, and jitter 4.01 versus 17.45; camera translation error (0.117 m) is the one metric where it does not rank first.
- Backbone ablation (MPJPE-p / EPE-p / jitter): random initialization 36.39 / 32.94 / 14.68, DINOv3-H+ 24.46 / 18.93 / 14.14, pretrained T2V 21.64 / 15.15 / 3.14, unadapted VACE 22.67 / 16.60 / 3.47, mesh overlay 21.23 / 12.75 / 3.20, and joint plus mesh overlay 20.59 / 11.93 / 3.42.
- Layer 15 and denoising step 0.7 give the best MPJPE-p and EPE-p in the sweeps. Removing the joint-heatmap branch raises EPE-p by 2.98 px, and removing the closed-form solve raises it by 4.33 px.

## Limitations

The authors state that ViDiHand runs at 5.5 fps on four A100 GPUs, so it is an offline annotation tool for now. Training still needs pose-labeled video, although Stage 1a uses only joint annotations. They also note that HOI4D is held out only from explicit supervision, because the internet-scale pretraining corpus of the video backbone cannot be audited for incidental exposure.
