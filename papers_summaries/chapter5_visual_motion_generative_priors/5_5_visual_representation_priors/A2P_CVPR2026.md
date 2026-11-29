# From 2D Alignment to 3D Plausibility: Unifying Heterogeneous 2D Priors and Penetration-Free Diffusion for Occlusion-Robust Two-Hand Reconstruction

**Authors:** Gaoge Han, Yongkang Cheng, Zhe Chen, Shaoli Huang, Tongliang Liu  
**Date:** 2025-03-22  
**Identifier:** [arXiv:2503.17788](https://arxiv.org/abs/2503.17788)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2503.17788v3, CVPR 2026 poster).  

## Summary

A2P reconstructs two interacting hands from a single RGB image by splitting the problem into 2D structural alignment and 3D interaction alignment. For 2D alignment, a lightweight Fusion Alignment Encoder (FAE) is trained to match the fused keypoint, segmentation, and depth features of the Sapiens foundation model, so Sapiens is used only during training and inference stays encoder-free. For 3D alignment, a two-hand diffusion model maps interpenetrating hand pairs to collision-free configurations, with collision-gradient guidance at each denoising step, and it runs only when the two hands overlap. On InterHand2.6M the method reports 5.36 mm MPJPE and 21.60 mm MRRPE, versus 7.49 and 24.58 for 4DHands.

## Background and Problem

Monocular two-hand reconstruction suffers from complex poses and mutual occlusion, which cause misaligned interactions and interpenetration. Structured 2D cues from vision foundation models, such as keypoints, masks, and depth, have helped human reconstruction (WHAM, TRAM), but running large encoders for several tasks is expensive, 2D cues become unreliable under hand-hand occlusion, and diffusion priors drift if not tied to observations. Existing two-hand methods such as IntagHand, InterWild, ACR, and 4DHands lack dedicated alignment mechanisms, and diffusion regularizers such as InterHandGen do not fully remove penetrations.

## Method

Stage 1 uses a ResNet-50 image backbone and an RTMDet hand detector. Sapiens supplies latent features for 2D hand keypoints, two-hand segmentation, and depth; these are projected into a fused prior feature, and a ResNet-50 FAE learns to reproduce that feature from the image under an MSE loss. A transformer encoder combines the image features with the FAE features, and a regressor predicts MANO parameters, 3D and 2.5D joints, and relative translation with L1 losses. At inference Sapiens is removed.

Stage 2 is a transformer diffusion model with an MDM-style process, 1,000 noising steps, and a cosine schedule. It is conditioned on a penetrated two-hand pose and predicts the clean pose. Training pairs come from penetrating outputs of a weaker two-hand estimator and from ground-truth MANO perturbed until penetration occurs, using InterHand2.6M and Re:InterHand. During DDIM sampling, the predicted clean pose is converted to meshes, collisions are found with a Chamfer-distance threshold plus a normal-orientation test, and the pose is updated by the gradient of a GMoF collision loss. The diffusion stage is skipped unless the hands' IoU is above zero and a penetration check fires.

## Contributions

- A first attempt, according to the authors, to unify keypoint, segmentation, and depth priors for two-hand recovery, absorbed implicitly by a training-only fusion encoder so heavy encoders are removed at inference.
- A two-hand penetration-free diffusion model with collision-gradient guidance that maps interpenetrated poses to plausible ones.
- State-of-the-art results on InterHand2.6M and HIC, with ablations of each prior and of the diffusion stage.

## Experimental Setup

Training uses InterHand2.6M, Re:InterHand, COCO-WholeBody, FreiHAND, and HO-3D on four A100 GPUs. Evaluation uses the InterHand2.6M 5 fps test set and HIC, which no compared method trains on. Metrics are MPJPE, MPVPE, and their interacting-hand and single-hand variants, MRRPE for relative position, XY and Z splits of MPJPE and MPVPE in ablations, and penetration volume, penetration distance, and proximity ratio following InterHandGen. Baselines include IntagHand, ACR, InterWild, InterHandGen, Ren et al., and 4DHands.

## Results

- InterHand2.6M: MRRPE 21.60 mm, MPJPE 5.36 mm, and MPVPE 5.58 mm, versus 24.58, 7.49, and 7.72 for 4DHands and 26.74, 7.85, and 8.16 for InterWild.
- HIC: MRRPE 22.24 mm, MPJPE 6.67 mm, and MPVPE 6.93 mm, versus 25.26, 9.32, and 9.93 for 4DHands.
- Penetration: volume 0.11 versus 0.76 for InterHandGen, distance 0.01 versus 0.04, and proximity ratio 0.99 versus 0.97.
- Prior ablation on InterHand2.6M: MPJPE goes from 7.77 mm (baseline) to 6.48 with keypoints, 6.19 with segmentation, 5.74 with depth, and 5.36 with the diffusion stage.
- Efficiency on an RTX 3090: using the Sapiens encoder at inference costs 52.6M + 1B parameters at 3 FPS (MPJPE 5.54 mm); the FAE model has 52.6M parameters at 56 FPS (5.74 mm), and adding diffusion gives 74.2M at 18 FPS (5.36 mm).

## Limitations

The authors state that extreme motion blur remains difficult because the 2D priors become unreliable, and suggest temporal processing as future work. From the method, the pipeline still depends on an external hand detector and operates on single images.
