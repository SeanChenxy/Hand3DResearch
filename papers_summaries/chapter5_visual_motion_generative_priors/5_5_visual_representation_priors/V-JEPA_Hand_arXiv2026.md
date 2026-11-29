# V-JEPA Hand: Simple, Accurate and Fast 3D Hand and Camera Trajectory Recovery from Egocentric Videos

**Authors:** Ruicheng Li, Qixiu Li, Yu Deng, Sicheng Xu, Jiaolong Yang, Baining Guo  
**Date:** 2026-10-19  
**Identifier:** [arXiv:2610.26780](https://arxiv.org/abs/2610.26780)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2610.26780v1).  

## Summary

V-JEPA Hand is a feed-forward video model that jointly recovers bilateral 3D hand motion, hand presence, camera egomotion, and clip-level focal lengths from an egocentric clip in a single forward pass. It fine-tunes a self-supervised V-JEPA 2.1 ViT-L encoder end to end with a ViT query-based predictor, and uses no hand detector, hand crops, SLAM, or test-time optimization. Training is a single stage that mixes VITRA pseudo-labelled Ego4D and in-house videos with ARCTIC and HOT3D annotations. One checkpoint gives the lowest coverage-aware MPJPE among reproduced baselines on ARCTIC, HOT3D, and the held-out EgoStandard benchmark, lower world-frame errors than SLAM-based pipelines, and 93.4 FPS forward throughput on an RTX A6000.

## Background and Problem

Hand motion recovered from egocentric video is used for VLA pretraining, AR/VR, and activity understanding, but apparent hand motion mixes hand and camera movement. Single-image regressors such as HaMeR and WiLoR work on detected crops and cannot use neighboring frames, while world-frame methods such as HaWoR and Dyn-HaMR assemble hand regression, external SLAM, infilling, or optimization in separate stages, which adds latency and cascading errors. ViDiHand removes the detector by using video diffusion features but is computationally heavy. The paper asks whether a self-supervised discriminative video encoder, adapted end to end in one stage, can support accurate and fast joint hand-camera recovery.

## Method

The input is a clip of T frames from a moving egocentric camera. The output is a 119-dimensional state per frame: for each hand, a 55-dimensional vector with metric wrist translation in the current camera frame, a 6D wrist orientation, 45 MANO finger Euler angles, and a presence logit; plus a 9-dimensional camera state with a 6D rotation and signed-log translation relative to the first frame. A clip-level focal-length pair is also predicted. MANO shape is not predicted, and hands are evaluated at neutral shape.

The encoder is initialized from V-JEPA 2.1 ViT-L and tokenizes 2-frame by 16x16 space-time patches with rotary encodings. A ViT predictor applies joint self-attention to the encoder tokens, one learnable query per output frame, and an intrinsics token; a shared MLP maps each output query to the per-frame state. During training the intrinsics token is the embedding of ground-truth intrinsics with probability 0.5 and a learned token otherwise, and focal-length supervision applies only when intrinsics are withheld. Clips are sampled from the pseudo-labelled pool, ARCTIC, and HOT3D with probabilities 0.35, 0.45, and 0.20. The loss combines MANO parameter, 3D joint, 2D reprojection, acceleration (jitter), presence, camera, and focal-length terms. The full model has 607.1M parameters.

## Contributions

- A feed-forward framework that recovers bilateral hand motion, hand presence, camera egomotion, and focal lengths from one shared video representation without detection, SLAM, or test-time optimization.
- A single-stage training recipe that mixes diverse pseudo-labelled egocentric video with high-precision annotations.
- An evaluation of detection coverage, pose, world-frame trajectories, cross-domain generalization, and speed, with ablations of data, losses, pretraining, temporal context, and encoder choice.

## Experimental Setup

Evaluation uses ARCTIC, HOT3D (HaWoR validation split, about 49 minutes), and EgoStandard (about 60 minutes, a commercially annotated set excluded from training). Metrics follow ViDiHand's coverage-aware protocol: detection accuracy, recall, and F1; coverage-aware (-p) and true-positive MPJPE and PA-MPJPE; reprojection error; global orientation; camera translation; and jitter. World-frame W-MPJPE, WA-MPJPE, and RTE are computed on the shared true-positive hand-frames of all compared methods. Baselines are WiLoR, HaMeR, WildHands, and HaWoR, plus published ViDiHand numbers (its HOT3D split differs and is shown only for reference). Throughput is measured on 100 clips at batch size one, with the model in BF16 and baselines in their released FP32 code.

## Results

- ARCTIC: coverage-aware MPJPE 15.59 mm and PA-MPJPE 6.84 mm, versus 21.11 and 12.74 for WiLoR and 21.67 and 9.82 for ViDiHand; jitter is 6.09 versus 3.18 for ViDiHand.
- HOT3D: coverage-aware MPJPE 14.42 mm versus 28.79 for HaWoR. EgoStandard (unseen): 16.97 mm versus 33.38 for HaWoR and 35.19 for WiLoR.
- World frame: W-MPJPE 35.86, 34.08, and 66.35 mm on ARCTIC, HOT3D, and EgoStandard, versus 63.36 (WiLoR+SLAM), 63.08 (HaWoR), and 90.23 (HaWoR) for the best baselines.
- Ablations on ARCTIC: a randomly initialized encoder raises coverage-aware MPJPE from 15.79 to 24.74 mm, a frozen encoder gives 17.28, and single-frame input gives 17.79 with higher jitter. VideoMAE, DINOv3, and PE-Spatial encoders give 20.26, 18.66, and 20.72 mm.
- Removing pseudo-labelled data raises EgoStandard coverage-aware MPJPE from 17.44 to 18.68 mm and W-MPJPE from 64.12 to 70.95 mm.
- Throughput is 93.4 FPS on an RTX A6000 and 115.1 FPS on an A100, versus 16.3 to 21.1 FPS for WiLoR, HaMeR, and WildHands on the A6000.

## Limitations

The paper has no dedicated limitations section. From the method, MANO shape is not estimated and all hands are evaluated at neutral shape, the camera is predicted relative to the first frame of each clip so long sequences require stitching that is not described in the main text, and part of the training supervision comes from VITRA pseudo-labels and in-house recordings that are not described as released. Jitter on ARCTIC (6.09) is higher than the published ViDiHand result (3.18).
