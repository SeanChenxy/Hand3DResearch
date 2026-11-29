# WinDEX: Metric 3D Hand Motion Reconstruction in the Wild for Dexterous Teleoperation and Policy Learning

**Authors:** Hongyu Ma, Hairong Qu, Shiqi Zhao, Yongsong Yang, Kai Shi, Jiahao Ai, Xin You, Peng Yin  
**Date:** 2026-11-16  
**Identifier:** [arXiv:2611.21143](https://arxiv.org/abs/2611.21143)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2611.21143v1).  

## Summary

WinDEX is a system that turns in-the-wild egocentric stereo recordings into metric, gravity-aligned 3D hand motion and uses it for robot policy learning and teleoperation. Recordings from the low-cost CyberCap fisheye stereo-IMU headset are annotated by geometric-temporal MANO optimization against manually reviewed 2D keypoints, filtered by reprojection error, and placed in the world frame with visual-inertial SLAM. WinDEX-Net, an end-to-end fisheye-native network built on a VGGT-Omega trunk plus DINO features, amortizes this optimization and drives a data-model flywheel that grows the WinDEX-Hand corpus to 1,000 hours of training annotations. Distilled models run at 43.61 FPS offline (WinDEX-Window) and 171 FPS causally (WinDEX-Stream); offline reconstruction reaches 14.5 px in-the-wild reprojection error and 37.29 mm world-frame MPJPE, and RL policies trained on its references reach 7.6x and 3.6x the success rates of policies trained with WiLoR and HaWoR references.

## Background and Problem

Teleoperation, reinforcement learning, VLA pretraining, and world models all use human hand trajectories and need reliable metric 3D hand motion relative to the scene. Optical and multi-camera datasets (ARCTIC, DexYCB, HOT3D, AssemblyHands) are tied to instrumented spaces, gloves and exoskeletons put hardware on the hands, and monocular video leaves depth and scale ambiguous. Headset trackers such as the ARKit labels of EgoDex are not validated against independent motion capture. The problem is to recover metric MANO articulation and wrist translation for both hands, together with world-frame camera poses, from synchronized fisheye stereo frames and IMU data recorded in everyday environments, at a cost and speed suitable for large-scale annotation and live control.

## Method

Annotation is formulated as a factorized MAP problem over binocular fisheye observations, hand priors, and temporal dynamics, with camera poses estimated separately by visual-inertial SLAM. Sapiens2 and YOLO11-pose 2D keypoints are human-reviewed, stereo triangulation and WiLoR initialize MANO, and an energy with Geman-McClure reprojection, a stereo wrist anchor, a pose prior, shape regularization, and second-order temporal terms is optimized in two stages. Temporal weighting switches among smooth, occlusion, and rapid-motion modes, and hand-frames are kept only if the mean reprojection error is at most 15 px.

WinDEX-Net combines DINO appearance features with intermediate features (layer 11) from the stereo depth branch of a VGGT-Omega trunk, conditioned on per-patch viewing rays, stereo calibration, and eye identity. Within-eye and cross-eye attention with joint queries produces stereo joint features and a built-in 2D box head, so no external detector is used; differentiable stereo triangulation passes localization to the decoder. A local branch encodes virtual-pinhole hand crops with a frozen DINO encoder, a motion encoder pools per-hand registers conditioned on SLAM trajectories, and a decoder predicts clip-shared shape, per-frame pose, and metric wrist translation. Reprojecting the decoded MANO hand defines new crops for iterative refinement. Starting from 20 hours of optimization-only labels, model predictions initialize re-optimization of new clips, and an independent motion-capture audit set decides when the flywheel stops. WinDEX-Window (116M parameters, DINOv3 ViT-S/16 replacing the trunk) is distilled through normalized per-joint feature matching, and WinDEX-Stream (8.92M parameters, MobileNetV3 encoders and a causal GRU) is distilled from WinDEX-Window. Hand2Policy retargets WinDEX-Window trajectories as references for the ManipTrans imitator, and Hand2Teleop drives a seven-joint arm and a 20-joint Wuji hand from WinDEX-Stream and real-time VIO at 30 Hz.

## Contributions

- Metric world-frame hand annotation from in-the-wild egocentric stereo by combining geometric-temporal optimization with visual-inertial SLAM, validated against optical motion capture (9.6 mm wrist error, 10.1 mm MPJPE, 6.1 mm PA-MPJPE for retained labels).
- WinDEX-Net, an end-to-end fisheye-native stereo network with integrated localization and crop refinement, used in a data-model flywheel that scales supervision.
- Distilled offline and causal models connected to RL policy learning with real-robot transfer and to live arm-hand teleoperation.
- The WinDEX-Hand dataset: 1,000 hours of training annotations from more than 200 operators, 1,000 scenes, and 13 industry categories, with a 20-hour human-annotated 2D test set and a 20-hour optical motion-capture set.

## Experimental Setup

Camera-frame accuracy is evaluated against held-out optical motion capture (10 volunteers, 38 task types, six recreated settings) using absolute wrist error, wrist-relative MPJPE, PA-MPJPE, and jitter; in-the-wild consistency uses 2D reprojection error on the human-annotated test set. Baselines are METRO, Mesh Graphormer, MobRecon, HaMeR, WiLoR, POEM, POEM-v2, UmeTrack, and HaWoR, each with pretrained and fine-tuned weights. World-frame evaluation compares WinDEX-Window with cuVSLAM poses against the full HaWoR pipeline using W-MPJPE, WA-MPJPE, and RTE. Detection is compared with Sapiens2-1B, YOLO11-pose, and ViTPose-H. Hand2Policy runs grasp-lift-place tasks on five objects with Inspire and Wuji hands, 10 randomized trials per object, method, and hand. Offline timing uses an RTX 4090 with FP16 inference.

## Results

- Camera frame: WinDEX-Window (pretrained only) reaches 15.70 mm wrist error, 16.68 mm MPJPE, 7.82 mm PA-MPJPE, and 3.15 m/s^2 jitter, lower than all nine baselines even after their fine-tuning (best fine-tuned values: 27.45 mm wrist error for UmeTrack; 23.48 mm MPJPE, 9.45 mm PA-MPJPE, and 5.50 m/s^2 jitter for HaWoR).
- World frame: 37.29 mm W-MPJPE, 17.69 mm WA-MPJPE, and 2.00% RTE, versus 97.65 mm, 40.91 mm, and 2.83% for fine-tuned HaWoR (61.8%, 56.8%, and 29.3% reductions).
- In-the-wild 2D reprojection error is 14.5 px versus 22.42 to 26.72 px for fine-tuned baselines; detection F1 is 80.88% in the wild and 87.53% on motion capture.
- Speed and accuracy: WinDEX-Net runs at 9.50 FPS with two crop iterations, WinDEX-Window at 43.61 FPS, and WinDEX-Stream at 171 FPS with higher errors (42.7 mm wrist, 33.2 mm MPJPE).
- Hand2Policy: mean simulated success is 61%, versus 8% with WiLoR references and 17% with HaWoR references; policies transfer to a physical Wuji hand.

## Limitations

The authors note that prolonged occlusion removes visual constraints on articulation and position, and the occlusion mode of the annotator holds the last confident pose without recovering unobserved articulation. Training only on CyberCap recordings limits device diversity, so cross-device generalization is not assessed. Teleoperation does not yet use object geometry, pose, or intent. Physical policy experiments rely on an external camera and FoundationPose for privileged object and arm localization, and long-horizon drift and broader task and embodiment coverage remain future work.
