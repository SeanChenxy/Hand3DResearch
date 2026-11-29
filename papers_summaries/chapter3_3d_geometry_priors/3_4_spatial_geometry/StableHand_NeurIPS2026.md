# StableHand: Quality-Aware Flow Matching for World-Space Dual-Hand Motion Estimation from Egocentric Video

**Authors:** Huajian Zeng, Chaohua Yao, Yuantai Zhang, Jiaqi Yang, Rolandos Alexandros Potamias, Xingxing Zuo  
**Date:** 2026-05-18  
**Identifier:** [arXiv:2605.18553](https://arxiv.org/abs/2605.18553)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2605.18553v2, NeurIPS 2026 camera-ready).  

## Summary

StableHand recovers world-space 4D motion of two interacting hands from egocentric video by treating observation quality as an explicit conditioning signal for generation. A frozen WiLoR estimator supplies per-frame MANO observations and a frozen Depth Anything 3 model supplies camera poses and scene-geometry tokens; a quality network pretrained on eight egocentric corpora (about 10M frames) predicts a four-channel quality score covering the wrist and fingers of each hand. A flow-matching DiT uses that score in a per-channel forward schedule, a quality-adjusted velocity target, AdaLN modulation, and a quality-aware ODE initialization, so reliable channels stay anchored to observations while unreliable ones are regenerated from a learned bimanual motion prior. On HOT3D and ARCTIC it obtains the lowest error on every reported metric, reducing W-MPJPE by about 20% and 25% relative to the strongest baseline.

## Background and Problem

World-space wrist trajectories and finger articulation from egocentric video are used as supervision for robot policy learning. In this setting head motion often moves one or both hands out of view for long spans, and sustained hand-object interaction occludes the hands asymmetrically. SLAM-based pipelines transform per-frame camera-space hands into the world without a temporal prior and drift across missing spans, while native world-space methods such as HaWoR, Dyn-HaMR, and UniHand condition uniformly on observations, ignoring that wrist drift errors are several times larger than finger errors and that the two hands degrade differently. The task is to estimate a dual-hand world-frame motion (root translation, 6D wrist rotation, and MANO finger pose per hand) from a moving first-person video.

## Method

Training-time quality is defined per hand and per component: the wrist error sums translation error and rotation error scaled by an 85 mm palm radius, and the finger error is MPJPE in the ground-truth wrist frame. Each error is mapped to quality through an RBF kernel whose bandwidth is calibrated per corpus so that the worst 20% of frames fall below 0.1; undetected frames receive zero quality. Because ground truth is unavailable at inference, a temporal Transformer quality network takes world-space MANO observations, hand-confidence flags, and camera poses over a window and predicts per-component errors in millimetres. It is trained with a log-space MSE plus a closed-form 1D Wasserstein-1 term that keeps the predicted error distribution wide enough for the calibrated bandwidth to transfer. WiLoR visual features are deliberately excluded from its input.

The generator is a conditional flow-matching DiT. Quality is broadcast to the 108 motion channels and replaces the scalar schedule with a per-channel one, so a channel with quality 1 is frozen at the observation and a channel with quality 0 follows standard flow matching. Each frame is split into four tokens (left and right wrist and fingers), AdaLN is modulated by flow time and quality, and cross-attention injects WiLoR observations and features, camera pose, and the Depth Anything 3 scene token. Training adds a second-order smoothness loss and a wrist-translation loss. Inference integrates a 20-step Euler ODE from an initialization that mixes observations and noise according to quality, which matches the training-time forward process at its start.

## Contributions

- A formulation of egocentric world-space dual-hand recovery as per-component, quality-aware generation over two axes (wrist versus fingers, left versus right hand).
- A flow-matching pathway in which one four-value quality signal drives the forward schedule, the velocity target, AdaLN modulation, and ODE initialization.
- A calibrated four-channel quality signal with a corpus-adaptive RBF bandwidth, predicted at inference by a quality network pretrained across corpora.
- State-of-the-art results on HOT3D and ARCTIC with 20 to 25% lower W-MPJPE than the strongest baselines.

## Experimental Setup

The generative model is trained per benchmark on HOT3D, which has long missing-hand spans, and ARCTIC, which has persistent occlusion, while one quality network is shared across both. Metrics are PA-MPJPE, W-MPJPE (no alignment, gravity-aligned frame anchored at the first camera), WA-MPJPE, acceleration error, and MRRPE on ARCTIC, all computed on every valid ground-truth frame without filtering detection failures. SLAM-based baselines are HaMeR, WiLoR, and HMP with DROID-SLAM; native world-space baselines are Dyn-HaMR and HaWoR, retrained on each split, and UniHand, whose HOT3D numbers are quoted. Additional tests cover calibration-only transfer to H2O and HOI4D and ablations on HOT3D.

## Results

- HOT3D: PA-MPJPE / W-MPJPE / WA-MPJPE / AccEr of 4.02 mm / 57.83 mm / 21.02 mm / 3.83, versus 8.65 / 71.89 / 30.20 / 7.80 for HaWoR and 4.76 / 63.97 / 25.24 / 4.93 for UniHand.
- ARCTIC: 8.07 / 124.59 / 32.66 / 4.67 and MRRPE 93.71 mm, versus 10.30 / 171.61 / 51.98 / 11.35 and 112.36 mm for HaWoR; Dyn-HaMR reaches 734.31 mm W-MPJPE.
- Calibration-only transfer to H2O, estimating only the bandwidth from ten unlabeled clips, gives 56.77 mm W-MPJPE at 30.62 s per clip, versus 60.88 mm and 323.89 s for Dyn-HaMR; on HOI4D articulation transfers (8.65 mm PA-MPJPE) but world positioning does not.
- Ablations on HOT3D: standard flow matching raises W-MPJPE to 92.32 mm and a single token per frame to 118.61 mm; replacing predicted quality with a per-corpus median or a binary detection mask gives 104.62 and 135.35 mm, while oracle quality gives 48.16 mm.

## Limitations

The quality network and its bandwidth are fit to the error distribution of one upstream estimator: after swapping WiLoR for HaMeR, recalibration alone changes W-MPJPE only from 104.81 to 103.84 mm, while retraining reaches 62.16 mm. Over long low-quality spans the output can drift toward plausible but ungrounded configurations. World-space positioning is bounded by monocular camera estimation on low-parallax video such as HOI4D, the objective has no inter-hand collision term, and robustness to very different domains and end-to-end policy-learning evaluation are not tested.
