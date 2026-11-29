# HandWorld: Hand-Centric Unified Video Action Generation

**Authors:** Zhihao Sun, Zhiying Du, Xitong Yang, Zuxuan Wu  
**Date:** 2026 (CVPR 2026; exact publication date not reported in the paper)  
**Identifier:** [CVPR 2026 Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_HandWorld_Hand-Centric_Unified_Video_Action_Generation_CVPR_2026_paper.html)  
**Zotero item:** No record found in the Zotero library; identity verified against CVF Open Access metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (CVF Open Access version; no arXiv version found).  

## Summary

HandWorld is a generative framework that jointly models egocentric video and hand actions for hand-object interaction, so one model can perform action-conditioned video generation, hand action forecasting, and joint prediction. A dual-branch shared condition network encodes video latents and hand-action sequences, exchanges information through bidirectional cross-attention, and outputs hierarchical conditions for two decoupled diffusion transformers, one for video (initialized from Wan2.2-TI2V-5B) and one for actions. MANO hands rendered from a HaMeR-based reconstruction pipeline serve as an intermediate representation that lies in the visual domain but carries only hand geometry. On EgoDex it reaches FVD 133.9 and hand IoU 0.8291 for action-conditioned generation, versus 482.3 and 0.5005 for fine-tuned Wan2.2, and gives the lowest forecasting errors against X-IL policies.

## Background and Problem

Hand forecasting predicts future hand motion from past video, and controllable video generation synthesizes video from masks, trajectories, skeletons, or high-level actions, but each treats the other domain only as a one-way condition. Learning across the two is hard because hand actions are compact and describe only motion, while video encodes the whole scene, so the mapping between them is highly non-linear. Unified video-action models built for policy learning treat video as an auxiliary objective and produce low visual fidelity, and PEVA targets whole-body motion such as navigation rather than hands. The paper targets a hand-centric model that predicts in both domains with high visual quality.

## Method

Each action is a 138-dimensional vector holding a 9D camera rotation, 3D camera translation, and 3D coordinates of 21 joints per hand. Under a Markov assumption, the next n video latents and actions depend on the last m states, and each domain's transition is learned with rectified-flow matching conditioned on a shared representation. The shared condition network has a video branch over VAE latents and an action branch over action sequences; at each layer, bidirectional cross-attention aligns them, and adapters produce per-layer conditions added residually to the hidden states of the video DiT and the action DiT. Text prompts from the dataset are also encoded.

MANO-rendered hands are fed as an auxiliary visual input. Since EgoDex annotations do not fit MANO directly, the authors detect and track hands, run HaMeR per box, remove outliers, and smooth the sequences. Training masks the unknown tokens in either domain with learnable mask tokens and applies the loss only to the predicted domain, so forecasting and video generation are trained in one multi-task schedule. The shared condition network is updated for all tasks, while each DiT is updated only for its own task. Video components are initialized from Wan2.2-TI2V-5B and the action components are trained from scratch, at 832x480 resolution with up to 49 frames, on 16 H100 GPUs.

## Contributions

- A unified generative framework conditioned on a shared cross-domain representation learned by a dual-branch network, with MANO renderings as an intermediate input.
- Two decoupled diffusion transformers for video and action that are coupled only through shared conditions, together with a multi-task training strategy that supports several task configurations.
- Evaluation of action-conditioned egocentric video generation and hand action forecasting on EgoDex.

## Experimental Setup

EgoDex is used with the official split, about 314K training and 3K evaluation samples across 194 tabletop task types. Video metrics are frame CLIP score, PSNR, SSIM, LPIPS, FVD, a hand-region CLIP score, and IoU between hand boxes detected in generated and ground-truth videos. Video baselines are AnimateAnything, CogVideoX-I2V-5B and Wan2.2-TI2V-5B (both fine-tuned on EgoDex), HANDI, and a reimplementation of the skeleton visual-action-prompt method of Wang et al. on CogVideoX. Forecasting uses best-of-K average and final Euclidean distance over the wrist and fingertip keypoints of both hands, against X-IL decoder-only and encoder-decoder policies with BC, DDPM, and flow-matching heads, whose numbers are taken from EgoDex.

## Results

- Video generation: PSNR 26.27, SSIM 0.874, LPIPS 0.132, FVD 133.9, hand CLIP 0.9461, and hand IoU 0.8291, versus 22.86, 0.842, 0.223, 482.3, 0.9132, and 0.5005 for fine-tuned Wan2.2 and FVD 516.1 and IoU 0.5752 for the skeleton method of Wang et al.
- Forecasting with the flow-matching variant: average distance 0.044 (K=1) and 0.039 (K=5), and final distance 0.051 and 0.045, versus the best X-IL values of 0.044, 0.041, 0.060, and 0.047.
- Ablations on FVD: a skeleton intermediate gives 245.0 instead of 133.9, replacing the shared condition network with a ControlNet-style module gives 497.0, freezing the video DiT gives 174.8, and removing multi-task training gives 139.2 with lower hand IoU (0.7996).
- Generating a 49-frame video takes 33.8 s on one H100 with 50 denoising steps, versus 22.3 s for Wan2.2, 34.4 s for AnimateAnything, and 37.5 s for HANDI.

## Limitations

The authors state that object-level temporal consistency remains difficult: small objects can flicker or disappear. They attribute this mainly to the lack of object annotations in EgoDex and suggest adding supervision such as object trajectories or contact maps. From the method, MANO conditions come from HaMeR pseudo-labels, and all evaluation is on EgoDex.
