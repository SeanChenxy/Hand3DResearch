# GenHOI: Towards Object-Consistent Hand-Object Interaction with Temporally Balanced and Spatially Selective Object Injection

**Authors:** Xuan Huang, Mochu Xiang, Zhelun Shen, Jinbo Wu, Chenming Wu, Chen Zhao, Kaisiyuan Wang, Hang Zhou, Shanshan Liu, Haocheng Feng, Wei He, Jingdong Wang  
**Date:** 2026-03-06  
**Identifier:** [arXiv:2603.06048](https://arxiv.org/abs/2603.06048)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text arXiv HTML extraction (arXiv 2603.06048v1).  

## Summary

GenHOI performs hand-object interaction (HOI) reenactment: given a source video and a reference image of a new object, it regenerates the video so the person handles that object with natural contact while the object's identity stays consistent across frames. It adds a lightweight module, 157M parameters or about 0.95% of the 16.5B-parameter model, to the pretrained Wan-14B-I2V video generator. A HOI Condition Unit turns the task into first-frame-conditioned inpainting of masked HOI regions, Head-Sliding RoPE gives reference-object tokens head-specific temporal offsets so their influence does not decay over long videos, and a two-level spatial attention gate restricts object information to HOI regions. On in-the-wild AnchorCrafter videos it outperforms VACE, HOI-Swap, UniAnimate-DiT, and MimicMotion in self-reenactment, cross-reenactment, and a user study.

## Background and Problem

Inserting a product into a real video, for example in e-commerce, requires physically plausible hand-object contact and an object whose color, texture, and logo stay consistent. HOI reenactment methods such as HOI-Swap and Re-HOLD are trained and evaluated in-domain and generalize poorly to in-the-wild footage. All-in-one video editing models such as VACE generalize better through internet-scale pretraining but still lose object consistency over time. The paper's goal is a small adaptation of a pretrained generator that keeps its generalization while preserving object identity.

## Method

Training is self-supervised reconstruction. From each source video the method derives a reference image of the object, a binary HOI mask video, and a reference video in which masked regions are filled with a constant except in the first frame. The noisy latent, the encoded reference video, and the pooled mask are concatenated along channels (the HOI Condition Unit), so the model learns to inpaint the HOI region given the first frame and background. At inference, the user supplies a new object image, and the first frame is produced by an image editing model such as FLUX.1 Kontext.

Reference-object tokens are appended to the video tokens in self-attention. Assigning them one fixed frame index under 3D RoPE weakens their attention to distant frames, so Head-Sliding RoPE gives each attention head a different temporal index for the reference tokens, spreading their influence across the clip while keeping separate spatial coordinates. A hard mask gate lets HOI-region queries attend to object keys, blocks background queries from object keys, and blocks object queries from attending to video keys. A soft flow gate then scales the updated video tokens with a sigmoid of a LayerNorm-plus-linear projection. An optional first-last-frame condition is also supported.

## Contributions

- Head-Sliding RoPE, which assigns head-specific temporal offsets to reference tokens to counter the temporal decay of 3D RoPE in long videos.
- A two-level spatial attention gate (hard mask gate plus soft flow gate) that confines object conditioning to HOI regions and adapts its strength.
- A lightweight augmentation of a pretrained video generator that improves HOI realism and object consistency in unseen, in-the-wild scenes.

## Experimental Setup

The model is trained on about 19,000 videos on 16 H100 GPUs for three days. Evaluation uses AnchorCrafter_HOI, a reorganized subset of the AnchorCrafter dataset with videos of at least 720p: 50 videos for self-reenactment and 50 for cross-reenactment, with short (81-frame) and long (401-frame) settings. Self-reenactment uses PSNR, SSIM, LPIPS, FID, FVD, and Object CLIP similarity inside the object box; cross-reenactment uses FID, FVD, and a 30-participant user study rating video quality and reference fidelity from 1 to 5. Baselines are VACE, UniAnimate-DiT, MimicMotion, and HOI-Swap, with the same edited first frame given to all methods that need one.

## Results

- Short self-reenactment: PSNR 31.71, LPIPS 0.036, FVD 67.95, and Object CLIP 0.937, versus 28.60, 0.056, 211.2, and 0.880 for VACE; HOI-Swap reaches 24.29 PSNR.
- Short cross-reenactment: FVD 429.5 versus 524.7 for VACE; user-study reference fidelity 4.636 versus 2.796 and video quality 4.487 versus 3.942.
- Long videos (401 frames): self-reenactment PSNR 30.69 versus 26.32 for VACE, and cross-reenactment FVD 515.0 versus 782.0.
- Ablation: PSNR rises from 28.25 with the condition unit alone to 29.73 with separate RoPE, 30.34 with ref-in-bbox, 30.88 with Head-Sliding RoPE, 31.21 with the attention gate, and 31.71 with the first-last-frame condition.
- Qualitative results show deformable objects, rotation, coarse masks, and generation without an edited first frame; unseen object views can show texture inconsistencies, which multi-view references reduce.

## Limitations

The authors note that in first-last-frame mode, output quality depends on the physical plausibility of the provided boundary frames, which current image editors cannot guarantee when the hand pose must change quickly. Results for difficult manipulations and non-rigid objects can vary between runs. From the method, the output is video only with no 3D hand or object estimate, evaluation is limited to AnchorCrafter_HOI, and the training dataset is not described in detail.
