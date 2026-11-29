# AnyHand: A Large-Scale Synthetic Dataset for RGB(-D) Hand Pose Estimation

**Authors:** Chen Si, Yulin Liu, Bo Ai, Jianwen Xie, Rolandos Alexandros Potamias, Chuanxia Zheng, Hao Su  
**Date:** 2026-03-26  
**Identifier:** [arXiv:2603.25726](https://arxiv.org/abs/2603.25726)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2603.25726v3).  

## Summary

AnyHand is a simulation-native synthetic dataset for RGB and RGB-D 3D hand pose estimation. It has two branches: AnyHand-Single (1.25M scenes, 2.5M RGB-D images of isolated hands with forearms) and AnyHand-Interact (2.05M scenes, 4.1M images of hand-object grasps rendered from the GraspXL corpus). Every sample carries RGB, depth, foreground mask, 2D boxes, camera intrinsics and extrinsics, and MANO parameters. Adding AnyHand to the training mix of HaMeR and WiLoR, with the architectures unchanged, lowers error on FreiHAND, HO-3D v2, and zero-shot HO-Cap. An appendix RGB-D model (AnyHandNet-D) with a lightweight depth-fusion module outperforms prior RGB-D methods on HO-3D v2.

## Background and Motivation

Real 3D hand annotation is expensive, especially under hand-object occlusion, and aligned RGB-D hand data is scarcer still, so RGB-D methods such as Keypoint-Fusion have been limited to benchmark-specific training. Earlier synthetic datasets each improve one axis: RHD (44K images) gives early aligned RGB-D supervision, ObMan (154K) adds synthetic hand-object grasps, and Re:InterHand (1.5M) and RenderIH (1.2M) improve two-hand realism but derive their poses from InterHand2.6M. The authors argue that no prior resource jointly provides million-scale RGB-D supervision, object-induced occlusion, explicit forearm context, broad appearance variation, and an independent pose source, which foundation-style hand reconstruction models now need.

## Dataset Construction

- **Hand shape and pose.** 47,438 MANO shapes are sampled from the FreiHAND and InterHand2.6M shape distributions. Poses are sampled on the fly from the DPoser-Hand diffusion prior and filtered with a biomechanical (BMC) loss. AnyHand-Interact instead takes grasps from the full GraspXL corpus (over 10M physics-simulated grasp sequences on over 500K Objaverse objects).
- **Appearance.** 10,240 hand textures are generated with Handy plus hue and saturation perturbation. The forearm is an SMPL-H mesh textured with 254 SMPLitex textures and rendered jointly with the hand, which avoids boundary artifacts from pasting arms in 2D.
- **Scenes and lighting.** 1,270 backgrounds (536 MIT Indoor images and 734 Poly Haven HDRIs), with light color correlated to the background.
- **Cameras.** Intrinsics follow HO-3D and DexYCB statistics, camera distance is 0.6 to 0.8 m, viewpoints cover the full sphere, and two views are rendered per scene.
- **Rendering and depth.** Scenes are ray-traced in SAPIEN. Hand and arm depth is rendered in metric units, and background depth is estimated with MoGe-2 and fused, so the composite depth is approximate near hand boundaries.
- A held-out AnyHand test set with four splits (Single and Interact, each with EnvMap and Indoor backgrounds) is provided as a benchmark.

## Evaluation Protocol

AnyHand is added to the original training data of HaMeR (2.7M images) and WiLoR (4.2M images) without architectural changes, sampling synthetic data with weight 0.4 and the original data with weight 0.6. A HaMeR model trained with RenderIH under the same recipe serves as a synthetic-data control. Each run uses 8 H100 GPUs for about 5 to 7 days. Evaluation covers FreiHAND and HO-3D v2 (PA-MPJPE, PA-MPVPE, F@5, F@15, and AUC on HO-3D) and zero-shot HO-Cap. In the RGB-D appendix, AnyHandNet-D adds dual RGB and depth embedding branches with bidirectional cross-attention to the WiLoR pipeline, is trained on HO3D and DexYCB with or without AnyHand, and is evaluated on HO-3D v2 with STA-MPJPE and PA-MPJPE.

## Findings and Analysis

| Benchmark (PA-MPJPE, mm) | Original | + AnyHand | + RenderIH |
|---|---|---|---|
| FreiHAND, HaMeR | 6.0 | 5.545 | 5.857 |
| FreiHAND, WiLoR | 5.5 | 5.394 | not reported |
| HO-3D v2, HaMeR | 7.7 | 7.471 | 7.685 |
| HO-3D v2, WiLoR | 7.5 | 7.355 | not reported |
| HO-Cap zero-shot, HaMeR | 4.94 | 4.66 | not reported |
| HO-Cap zero-shot, WiLoR | 5.02 | 4.69 | not reported |

On FreiHAND, PA-MPVPE drops from 5.7 to 5.246 for HaMeR and from 5.1 to 5.046 for WiLoR, and HaMeR F@5 rises from 0.785 to 0.811. AnyHand helps more than RenderIH under the same protocol, and on HO-Cap HaMeR with AnyHand overtakes WiLoR with AnyHand. Ablations on HaMeR (FreiHAND PA-MPJPE) show that both branches matter (Interact only 5.850, Single only 5.626), as do realistic arm textures (5.686 without) and diffusion-sampled poses (5.707 with interpolated poses). In-domain gains saturate at around 2 to 4M added samples, while out-of-domain HO-Cap error keeps falling. At a fixed 2.7M budget, training on 100% AnyHand is worse than HaMeR's original recipe, but every real-synthetic mix improves over the 0% baseline. On HO-3D v2, AnyHandNet-D trained on real data plus AnyHand reaches 1.097 cm STA-MPJPE versus 1.87 cm for Keypoint-Fusion (about 41.7% lower). Its real-only variant (1.201 cm) already beats prior RGB-D baselines, and removing the cross-attention raises error to 1.211 cm. Replacing ground-truth depth with MoGe-2 estimated depth at test time improves STA-MPJPE further to 1.068 cm, which the authors attribute to quantization and holes in the HO-3D depth maps. On the AnyHand test set, adding AnyHand cuts MPJPE on the Interact splits from roughly 19 to 26 mm to about 5 to 6 mm.

## Contributions

- A 6.6M-image synthetic RGB-D hand dataset that covers isolated hands and large-scale hand-object grasps, with forearm context, 10,240 hand appearances, and full geometric annotations.
- Evidence that adding the dataset to HaMeR and WiLoR, with no architectural change, improves accuracy in-domain and zero-shot, and that it outperforms RenderIH under the same protocol.
- Systematic studies of data scaling, real-synthetic mixing ratio, and component design for synthetic hand data.
- A lightweight RGB-D fusion baseline (AnyHandNet-D) and a four-split AnyHand benchmark.

## Limitations

Poses are sampled from DPoser-Hand, which is bounded by its real training data, and BMC filtering may still pass some anatomically unlikely poses. Hands are composited onto 2D backgrounds with estimated depth rather than placed in full 3D scenes, so depth near hand boundaries may be inconsistent. The pipeline integrates existing tools, so its main contribution is the data resource. The mixing study shows that the synthetic data must complement real data rather than replace it. A unified RGB and RGB-D foundation model trained on AnyHand is left for future work.
