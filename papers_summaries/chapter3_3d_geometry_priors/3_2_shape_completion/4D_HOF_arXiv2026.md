# 4D-HOF: Hand-Object Flow Matching for Feed-Forward 4D Interaction Reconstruction

**Authors:** Shiqi Li, Sean Cho, Yijie Li, Fengzhi Guo, Bowen Wen, Cheng Zhang  
**Date:** 2026-10-06  
**Identifier:** [arXiv:2610.08782](https://arxiv.org/abs/2610.08782)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2610.08782v1).  

## Summary

Monocular 4D hand-object reconstruction is either solved by slow per-sequence optimization or by generative models that start from random noise and lose instance-specific cues. 4D-HOF instead builds a coarse 4D hand-object initialization from vision foundation models (Gemini and SAM 3 for object masks, MoGe-3 for depth and intrinsics, Hunyuan3D 2.0 multi-view generation for the object mesh, an enhanced FoundationPose for object poses, and WiLoR for hands) and learns a conditional bridge-matching model that transports these imperfect states toward physically plausible interactions in a feed-forward pass. Because refinement is a generative transport, silhouette, contact, and temporal-smoothness guidance can be applied inside the sampling process rather than as a separate optimization. Trained on HO-Cap, OakInk, and SHOWMe and tested out of domain, it reports the lowest hand-relative Chamfer distance on HO3D-v3 (5.98 versus 15.81 cm2 for AGILE) and DexYCB (48.85 versus 94.60), with refinement taking about one minute instead of hours.

## Background and Problem

Recovering 4D hand-object interaction from monocular video supports robot learning, extended reality, and human-computer interaction, but suffers from diverse object geometry, severe occlusion, and monocular depth ambiguity. Optimization-based methods (HOLD, MagicHOI, AGILE, Follow My Hold) fit each sequence with hand-crafted contact, rendering, and stability objectives, which is expensive and brittle under poor initialization. Generative approaches (Diff-HOI, G-HOP, DiffH2O) start from noise or rely on closed-vocabulary category priors, which makes it hard to preserve instance-specific geometry and pose. Foundation models can estimate hands, objects, depth, and segmentation, but they treat each entity independently, so their outputs have inconsistent scale, depth, and orientation, and existing pipelines resolve this with further heuristic optimization. The task is: from an N-frame monocular RGB video of one hand interacting with an unseen rigid object, recover a canonical object mesh with per-frame 6-DoF poses and per-frame MANO hand shape and pose.

## Method

The initialization stage parses each frame with vision-language grounding (Gemini) and SAM 3 for object masks and MoGe-3 for depth and camera parameters. Hands come from WiLoR, whose weak-perspective translation is replaced by a closed-form least-squares metric translation. The object mesh is reconstructed in normalized space from sparse, viewpoint-diverse keyframes with pre-trained multi-view generative models (Nano Banana for canonical views and Hunyuan3D 2.0 multi-view for the mesh), then aligned to the scene with depth cues and an enhanced FoundationPose. This yields a coarse but informative hand-object trajectory.

Refinement is formulated as bridge matching (stochastic interpolants) whose source distribution is this foundation-model initialization rather than Gaussian noise. Hand and object are represented as point clouds (MANO vertices and object surface samples) encoded by Point Transformer V3, per-frame DINOv2 features supply visual context, and a DiT aggregates multi-frame features for temporal reasoning and velocity prediction. Training adds 3D losses on hand joints, object points, and hand-object distance matrices, contact and penetration losses, and a regularizer that keeps hand articulation close to the initialization; training pairs are built by perturbing ground-truth HOI states. At inference, test-time guidance steers intermediate states with a silhouette term (object projections versus masks), an interaction term using contacts predicted by HACO, and a temporal smoothness term, applied only in late integration steps.

## Contributions

- A formulation of 4D HOI reconstruction as conditional generative transport from foundation-model-derived hand-object states to plausible interactions, avoiding both noise initialization and per-sequence optimization.
- A conditional bridge-matching model that jointly refines hand and object geometry, pose, and alignment from visual, geometric, and temporal cues.
- Test-time guidance with image, interaction, and temporal constraints integrated into the transport process.
- Out-of-domain results on HO3D-v3 and DexYCB with strong interaction metrics and refinement over five times faster than prior methods.

## Experimental Setup

The model is trained on HO-Cap, OakInk, and SHOWMe and evaluated, with identical weights and no overlap, on 18 HO3D-v3 and 20 DexYCB sequences following AGILE's protocol. Baselines are HOLD, MagicHOI, AGILE, and CHOIR. Metrics cover hand accuracy (MPJPE, mm), object accuracy (Chamfer distance in cm2 and F-scores at 5 and 10 mm after ICP alignment), interaction consistency (hand-relative Chamfer distance CDh, interpenetration volume in cm3, contact accuracy), temporal stability (joint jerk magnitude, m/s3), and robustness (per-sequence success rate). Ablations on HO3D-v3 vary the foundation-model initialization, the bridge architecture, the training losses, and the guidance terms.

## Results

- HO3D-v3: CDh 5.98 (next best AGILE 15.81, a 62.2 percent reduction), interpenetration 13.44 cm3, contact accuracy 97.27 percent, MPJPE 4.40 mm, object CD 0.28 and F5 89.11 percent (highest), success rate 100 percent. AGILE has slightly better MPJPE (3.92 mm) and CD (0.27); jerk is 6.4x lower than HOLD and 13.4x lower than MagicHOI, though CHOIR reports lower jerk (0.92 versus 1.61).
- DexYCB: MPJPE 6.84 mm versus 19.06 for AGILE and 27.24 for CHOIR; object CD 0.45 and F10 95.81 percent; CDh 48.85 versus 94.60 for AGILE; 100 percent success, while HOLD and MagicHOI succeed on 45 and 25 percent of sequences.
- Runtime for a 200-frame sequence: about 23 minutes of preprocessing plus about 1 minute of refinement, versus about 25.1 hours for HOLD, 2.4 hours for MagicHOI, 2.1-2.2 hours for AGILE, and 30 minutes for CHOIR.
- Initialization ablations: using SAM 3D single-view reconstruction instead of multi-view generation raises CDh to 9.87 and jerk to 262.19; FoundationPose pure tracking raises jerk to 15646.78; foundation-model outputs alone give CDh 46.58, and adding guidance without the learned bridge only reaches 41.75.
- Model and guidance ablations: removing temporal modeling raises CDh to 18.93; removing the 3D loss raises interpenetration to 15.94; removing interaction guidance gives the largest drop in contact accuracy (95.07 percent); removing temporal guidance gives the largest jerk increase.

## Limitations

The authors state that, like other foundation-model-based methods, 4D-HOF is sensitive to initialization failures. The formulation covers single-hand interaction with rigid objects; bimanual, articulated, and deformable cases are left for future work. Preprocessing with the foundation-model stack still dominates total runtime (about 23 minutes per sequence), and hand and object accuracy are largely determined by the foundation models, with the main gains appearing in interaction metrics.
