# CHORES: Clutter-Robust Hand-Object Reconstruction with Geometry-Conditioned Target Disambiguation

**Authors:** Kuo Li, Nannan Li, Changmiao Wang, Kan Huang, Wei Gao, Jiguang He  
**Date:** 2026-11-10  
**Identifier:** [DOI:10.1145/3767308.3835108](https://doi.org/10.1145/3767308.3835108)  
**Zotero item:** No record found in the Zotero library; identity verified against ACM metadata.  
**Evidence status:** No Zotero record; verified against the full-text ACM PDF supplied by the user (Proceedings of ACM MM 2026, pp. 4875-4884).  

## Summary

CHORES reconstructs a 3D hand and the object it interacts with from a single RGB image in cluttered scenes, where the main difficulty is deciding which of several nearby objects is the interaction target. A Global Metric Perception (GMP) module uses VGGT to build a scene-wide, scale-consistent point map, and Grounding DINO with the prompt "object" plus SAM produce candidate object masks. A Geometry-Oriented Anchor (GO-Anchor) seeds the object point queries from that point map through a zero-initialized gate. The Physical-Aware Interaction Refinement (PAIR) module selects the target from geometric affordance features through geo-biased attention and then applies bounded residual refinement to hand and object. On DexYCB it improves FS@5 from 0.63 to 0.66 and reduces Chamfer distance from 1.1 to 1.0 relative to HORT, and keeps 95.4% target-selection accuracy with nine or more distractors, where HORT drops to 51.0%.

## Background and Problem

Monocular hand-object reconstruction methods are usually developed for clean, single-object laboratory scenes or rely on ground-truth boxes. In a real scene with many reachable objects, the question becomes which object to reconstruct, and object-centric models such as HORT often reconstruct the object closest to the hand or scatter points toward distractors. Monocular input also lacks absolute depth, which yields semantically plausible but metrically wrong configurations such as floating objects or interpenetration. The task is to recover the hand mesh and the interacted object's geometry, as an object point cloud, from one RGB image while resolving target ambiguity and scale ambiguity.

## Method

GMP runs VGGT on the input image to obtain a dense 3D point map in camera coordinates and aligns it to the canonical camera space of the hand-centred crop, giving a geometric condition. Grounding DINO proposals with SAM masks are kept as a full candidate set without category filtering. GO-Anchor applies farthest point sampling to the aligned point map to obtain 512 anchors, expresses them relative to the palm centre, and adds their positional encoding to learnable semantic queries through a tanh gate initialized at zero; the network predicts a global translation offset and refines the relative anchors into a coarse object point cloud.

PAIR first computes a 10-dimensional geometric affordance descriptor per candidate: directional alignment and minimum fingertip-surface distance (approach), box IoU and occlusion ratios (planar occupancy), and signed relative depth and scale ratios from the metric map (metric compatibility). An MLP maps these features to an attention bias added to the interaction transformer's attention scores, and a classifier selects the target. A visuo-geometric alignment stage then fuses DINOv2 tokens, the selected object point cloud, and 3D hand-joint features, and predicts residual hand translation and pose updates bounded by a scaled tanh. WiLoR provides the initial hand prior. Training is staged: the selector is trained with cross-entropy and dynamic negative sampling, then the reconstruction network with Chamfer, vertex, and joint losses and a warmup curriculum for GO-Anchor.

## Contributions

- A formulation of geometry-conditioned target disambiguation for monocular hand-object reconstruction in multi-object scenes, implemented as the vision-only CHORES framework.
- A Perception-Seeding-Interaction design: GMP for scene-scale alignment, GO-Anchor for geometric query initialization, and PAIR for target selection and bounded physical refinement.
- Experiments on HO3D, DexYCB, and ObMan, plus a clutter-density analysis on DexYCB showing stable selection as distractors increase.

## Experimental Setup

Datasets are DexYCB (official s0 split, right hands, every fifth frame, about 29K training and 6K test images), HO3D v3 (77,558 training and 1,221 evaluation samples), and ObMan (141K training and 6K test images); CMU Panoptic, GANerated Hands, and RHD are used for qualitative hand-only transfer. Metrics are object Chamfer distance over 30K sampled points and F-scores at 5 mm and 10 mm. Baselines are Hasson et al., GF, IHOI, AlignSDF, gSDF, DDF-HO, D-SCO, and HORT. Ablations cover each module, PAIR configurations, query initialization, the number of anchors, and the refinement bound. Training uses eight NVIDIA H20 GPUs.

## Results

- DexYCB (predicted hand): FS@5 / FS@10 / CD of 0.66 / 0.90 / 1.0, versus 0.63 / 0.85 / 1.1 for HORT.
- HO3D: 0.47 / 0.75 / 2.2 versus 0.45 / 0.72 / 2.6 for HORT; ObMan with predicted hands: 0.70 / 0.91 / 1.0 versus 0.66 / 0.88 / 1.0; ObMan with ground-truth hands: 0.77 / 0.94 / 0.8 versus 0.72 / 0.91 / 0.9.
- Candidate generation on the DexYCB s0 test split reaches 97.47% centre-inclusion recall and 93.97% coverage recall, with 11.18 candidates per image on average.
- Clutter density: target-selection accuracy goes from 99.9% to 95.4% and relative CD from 0.92 to 1.15, while HORT falls from 93.5% to 51.0% and its CD rises from 0.95 to 2.81.
- Ablations on DexYCB: removing PAIR gives FS@5 0.54 and CD 2.2; removing geometric affordance features gives 0.62 and 1.2; random-noise query initialization gives 0.55 and 1.6.

## Limitations

The authors list reliance on off-the-shelf perception (VGGT, Grounding DINO, SAM, WiLoR) and the single-hand, single-image setting as limitations, and propose temporal and bimanual extensions. Under severe occlusion the full model can still show point scattering or boundary noise in occluded object regions. Transfer to in-the-wild images and hand-only datasets is shown only qualitatively.
