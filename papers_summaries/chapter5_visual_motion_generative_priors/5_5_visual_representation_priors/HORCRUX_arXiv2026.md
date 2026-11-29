# Generalizable Feed-Forward 3D Hand-Object Reconstruction with Coarse-to-Fine Contact Estimation

**Authors:** Seonghwan Park, Yong-Hoon Kwon, Min-Gyu Park  
**Date:** 2026-11-24  
**Identifier:** [arXiv:2611.31812](https://arxiv.org/abs/2611.31812)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2611.31812v1).  

## Summary

HORCRUX is a feed-forward transformer that reconstructs one or two hands and a manipulated object from a single RGB image and estimates their contact. It tokenizes the scene with a frozen DINOv3 encoder, each hand crop with the frozen HaMeR encoder, and the object with the internal features of the frozen object-pose foundation model PoseGAM computed from a given or image-reconstructed mesh, and a shared transformer reasons jointly over all tokens. Contact is predicted per joint from latent tokens and then resolved over 103 finer hand regions using signed distances from the reconstruction, separating palmar from dorsal contact. Across seven benchmarks it gives the best object and hand pose among joint estimators, and its margin over them grows on unseen objects (object AUC 93.29 versus 40.50 for SemiHand on OakInk).

## Background and Problem

Joint feed-forward hand-object estimators such as SemiHand, HFL-Net, and UniHOPE rely on knowledge of their training objects and generalize poorly to unseen ones. Composing separate hand and object foundation models handles unseen objects given a mesh but estimates poses independently, which can leave the object out of the grasp. Contact is usually either an auxiliary signal or predicted by dedicated image-only estimators such as HACO, which lack the explicit geometry needed to localize contact on the correct side of a finger. The paper asks for one model that generalizes to unseen objects and localizes contact precisely on the hand surface.

## Method

Inputs are the image, crops of detected hands, and an object mesh. Scene tokens come from DINOv3, crop tokens from the HaMeR hand encoder, and an object token from PoseGAM, which renders reference views of the mesh and aggregates them with the image; PoseGAM's decoded pose degrades under hand occlusion, but its features still encode object geometry. All encoders stay frozen, and learnable projections map their features into a shared sequence with one learnable token per hand. Global self-attention blocks process the sequence, and a missing hand contributes no tokens, so the same model handles one and two hands. Heads predict MANO pose, shape, and translation per hand, plus object rotation and a translation offset from the grasping hand, which keeps the object aligned even when absolute hand translation is wrong. A coarse head predicts contact for the 21 joints.

The fine head is a one-layer transformer over 103 hand regions. Each region token combines coarse contact with summaries (such as minimum and mean) of the signed distances from the region's reconstructed vertices to the object mesh, and the head outputs region contact plus an auxiliary signed distance. Training has two stages: the projections, transformer, pose heads, and coarse head are trained first with MANO, object-point, relative-translation, and class-balanced contact losses; the fine head is then trained on top of the frozen model. A variant trained on the union of all training splits is also reported.

## Contributions

- A unified feed-forward transformer over frozen foundation features that generalizes to unseen objects with given or image-reconstructed meshes and handles one or two hands.
- Coarse-to-fine contact estimation that resolves per-joint latent contact over finer hand regions using reconstructed geometry, without a separate contact estimator.
- Evaluation the authors describe as covering seven benchmarks, built from DexYCB, HO3Dv2, OakInk, HOI4D, H2O, and OakInk2 in in-domain and cross-dataset settings, plus tests with SAM 3D and Hunyuan3D 2.1 meshes.

## Experimental Setup

One-hand in-domain evaluation uses the grasping frames of DexYCB s0 and HO3Dv2; DexYCB-trained models are tested without retraining on HO3Dv2, OakInk, and HOI4D. Two-hand evaluation uses H2O and a sequence-level OakInk2 split, with cross-dataset swaps. Metrics are MJE, VPE, and their Procrustes-aligned versions; object AUC of ADD-0.5D; simulation displacement, intersection volume, and contact deviation (CDev); MRRPE; and joint- and region-level contact F1 under HACO's 1 cm rule and a stricter 3 mm rule. Baselines are hand estimators paired with MegaPose, object estimators (MegaPose, GigaPose, FoundPose, PoseGAM) paired with H2ONet, joint estimators (SemiHand, HFL-Net, UniHOPE), retrained bimanual methods (ArcticNet-SF, HOPformer), and HACO for contact.

## Results

- DexYCB: object AUC 92.88 versus 82.63 for SemiHand and 84.20 for MegaPose; MJE 10.12 mm and PA-MJE 4.95 mm; CDev 9.97 versus at least 42.44 for every baseline.
- HO3D: MJE 23.93 mm versus 26.23 for UniHOPE; object AUC 87.35, which trails zero-shot object estimators (up to 96.42) but exceeds the best joint estimator (78.43, HFL-Net).
- Two hands: object AUC 65.22 on OakInk2 and 97.95 on H2O versus 52.45 and 84.06 for HOPformer; OakInk2 MJE 14.29 versus 31.73.
- Unseen objects: object AUC 93.29 on OakInk and 67.68 on HOI4D versus 40.50 and 15.57 for SemiHand; on HO3D, whose objects appear in DexYCB, the gap is 88.75 versus 86.81.
- Contact: joint-level F1@3mm 74.97 on DexYCB and 73.62 on OakInk versus 68.09 and 59.15 for HACO. Adding region distances gives the best region F1 in three of four settings.
- With SAM 3D or Hunyuan3D 2.1 meshes on 500 OakInk frames, PA-MJE changes by at most 0.07 mm, while object Chamfer distance rises from 19.01 to 27.04 and 45.20.

## Limitations

The authors state that HORCRUX needs an object mesh as input, that accuracy may drop on objects and scenes far from the training distribution, and that it inherits the resolution and pretraining biases of its frozen foundation encoders. From the method, it works on single images and depends on an external hand detector for crops.
