# DimHand: A Large-Scale Benchmark for Hand Pose Estimation under Dynamic Low-Light Conditions

**Authors:** Hanling Zhan, Pengfei Ren, Haoyang Zhang, Xinyi Wang, Liang Xie, Erwei Yin  
**Date:** 2026-11-10  
**Identifier:** [DOI:10.1145/3767308.3835262](https://doi.org/10.1145/3767308.3835262)  
**Zotero item:** No record found in the Zotero library; identity verified against ACM metadata.  
**Evidence status:** No Zotero record; abstract plus supplementary material only (the ACM full-text PDF was not accessible). Main-paper results tables were not available, so headline benchmark numbers are not reported here.  

## Summary

DimHand is a multi-view RGB-D dataset for 3D hand pose estimation in dynamic low light, published at ACM MM 2026 (pp. 14090-14099). It contains 745,280 frames from 15 subjects performing 15 continuous gesture sequences, captured by 5 synchronized Intel RealSense D415i cameras under illumination from 0.1 to 10 lux, with 3D joint, MANO, and mesh annotations. The authors also propose DimNet, an end-to-end low-light baseline that combines an Illumination Adaptation Enhancer, a Kinematic Prior Codebook (KPC), Spatial-Semantic Projection (SSP), and iterative refinement. According to the abstract, DimNet outperforms state-of-the-art methods, particularly on unseen dynamic motions.

## Background and Motivation

RGB-based 3D hand pose estimation works well in controlled lighting but degrades under extreme low light, where low signal-to-noise ratio and missing visual cues also make it hard to annotate 3D motion from RGB. Existing low-light pose datasets are small or static. On the project-page comparison, low-light human pose sets have 100 to 17.1K frames, and LLHands has 120K frames of static poses at 0.5, 1, and 2 lux without MANO labels. DimHand targets continuous motion under changing illumination with MANO-level labels.

## Dataset Construction

- **Capture.** A multi-view, multi-modal rig with adjustable illumination records five synchronized RGB-D views between 0.1 and 10 lux. Data was collected in January 2026 from 15 subjects (9 male, 6 female), with the cameras restricted to the hand and forearm.
- **Gestures.** 15 continuous sequences fall into four types: Global (calibration with 6-DoF rotation and translation), Pose-oriented (finger counting, crossing, and interlocking with severe self-occlusion), Action-driven (bending, tapping, pinching, thumb taps, wiggling), and Composite (finger walking, snapping, thumb sliding, and spontaneous random gestures).
- **Annotation.** The pipeline decouples annotation from lighting by relying on the active infrared depth modality. A depth-only hand-center detector is trained with cross-modal supervision from YOLOv7 detections on paired well-lit RGB images, and multi-view depth-guided pose estimation then produces 3D joints and MANO parameters. The authors describe the pipeline as semi-automatic.
- **Release format.** Per subject, action, and camera, the dataset stores RGB and depth sequences, bounding-box centers, and camera parameters, plus joint, MANO, and mesh annotation files. It is distributed for non-commercial research use through an application form.

## Evaluation Protocol

The supplementary material reports results under a Cross-Action (CA) protocol in P-MPJPE and P-MPVPE (mm). The main paper defines a recommended train/test split, but its details were not available. Baselines include WiLoR and HaMeR applied directly to low-light input and after HVI low-light enhancement. Evaluation is computed only on frames where the hand was detected, so missed detections do not affect pose accuracy.

## Findings and Analysis

In the supplementary ablation under the CA protocol, a KPC codebook of K = 1024 gives the lowest error (7.75 mm P-MPJPE, 7.03 mm P-MPVPE), compared with 8.55/7.68 mm for K = 512 and 7.80/7.12 mm for K = 2048. ResNet-34 is reported as the best backbone trade-off against ResNet-18 and ResNet-50; the backbone numbers were not legible in the extracted table. t-SNE plots show that KPC turns entangled low-light features into compact clusters, which the authors read as avoiding representation collapse. In the qualitative results, WiLoR and HaMeR fail under finger self-occlusion and self-similarity, and HVI enhancement adds artifacts that cause further errors, including a flipped hand orientation for HaMeR. DimNet keeps a plausible hand structure in these cases. Main-paper quantitative comparisons are not reported in the evidence available here.

## Contributions

- An adjustable-illumination multi-view RGB-D capture system with a depth-guided annotation pipeline that is unaffected by lighting.
- DimHand, described as the first large-scale 3D hand pose dataset of continuous motion under dynamic low light (745,280 frames, 15 subjects, 15 gestures, 5 views, 0.1 to 10 lux) with joint and MANO labels.
- DimNet, a low-light hand pose baseline with kinematic codebook priors (KPC) and 2D-3D spatial-semantic projection (SSP).

## Limitations

The datasheet acknowledges lighting-induced noise, blur, occlusion, minor annotation errors, and redundant frames during held gestures. The capture is single-hand, has no objects, is limited to 15 subjects in a controlled studio, and evaluates only detected frames. The supplementary material does not include an explicit limitations section, and the main paper's discussion was not available.
