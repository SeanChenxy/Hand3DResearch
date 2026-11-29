# Grasping the Future: Joint 3D Hand-Object Forecasting from Internet Videos

**Authors:** Rustin Soraki, Matthew Wallingford, Ryan Aby, Brandon Chee, Jason Ren, Ali Farhadi, Homanga Bharadhwaj, Roozbeh Mottaghi  
**Date:** 2026-11-09  
**Identifier:** [arXiv:2611.12879](https://arxiv.org/abs/2611.12879)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2611.12879v1).  

## Summary

Grasping-the-Future is one generative model of joint 3D hand-object motion (wrist pose, MANO finger articulation, and rigid object pose) that handles forecasting, hand-to-object and object-to-hand prediction, goal-conditioned generation, and temporal infilling through masked spatiotemporal completion with flow matching. The model adds hand-object relation tokens, an attachment loss during contact, and an energy-score loss over sampled trajectories, and it reads scene context from a point cloud with DINOv3 features encoded by LitePT. Training data combines eight annotated hand-object datasets with 62,562 trajectories extracted from internet videos by a pipeline built on SAM 3, WiLoR, SAM 3D, MoGe, MegaSaM, and CoTracker3 followed by joint geometric optimization and verification. Under the energy score it is 16 to 37% better than the best released forecasters, predicting object motion from hand motion gives 63% lower final error than rigid attachment, and 73.8% of forecasts are reproduced by simulated robot hands after SPIDER retargeting.

## Background and Problem

Anticipating an interaction requires predicting how the hand and the object will move together while keeping the grasp intact. Image-based predictions such as generated videos leave relative depth and contact ambiguous, while 3D predictions make the spatial relations explicit and can be retargeted to robots. Prior forecasters predict hand trajectories, object poses, or point tracks separately, and annotated 3D hand-object datasets cover few objects and environments. The task is, given a partially observed 3D trajectory of up to two hands and one rigid object plus static context (object mesh and scale, hand shape, gravity, scene point cloud), to sample the unobserved hand and object states.

## Method

Each five-second window is a token grid with one column per frame and five rows: the two hand states, the object state, and two relation tokens that store the wrist pose in object coordinates and the five fingertip-to-surface distances. Poses are re-expressed in the camera frame of the present frame and centred on the interaction. A temporal-difference encoding stores the first pose and then per-channel normalized velocities. A random observation mask selects which cells are visible, so one model learns all tasks. A 12-block transformer with row, column, and full-grid attention reads context tokens (a Uni3D object-mesh encoding and a LitePT scene encoding with DINOv3 features) and a per-sample confidence that separates annotated from extracted data; it is trained with flow matching on masked cells and sampled with 10 Euler steps. Losses on decoded trajectories add an attachment term on frames with fingertip contact and an energy score over three sampled trajectories, which rewards both accuracy and diversity.

The extraction pipeline uses Molmo 2 to find manipulation clips in Action100M and locate the object, SAM 3 to track its mask, WiLoR for MANO hands, SAM 3D for object meshes and poses, MoGe for metric depth, and MegaSaM for camera motion. CoTracker3 tracks lifted to 3D give a rigid object trajectory through robust bundle adjustment, followed by joint hand-object refinement with mask, contact, penetration, and smoothness terms, a learned depth-bias correction, and checks on image agreement, contact, penetration, temporal consistency, object size, and VLM-verified object identity. About 12% of candidate clips survive.

## Contributions

- A unified generative model of 3D hand-object motion covering forecasting, cross-entity prediction, goal-conditioned generation, and temporal completion through one masking formulation.
- A scalable pipeline that reconstructs temporally aligned hand-object trajectories from internet videos for use as supervision.
- Explicit hand-object relation tokens and contact constraints in trajectory generation, evaluated through retargeting to simulated robot hands.

## Experimental Setup

Training uses 74,312 trajectories (134,661 windows), of which 62,562 trajectories come from internet videos and the rest from eight annotated datasets including DexYCB, HOT3D, TACO, OakInk2, HO3D, and H2O. Evaluation covers seven tasks on 331 unseen windows (256 annotated, 75 internet, where extracted trajectories act as references). Metrics are wrist and object-centre ADE and FDE (or mid-gap error when the final pose is given) for a single sample, the energy score over 20 samples, best of 20, and the rate at which the reference lies inside the sample set (ideally 95%). Baselines are stay-put, constant velocity, interpolation, rigid carry, and released forecasters (USST, ForeHand4D, EgoH4, Uni-Hand, ObjectForesight, MotionForesight, General Flow, MolmoMotion); a motion-capture-only variant isolates the internet data. Retargeting to simulated XHands is tested on 103 trajectories.

## Results

- Cross-entity prediction: a single sample has 46% lower object FDE and 37% lower hand FDE than rigid carry; under the energy score the model is 30 to 68% better than the best baseline in every task column, and 9 to 44% better even when baselines are given the same spread.
- Released forecasters: energy-score ADE and FDE are 16 to 37% lower than ForeHand4D for wrists and ObjectForesight for objects; single-sample wrist ADE and FDE are 13 to 16% lower than USST, while MotionForesight has slightly lower single-sample object error because it barely moves the object.
- Internet data: compared with motion-capture-only training, single-sample forecasting FDE drops by 8% for objects and 15% for hands, and the reference falls inside the samples in 76 to 88% of windows versus 46 to 75%.
- Retargeting success is 14.6% kinematic, 43.7% with grasp preparation, and 73.8% with SPIDER dynamic retargeting.
- Reconstruction: on third-person DexYCB the extracted hands reach 10.3 mm error versus 96.6 mm for HOPformer, and are close to it on egocentric HOT3D (55.0 versus 52.2 mm).

## Limitations

The authors note that errors of the pretrained extraction models enter the training data: MoGe single-image depth can place hands and objects at the wrong distance, so extracted motions are slightly short; WiLoR loses occluded fingers and sometimes mistakes hand-shaped objects for hands; SAM 3D can flip object orientation between frames and often fails on thin objects; and MegaSaM can report spurious camera motion on tripod shots. Most candidate clips are rejected only after all models and per-clip optimization have run, so extraction is compute-heavy. Internet-video references are less accurate than annotations, especially in depth.
