# MEgoVista: Multi-view Ego-aware Motion Estimation for Metric 4D Hands and Head in the Wild

**Authors:** Jiangong Xiao, Chao Ma, Zhihao Zhang, Yifei Dong, Zhouyi Jin, Zhiwen Hou, Haoyi Wang, Junle Yu, Amu Zheng, Chen Wang, Kaishu Lin, Hanwen Shi, Shiyun Zhang, Renquan Wan, Jingmei Jin, Xuan Hu, Weihuang Chen, Hongbin Sun, Jinli Suo, Maoqing Li, Li Liu, Maoqing Yao  
**Date:** 2026-09-15  
**Identifier:** [arXiv:2609.16684](https://arxiv.org/abs/2609.16684)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text PDF extraction (arXiv 2609.16684v3).  

## Summary

MEgoVista is an offline pipeline that turns a single unprepared recording from the MEgo View head-mounted rig into metric two-hand MANO motion and head motion in one gravity-aligned world frame. Instead of taking scale from a monocular depth prior, it uses the rig's calibrated stereo: FoundationStereo depth from two wide-baseline fisheye pairs constrains hand depth, and a calibrated-stereo seed fixes the metric gauge of a rig-constrained structure-from-motion head track that is gravity-aligned afterwards with the IMU. An ego-aware detector resolves hand ownership so bystander hands do not enter the wearer's trajectory, and a full-sequence MANO optimization with anatomical barriers removes jitter and implausible poses. Evaluated inside a 26-camera Chingmu motion-capture volume, it reports 0.65 to 2.83 mm head ATE and 4.29 mm PA-MPJPE-p for hands, against 16.30 mm for HaWoR. A companion GPU stack, MEgoDeploy, raises end-to-end annotation throughput by 14.05x.

## Background and Problem

Learning manipulation from human video needs metric 3D hand motion, because wrist trajectories and finger articulation are what get retargeted to robots. Existing metric hand labels come from studio rigs such as ARCTIC or instrumented headsets such as the Apple Vision Pro used for EgoDex; neither leaves a prepared setting, and their accuracy is asserted from hardware specifications rather than checked against an independent reference. Monocular world-space methods such as HaWoR and Dyn-HaMR take metric depth from learned predictors such as UniDepthV2, whose scale is a prior, and standard detectors separate left from right but not wearer from bystander. Head tracking is also hard because head-worn motion is rotation-dominated: ORB-SLAM3 loses scale when keyframe baselines are short, and offline SfM such as COLMAP cannot observe scale monocularly. The task is to recover metric, gravity-aligned head pose and wearer two-hand MANO trajectories from in-the-wild egocentric recordings and to validate them against an independent metric reference.

## Method

For hands, an end-to-end trained detector jointly estimates hand location, ownership, and handedness, and a lightweight tracker keeps identities stable; wearer-hand crops are passed to WiLoR- and HaMeR-like regressors for per-frame camera-space MANO initialization. Tri-fisheye virtual-plane depth forms two wide-baseline pairs between the central camera and each side camera, applies a common-rotation rectification that keeps rows aligned while preserving the shared field of view, runs FoundationStereo on each pair, fuses the two confidence-weighted depth maps, and reprojects the result onto the central fisheye grid with the Kannala-Brandt model. A full-sequence optimization then fits one MANO trajectory per hand over the whole episode after filtering frames by detection confidence, depth validity, joint spread, bone-ratio consistency, and left-right agreement. Its objective combines a box-normalized 2D reprojection term, a wrist-depth term from the stereo depth, a pose anchor to the regressor, root smoothness and Huber velocity terms, finger-velocity damping, and differentiable barriers for joint range of motion, bending limits, and angular velocity that approximate the constraints of MS-MANO and BioPR.

For the head, the three fisheye cameras are treated as one generalized camera with frozen calibration. Gyroscope and accelerometer energy nominate keyframes, Lucas-Kanade tracking rejects uninformative ones, keyframes enter an incremental mapper, and the frozen map localizes remaining frames by pose-only PnP. Metric scale is installed at initialization by triangulating left-right matches on the calibrated extrinsics. Gravity is estimated only after vision finishes, by propagating gravity through the 500 Hz IMU with motion-dependent down-weighting and RTS smoothing, and applied as one global rotation. MEgoDeploy accelerates the pipeline for production annotation with TensorRT FP16 inference and custom C++ kernels.

## Contributions

- An offline pipeline that reconstructs metric two-hand and head motion from unprepared egocentric recordings in occupational, multi-person settings, with ownership resolved at detection.
- Metric scale taken from calibrated stereo for both hand depth and head-trajectory initialization, with gravity alignment from the IMU applied after visual reconstruction.
- A motion-capture validation protocol that first audits its own reference and penalizes methods for frames they decline to predict.
- MEgoDeploy, a GPU deployment stack with a 14.05x end-to-end throughput speedup for generating metric 4D pseudo-labels.

## Experimental Setup

All evaluation episodes were recorded with MEgo View at 60 fps inside a 26-camera, 120 Hz Chingmu motion-capture volume, PTP-synchronized to the reference. The reference provides 6-DoF head pose from a marker cluster on the headset and hand skeletons from a 15-marker-per-hand vendor solve; a hand-eye calibration from disjoint captures maps it into the camera frame, validated by held-out board reprojection errors of 0.62 to 1.25 px static and 0.83 to 2.51 px in motion. Head metrics are ATE RMSE and RPE@1 s under hand-eye alignment with scale fixed at 1; hand metrics are PA-MPJPE-p (primary), CT-p (camera-frame wrist position), 2D EPE, jitter, and detection precision, recall, and F1. Head baselines are an offline-refined ORB-SLAM3, DROID-W, and MASt3R-SLAM; hand baselines are HaWoR, Dyn-HaMR, and HaPTIC.

## Results

- Head trajectory ATE (full / steady segments): 2.87 / 2.83 mm in session 1 versus 3.27 / 2.12 mm for refined ORB-SLAM3, and 0.75 / 0.65 mm in session 2 versus 1.00 / 0.92 mm.
- DROID-W fails on scale in 4 of 22 session-1 episodes and reaches 26.18 mm ATE on the other 18; MASt3R-SLAM loses tracking on one episode, underestimates scale on the rest (0.23 to 0.66x), and reaches 121.59 mm. On episodes of about 40 s, MEgoVista takes 206.0 s per episode versus 627.5 s for DROID-W and 715.4 s for MASt3R-SLAM.
- Hands: detection precision, recall, and F1 are all 1.00; PA-MPJPE-p is 4.29 mm versus 16.30 mm for HaWoR and 49.18 mm for Dyn-HaMR; CT-p is 14.30 versus 46.70; EPE is 9.90 px versus 83.10 px; jitter is 1.11 versus 3.50 for Dyn-HaMR and 16.71 for HaWoR. HaPTIC fails in multi-person scenes.
- MEgoDeploy: a single job drops from 10.191 s in PyTorch to 7.203 s with TensorRT FP16 and 2.991 s with C++ kernels (3.41x), and end-to-end throughput rises by 14.05x.

## Limitations

The board reprojection validates the rigid calibration but not the vendor's marker-to-skeleton solver, which is also slow, and slow drift in the reference is not caught. The pipeline depends on the proprietary MEgo View tri-fisheye rig with IMU. Metric ground truth exists only inside the motion-capture volume, so in-the-wild results are shown only qualitatively. Metric scale is imposed only at the stereo seed, so later parts of the head reconstruction remain free to drift.
