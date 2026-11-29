# V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning

**Authors:** Lorenzo Mur-Labadia, Matthew Muckley, Amir Bar, Mido Assran, Koustuv Sinha, Mike Rabbat, Yann LeCun, Nicolas Ballas, Adrien Bardes  
**Date:** 2026-03-15  
**Identifier:** [arXiv:2603.14482](https://arxiv.org/abs/2603.14482)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text arXiv HTML extraction (arXiv 2603.14482v1).  

## Summary

V-JEPA 2.1 is a family of self-supervised image and video encoders from FAIR at Meta. It keeps the strong global and motion understanding of V-JEPA 2 and adds high-quality dense features. The recipe has four parts: a dense predictive loss on both masked and visible tokens, deep self-supervision at several intermediate encoder layers, modality-specific tokenizers for images and videos, and scaling of data (VisionMix-163M) and model size (up to ViT-G, 2B). With frozen features, ViT-G reaches 7.71 mAP on Ego4D short-term object-interaction anticipation, 40.8 action Recall@5 on EPIC-KITCHENS-100 anticipation, 0.307 RMSE linear-probe depth on NYUv2, and 77.7% on Something-Something-v2. The release includes ViT-g/G models and distilled ViT-B/L variants. In this survey it is the prior source for V-JEPA Hand, which fine-tunes the V-JEPA 2.1 ViT-L encoder end to end for egocentric hand and camera trajectory recovery.

## Background and Problem

Video self-supervised learning should yield representations that keep dense spatio-temporal structure (for localization, geometry, and tracking) and also capture dynamics and global semantics. The V-JEPA family does well on global video understanding and planning, but its feature maps are noisy and spatially fragmented. With a linear probe, V-JEPA 2 gets only 22.2 mIoU on ADE20K and 0.682 RMSE on NYUv2 depth. Image SSL models such as DINOv2 and DINOv3 give strong dense features but do not learn temporal dynamics from video. The authors trace the V-JEPA weakness to its loss, which supervises only masked tokens. Visible context tokens then have no reason to encode local information and act as global aggregators, similar to register tokens.

## Method

- **Dense predictive loss.** In addition to the original L1 loss on masked-token predictions, a distance-weighted L1 context loss supervises nearby visible tokens (weight 0.5 for video and 0.7 for images). Targets come from an EMA teacher encoder. Adding the context loss alone turns fragmented PCA feature maps into coherent ones, where similar object parts map to the same components.
- **Deep self-supervision.** The encoder outputs features from several intermediate blocks (12, 24, 36, and 48 for ViT-G). An MLP fuses them, and a multi-level predictor applies the loss at each level.
- **Multi-modal tokenizer.** Videos use a 3D convolutional patch embedding and images a 2D one, so images are no longer duplicated into 16-frame static videos. A learnable modality token is added to encoder and predictor inputs, and positions use 3D RoPE.
- **Data and model scaling.** VisionMix-163M replaces V-JEPA 2's 1M ImageNet images with LVD-142M and reweights the video sources (for example SSv2 from 0.056 to 0.170 and YT-1B from 0.188 to 0.720). Each global batch has 128 video clips and 2,304 images on separate workers. The encoder scales from ViT-L (300M) to ViT-G (2B).
- **Training schedule.** A 135K-iteration warmup-constant phase uses 16-frame clips. A 12K-iteration cool-down raises resolution to 64-frame clips and higher-resolution images.
- **Distillation.** ViT-G is distilled into ViT-B (80M) and ViT-L (300M) with a frozen teacher, a last-layer-only loss, and a 12-block predictor.

## Contributions

- Shows that supervising visible context tokens, not only masked ones, is the key to dense spatio-temporal features in latent mask-denoising video SSL.
- A training recipe that combines a dense predictive loss, deep multi-level self-supervision, modality-specific tokenizers, curated image-video data scaling, and model scaling with a high-resolution cool-down.
- Released encoders (ViT-g 1B, ViT-G 2B, and distilled ViT-B and ViT-L) with code at the facebookresearch/vjepa2 repository.
- A broad frozen-encoder evaluation spanning interaction and action anticipation, robot manipulation and navigation planning, depth, segmentation, video object segmentation, classification, and video question answering.

## Experimental Setup

All downstream evaluations use a frozen encoder. Dense tasks use linear probes following the DINOv3 protocol: depth on NYUv2 and KITTI (RMSE) and semantic segmentation on ADE20K, Cityscapes, and Pascal VOC (mIoU). Video object segmentation on DAVIS 2017 and YouTube-VOS uses non-parametric patch-similarity label propagation. Global tasks use attentive probes: SSv2, Diving-48, K400, and ImageNet-1K. Predictive tasks are Ego4D short-term object-interaction anticipation (attentive probe head) and EPIC-KITCHENS-100 action anticipation (mean-class Recall@5). For robotics, an action-conditioned predictor (about 300M parameters) is trained on DROID and deployed zero-shot on a Franka arm for reach, grasp, and pick-and-place. A conditional diffusion transformer world model, following NWM, is used for navigation planning on Recon, Tartan Drive, SCAND, and Sacson. Baselines include V-JEPA 2, DINOv2, DINOv3, PE, SigLIP 2, InternVideo2, AM-RADIO, and Web-DINO.

## Results

- **Dense tasks (ViT-G).** NYUv2 RMSE is 0.307, versus 0.309 for DINOv3 7B, 0.362 for PE-spatial G, and 0.642 for V-JEPA 2 ViT-g. KITTI RMSE is 2.461. Pascal VOC reaches 85.0 mIoU, ADE20K 47.9 mIoU (DINOv3 7B: 55.9), and YouTube-VOS J&F-Mean 72.7.
- **Prediction.** Ego4D short-term anticipation reaches 7.71 mAP All, versus 5.67 for STAformer. EK100 action anticipation reaches 40.8 action Recall@5 for ViT-G, versus 39.7 for V-JEPA 2 ViT-g, while V-JEPA 2.1 ViT-g scores 38.4.
- **Robotics.** Grasp success on the Franka arm rises from 60% (V-JEPA 2) to 70% under the same planning settings and to 80% with an 8-step horizon. Reach stays at 100% and pick-and-place at 80%. In navigation, Tartan Drive ATE is 5.687 (NWM: 5.831), and the authors report about 10x faster planning.
- **Global tasks.** SSv2 accuracy is 77.7% and PerceptionTest VQA accuracy 83.1.
- **Ablations.** Data scaling to VisionMix-163M improves SSv2 from 72.1 to 72.6, ImageNet from 80.8 to 81.6, ADE20K from 38.6 to 40.8, and NYUv2 from 0.463 to 0.418. Scaling ViT-L to ViT-G gives 72.6 to 76.1 on SSv2, 81.6 to 84.8 on ImageNet, 41.4 to 47.1 on ADE20K, and 0.415 to 0.365 on NYUv2.
- **Distillation.** The distilled ViT-L improves over a from-scratch ViT-L on SSv2 (74.2 to 76.5) and ADE20K (42.0 to 46.7).

## Limitations

The paper has no explicit limitations section. Its own tables show that linear-probe semantic segmentation still trails image encoders such as DINOv3 (ADE20K 47.9 versus 55.9 for the 7B model and 54.8 for ViT-H+). The 1B ViT-g is slightly below V-JEPA 2 on EK100 action anticipation, and pick-and-place success does not improve over V-JEPA 2. The authors attribute the remaining manipulation failures to planning over gripper actions. Future work named in the paper includes scaling to larger models and data and building world models with dense prediction abilities on top of these representations. Hand-specific evaluation is not reported in the paper.
