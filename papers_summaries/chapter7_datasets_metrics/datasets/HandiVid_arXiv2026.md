# HandiVid: A High-Quality Dataset for Hand-Driven Interactive Video Generation

**Authors:** Chaoyang Zhang, Shaohao Rui, Xiaofeng Mao, Yuanxun Xu, Haoyuan Xia, Xiaohong Liu, Qinghe Du, Weijie Ma  
**Date:** 2026-11-22  
**Identifier:** [arXiv:2611.29693](https://arxiv.org/abs/2611.29693)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text arXiv HTML extraction (arXiv 2611.29693v1).  

## Summary

HandiVid is a dataset of about 200K egocentric hand-object interaction clips for training video generators controlled by hand and camera motion. Each clip comes with per-frame MANO parameters, frame-aligned hand mesh renderings, metric camera trajectories, scene and activity labels, and long and short interaction descriptions. The clips come from public datasets (160K, 80%), online videos (20K, 10%), and MiniMax-H3 synthetic videos (20K, 10%). They pass through a unified pipeline of quality filtering, SAM 3-assisted hand detection completion, WiLoR reconstruction, ViPE camera estimation, VLM interaction verification, and inverse-frequency diversity sampling. A MiniMax-H3 generator trained on HandiVid beats one trained on ARCTIC on all nine metrics, both in-domain and on unseen H2O and TACO clips.

## Background and Motivation

Hand-driven world models such as Hand2World and Generated Reality need interaction videos paired with reliable hand and camera conditions. Activity datasets (Ego4D, EPIC-KITCHENS-100) are diverse but lack consistent 3D hand and camera labels. HOI capture datasets (ARCTIC, H2O, TACO) have precise geometry but limited settings and objects. Larger manipulation sets (EgoDex, Open-AoE) have action boundaries that do not match short generation clips. Generation-oriented sets such as EgoVid-5M lack native 3D hands, and HandsOnWorld's EgoVid-Pro selects interactions by action-word matching, which admits hovering hands or static objects. The authors argue that purposeful manipulation must be verified explicitly from video content.

## Dataset Construction

- **Sources.** Open-AoE, HOI4D, TACO, EgoDex, HOT3D, H2O, Ego4D, EPIC-KITCHENS-100, CaptainCook4D, and ARCTIC (egocentric views only), plus online videos and MiniMax-H3 synthetic videos. Source videos must be at least 720p and 24 fps and longer than 200 frames.
- **Preprocessing.** OmniShotCut detects shot boundaries. Fixed 125- or 240-frame clips at 24 fps start from the sharpest frame by Laplacian variance and are re-encoded with a shorter side of 768 px. The darkest and brightest 5% of clips by luminance are dropped, and only the top 80% by COVER score (technical plus aesthetic plus semantic) are kept. PaddleOCR-detected subtitles are cropped out.
- **Hand annotation.** The WiLoR detector, followed by overlap and temporal checks, discards clips with valid hands in fewer than 50% of frames. Short gaps are interpolated, and SAM 3 prompted with "hand" in a local region recovers the remaining missed boxes. Clips below 90% coverage after completion are dropped. WiLoR then estimates MANO parameters, which are temporally smoothed and rendered with nvdiffrast against a black background.
- **Camera annotation.** NVIDIA ViPE estimates per-frame poses and intrinsics, with GeoCalib initialization and MoGe-2 metric depth priors. The dilated complement of the rendered hand masks replaces ViPE's Grounding DINO and SAM dynamic masking. Clips are rejected for translation jumps over 5 times the local mean, inter-frame rotations over 60 degrees, or relative rotations over 100 degrees within about 1.2 s.
- **Semantics and verification.** Qwen3.8-Flash-Next served through vLLM assigns scene and activity labels and writes long descriptions (mostly 110 to 160 words) in the MiniMax-H3 prompt format and short descriptions (30 to 60 words), excluding camera motion. The same model, given one frame per 25, verifies an egocentric view, that only the camera wearer's hands are visible, and observable manipulation. Uncertain clips are discarded.
- **Balancing and statistics.** Inverse-frequency sampling is applied to scene and activity labels. Homes, kitchens, and workspaces make up 25.3%, 22.8%, and 22.3% of clips, and object sorting is the largest activity at 17.7%. Median mean camera angular speed is 5.18 deg/s (95th percentile 22.2 deg/s), and COVER scores are shifted higher than EgoDex.

## Evaluation Protocol

Annotation quality is checked manually on 500 random clips for category labels, MANO overlay alignment, and interaction validity. For downstream use, a full-sequence generator built on pretrained MiniMax-H3 is conditioned on the first frame, the description, VAE-encoded hand renderings, and camera poses through PRoPE, and trained on 124-frame sequences. Models trained on ARCTIC only and on HandiVid are compared on a 100-clip checkpoint set, a 200-clip comparison set, and 20 clips each from H2O and TACO, which are held out of HandiVid training. All evaluation scenes are disjoint from training. Metrics are FVD, PSNR, LPIPS, SSIM, weighted CLIP, VBench subject and background consistency, MANO Dice (projected hand silhouette overlap), and Cam-BG (background motion agreement).

## Findings and Analysis

Over 92% of sampled clips have both labels correct, the MANO pass rate is 95%, and all 500 clips contain valid interactions. SAM 3 recovers hand boxes in 13.07% of processed videos, which corresponds to 0.49% (left) and 0.42% (right) of all analyzed frames.

| Eval set | Train data | FVD | PSNR | LPIPS | MANO Dice | Cam-BG |
|---|---|---|---|---|---|---|
| 200-clip | ARCTIC | 554.81 | 18.14 | 0.2850 | 87.06 | 48.10 |
| 200-clip | HandiVid | 358.55 | 21.21 | 0.2057 | 92.74 | 64.91 |
| H2O | ARCTIC | 1051.83 | 18.79 | 0.2556 | 91.79 | 50.23 |
| H2O | HandiVid | 670.55 | 21.13 | 0.1748 | 93.75 | 59.09 |
| TACO | ARCTIC | 1024.00 | 18.20 | 0.3686 | 91.44 | 49.53 |
| TACO | HandiVid | 532.31 | 20.25 | 0.2773 | 92.51 | 71.96 |

HandiVid wins on all nine metrics in every setting. Across checkpoints from step 50 to 2,000, FVD falls from 521.25 to 409.63 and MANO Dice and Cam-BG rise by 7.03 and 8.49 points. Qualitatively, the HandiVid model better preserves tool details, grip configurations, and relative hand-object positions.

## Contributions

- A 200K-clip egocentric interaction dataset with aligned 3D hand, camera, and language conditions for controllable video generation.
- A unified multi-source filtering and annotation pipeline with SAM 3 hand-detection completion, hand-mask-guided camera estimation, VLM interaction verification, and scene and activity balancing.
- Annotation-quality checks and generation experiments showing gains over ARCTIC training that carry over to unseen sources.

## Limitations

The authors note remaining annotation errors in hand reconstruction and camera estimation, particularly under occlusion and rapid motion. Hand labels are WiLoR pseudo-labels rather than captured ground truth, and 10% of clips are synthetic MiniMax-H3 videos. The generation comparison uses a single backbone against an ARCTIC-only baseline, with evaluation sets of 200 clips or fewer. The paper lists a Hugging Face dataset page and states that the dataset and annotation pipeline will be released.
