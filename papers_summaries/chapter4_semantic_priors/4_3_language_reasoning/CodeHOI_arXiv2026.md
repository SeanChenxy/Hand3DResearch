# CodeHOI: Code with Agents for Physically Plausible 4D Hand-Object Interaction

**Authors:** Seonghwan Park, Inho Chang, Min-Gyu Park  
**Date:** 2026-11-24  
**Identifier:** [arXiv:2611.31976](https://arxiv.org/abs/2611.31976)  
**Zotero item:** No record found in the Zotero library; identity verified against arXiv metadata.  
**Evidence status:** No Zotero record; verified against full-text arXiv HTML extraction (arXiv 2611.31976v1).  

## Summary

CodeHOI is an agentic framework in which LLM coding agents write a 4D hand-object interaction as an executable program, covering both reconstruction from video and generation from an image, a 3D scene, or text. An Object Agent builds each object at metric scale with named parts, joints, a kind of matter, and material parameters. An HOI Agent plans contacts, fits MANO hands to them, and simulates each object with an established solver (MPM, FEM, FLIP, or XPBD in Warp) with the hands as kinematic colliders. An Evaluator Agent then checks the result with deterministic physical measurements and a render-based critic. The paper also introduces CodeHOI-Bench with 100 tasks across rigid, deformable, co-dimensional, and flowing matter, compares four frontier-model backbones on it, and transfers results to robot hands in the Genesis engine.

## Background and Problem

Data-driven HOI reconstruction and generation methods ignore physics and mostly cover rigid or articulated objects, while simulator-in-the-loop methods handle deformable objects with a single material model driven by tracked hands. Interaction with liquids, grains, and cloth is largely unexplored. Coding agents already write programs for 3D scenes, articulated objects, and dynamic events and can verify them by running the code, but none of them models the hand, whose contact drives the interaction. The paper asks whether an agent can write physically plausible HOI as a program in which hands act only through contact and each object responds according to its material.

## Method

The program outputs per-frame object meshes, MANO hands, a camera, and a render; hand size is fixed so agents cannot shrink hands to avoid collisions. Each of the three stages is a closed generator-evaluator loop with at most three revisions that stops early after two rounds without improvement. The Object Agent writes one procedural modeling program per object, choosing rigid, deformable, co-dimensional, or flowing matter and initializing material parameters in physical units from presets; an object critic compares renders from all sides and at joint limits with the input.

The HOI Agent plans which named parts each hand should touch or avoid, splits the motion into goal steps, prescribes finger and palm positions over time, and fits MANO hands to them with smooth, anatomically valid motion followed by a grasp refinement that removes penetration. In reconstruction, hands detected in the video initialize the fit. Rigid and articulated objects follow the grasping hand or rigid-body dynamics, and non-rigid matter is simulated with MPM for elastoplastic and granular matter, FEM for elastic solids, FLIP for liquids, and XPBD for cloth and rope. Solvers can be combined in one scene, with forces passing one way between them, and a result is accepted only if a replay reproduces it. The Evaluator's checker tests penetration, friction-cone support for carried objects, untouched motion, floating, hand validity, part roles, goals, and video agreement; the critic scores renders in a fresh context, and checker warnings cap its scores.

## Contributions

- An agentic framework for physically plausible 4D HOI that, according to the authors, is the first coding-agent approach to write the hands themselves and let their contact drive the interaction.
- CodeHOI-Bench, with 20 real-world reconstruction clips from seven HOI datasets and 80 generation tasks with hidden success conditions, balanced across four kinds of matter.
- A demonstration that results transfer, with minor adjustments, to dexterous robot hands in an independent physics engine.

## Experimental Setup

Reconstruction metrics are MANO joint error, acceleration error, object Chamfer distance, MRRPE, contact F1, Chamfer distance and point-track drift for non-rigid matter, silhouette IoU in input or held-out views, volume change, containment of poured matter, and penetration depth. Generation metrics are success rate (all hidden conditions met with no physical violation), fraction of conditions met, the worst physical-check score, and Elo from blind pairwise visual comparisons judged by Claude Opus 5.5 in both presentation orders. Since no prior method covers all four kinds of matter, the comparison is between backbones: Claude Opus 5.5, Claude Sonnet 5.5, GPT-6 Astra, and GPT-6.1 Sol, each run once per task at high reasoning effort in its provider's agent framework with one GPU and no web access.

## Results

- Reconstruction: GPT-6.1 Sol leads 12 of 18 metrics. Rigid-clip hand MJE ranges from 26.0 to 29.1 mm across backbones, contact F1 stays at or below 0.48, and penetration stays within 1.0 mm.
- Flowing matter is the hardest reconstruction case: containment of poured matter is at most 21.4% for every backbone.
- Generation success rate on rigid tasks is 65.0 to 90.0% versus 40.0 to 80.0% on non-rigid matter; GPT-6 Astra has the highest success rate on three of four kinds of matter (90.0% rigid, 70.0% deformable, 80.0% flowing), and Opus 5.5 leads co-dimensional tasks (60.0%).
- First-round results already solve 45.0 to 60.0% of generation tasks, and revision adds 6.3 to 13.8 points at 1.7 to 1.8 times the output tokens.
- With each model acting as judge, both GPT backbones rank above both Claude backbones; self-preference is up to about 50 Elo, below the gap of at least 86 Elo between the model families.
- In Genesis, MANO motion retargeted to a 22-DoF SharpaWave hand on a Franka arm reproduces the written contacts with position control, with touched objects attached to the hand during grasps.

## Limitations

The authors state that CodeHOI targets physical plausibility rather than accuracy: materials start from presets and hands are kinematic, so results may differ from real interactions. Only four solvers are supported, and they interact in one direction only. Transfer to another simulator still needs adjustments such as attaching grasped objects, because position control cannot regulate grip force. From the setup, each backbone runs once per task, so run-to-run variance is not reported.
