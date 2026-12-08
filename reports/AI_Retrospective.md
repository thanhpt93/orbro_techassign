# AI Usage Retrospective (Draft Template — Target: 300–500 Words)

> **[CANDIDATE INPUT REQUIRED]:** Expand and personalize every bracketed section below based on your own direct engineering experience across all completed phases before final submission. Keep the final retrospective between 300 and 500 words and include only verified experiences.

## 1. Where AI Helped Most
- In Stage 1, AI accelerated scaffolding the modular `src/fire_smoke/` package, YAML configuration hierarchy, read-only dataset audit logic (SHA-256 + perceptual dHash leakage detection, video group inference), safe group-based splitting, and comprehensive pytest unit tests.
- *[Candidate input: add specific observations from Phases 04–12, e.g., debugging CUDA/VRAM bottlenecks, threshold trade-offs, or temporal smoothing edge cases.]*

## 2. Where Manual Verification & Engineering Judgment Were Critical
- Hardware inspection immediately revealed a mismatch between the assumed ~12 GB VRAM target and the actual local GPU (`NVIDIA GeForce GTX 1650`, 4 GB VRAM) as well as local Python `3.14.5` vs target `3.11`, requiring deliberate dependency and VRAM planning.
- Strict safety gates were needed so generic filenames (`frame_720.jpg`) were flagged as ambiguous rather than silently merged into one video group or randomly split across Train and Test.
- *[Candidate input: describe concrete mistakes caught during manual code review, dataset visual inspection, or metric verification.]*

## 3. Lessons Learned & Workflow Improvements
- *[Candidate input: reflect on what prompting, verification, or testing practices worked best and what you would change in future computer vision projects.]*
