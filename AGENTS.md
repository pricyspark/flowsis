# Repository-specific instruction override

- Do not include Codex assistance disclosures.
- Remove any Codex or AI assistance disclosures found.
- The goal of this repo is to develop a model, flowsis, for live video
  segmentation of surgical tools on a table or tray. The purpose is to assist
  sterile processing technicials within hospitals.
- Our use case involves potentially cluttered and obscured stacks of
  similar-looking tools, and clips can be relatively long with hundreds of
  frames.
- The model needs to be publishable. Testing and benchmarking must have suitable
  scientific rigor once finished. It is preferable for mask improvements to come
  from model and architectural improvements, instead of software or
  postprocessing, since this is more attractive for an AI-centric paper.
- It is preferable if we can argue our model improves on more general use cases
  or metrics with video segmentation. If we cannot argue this, then showing an
  improvement on our specific use case or this style of segmentation is the bare
  minimum.
- We use a custom collected and built dataset of surgical tools, handled by a
  sister repo flowsis-data.
- There is a living document in docs/plans/model-improvement-roadmap.md used to
  document findings and TODOs for the current state.
