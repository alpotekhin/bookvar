---
title: "Summᴺ: A Multi-Stage Summarization Framework for Long Input Dialogues and Documents"
type: source-note
status: canonical
source_language: en
last_verified: 2026-12-01
source_url: https://aclanthology.org/2022.acl-long.112/
authors: [Yusen Zhang, Ansong Ni, Ziming Mao, Chen Henry Wu, Chenguang Zhu, Budhaditya Deb, Ahmed H. Awadallah, Dragomir Radev, Rui Zhang]
year: 2022
---

Yusen Zhang et al., [ACL 2022 paper](https://aclanthology.org/2022.acl-long.112/).

[Sections 3.1–3.4 and Algorithm 1](https://aclanthology.org/2022.acl-long.112.pdf#page=3)
describe how to train a separate summarizer at each stage. The first
stage cuts the source between sentences to respect the input limit.
For each source segment it greedily selects sentences from the
reference summary by ROUGE-1. The reference supplies targets during
training, not extra text at inference. The intermediate outputs
are generated coarse summaries, not extracted sentences. The final
model learns to map their concatenation to the complete reference.

[Figure 1](https://aclanthology.org/2022.acl-long.112.pdf#page=2) is
reproduced in
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста#sum-long-documents|the summarization chapter]]
under the [ACL Anthology's CC BY 4.0 policy](https://aclanthology.org/faq/copyright/).
The chapter's repair log is an example of a detail that can be lost when
an intermediate summary is the only input to the next stage.
