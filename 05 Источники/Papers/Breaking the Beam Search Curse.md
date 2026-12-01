---
title: "Breaking the Beam Search Curse: A Study of (Re-)Scoring Methods and Stopping Criteria for Neural Machine Translation"
type: source-note
status: canonical
last_verified: 2026-12-01
source_url: https://aclanthology.org/D18-1342/
authors: [Yilin Yang, Liang Huang, Mingbo Ma]
year: 2018
---

На [рис. 1](https://aclanthology.org/D18-1342.pdf#page=2)
при стандартном поиске китайско-английской модели расширение луча
сопровождается снижением BLEU и отношения длины перевода
к длине эталона. Рисунок относится к валидационному набору.
В §3 авторы сопоставляют это с тем, на каких позициях появляются
варианты с `<eos>`. В следующих экспериментах они отдельно меняют
оценку кандидата и критерий останова; кривая рис. 1 не относится
ко всем вариантам поиска лучом.

График без изменений переиспользован в
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод#mt-beam-length|главе о машинном переводе]]
по [CC BY 4.0](https://aclanthology.org/faq/copyright/).
