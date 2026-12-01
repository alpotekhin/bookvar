---
title: Margin-based Parallel Corpus Mining with Multilingual Sentence Embeddings
type: source-note
status: canonical
last_verified: 2026-12-01
source_url: https://aclanthology.org/P19-1309/
authors: [Mikel Artetxe, Holger Schwenk]
year: 2019
---

В [§3.1](https://aclanthology.org/P19-1309.pdf#page=3) авторы
сравнивают косинус пары с обычным косинусом её ближайших соседей
в обоих направлениях. В варианте ratio оценку делят на среднее
этих двух средних. Это меняет порядок кандидатов, если два
предложения находятся в областях разной плотности. Порог
выбирают для набора данных: высокая оценка сама по себе
не гарантирует, что в паре совпали числа, смысл или отрицание.

[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод#mt-bitext-margin|Расчёт в главе о машинном переводе]].
