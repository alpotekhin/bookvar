---
title: Text summarization
description: "Sentence selection, summary generation, and factual consistency, worked through on one short report."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста.md"
translation_status: current
canonical_revision: "efeb66f6dd49658db1e69e3da7a1cdf8307348dc81a677fd88e11042263865b3"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
reference_terms:
  - label: "Text summarization tasks"
    anchor: sum-task
  - label: "Extractive summarization and BERTSum"
    anchor: sum-extractive
  - label: "Abstractive summarization and pointer-generators"
    anchor: sum-generation
  - label: "Measuring summary overlap with ROUGE"
    anchor: sum-rouge
  - label: "Summary coverage and faithfulness"
    anchor: sum-faithfulness
  - label: "Summarizing long documents"
    anchor: sum-long-documents
primary_sources:
  - https://aclanthology.org/D19-1387/
  - https://aclanthology.org/P17-1099/
  - https://aclanthology.org/2020.acl-main.703/
  - https://aclanthology.org/D18-1206/
  - https://aclanthology.org/W04-1013/
  - https://aclanthology.org/2020.acl-main.173/
  - https://aclanthology.org/2020.acl-main.450/
  - https://aclanthology.org/2022.acl-long.112/
---

> The repair desk received 12 requests on Monday. By Wednesday it had
> closed 8 of those requests. On Thursday two of the remaining four
> went to a contractor. Opening hours did not change.

A weekly report can replace those sentences with one: “By Wednesday
the desk had closed 8 of the 12 requests it received on Monday; two
of the remaining four went to a contractor on Thursday.” The 12
refers to requests received and the 8 to requests closed. A summary
that swaps their roles is wrong even if it retains both numbers.

<a id="sum-task"></a>

## What belongs in the summary

The weekly report needs three figures: requests received, closed,
and passed to the contractor. A notice for customers would have
more use for the unchanged opening hours. The intended output also
shapes the training data. [XSum](https://aclanthology.org/D18-1206.pdf#page=2) separates the
BBC article's introductory sentence from the body and uses that
sentence as the reference. CNN/DailyMail combines several short
editorial highlights. Neither dataset specifies that a repair
summary should contain all three counts. We can put that
requirement in the instructions at inference or show it in
training examples.

An extractive system can return only parts of the document, such
as two of its sentences. An abstractive system can combine information
from different parts in a new sentence. In
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08a Грамматическая коррекция текста|grammatical error correction]],
deleting `every Monday` was an unnecessary edit: those words
contained no error. A repair summary can omit the opening hours if
the reader is tracking only requests. A reference records what one
writer chose for one such task.

<a id="sum-extractive"></a>

## How BERTSum selects sentences

Taking the first two sentences is a useful baseline. It retains the
numbers received and closed but omits the handoff to the contractor.
A model that selects by content can first encode the whole report
and give each sentence its own vector.

On the right of the figure, every sentence starts with a separate
[CLS]. The bottom row shows the corresponding Transformer outputs
in blue. The segment embeddings alternate: the first and third
sentences receive $E_A$, and the second receives $E_B$. Each [CLS]
can attend to any token in the encoder's context, including other
sentences.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/summarization-2026-11-22/liu-bertsum-fig1.png|Original BERT on the left uses one CLS. BERTSum on the right uses one CLS per sentence, alternating segment embeddings A, B, A, and three contextual CLS outputs.]]

*Yang Liu and Mirella Lapata, [Text Summarization with Pretrained Encoders, Figure 1](https://aclanthology.org/D19-1387.pdf#page=3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Diagram cropped from the paper; the text above explains how to read it.*

In BERTSumExt, extra Transformer layers let the sentence vectors
attend to one another. A linear layer and sigmoid turn each
updated vector into an inclusion score. The scores need not
sum to one: several sentences can appear in the same summary.

<a id="sum-oracle-labels"></a>

An editor's summary does not usually tell us which source sentences
to label with a one. Liu and Lapata derive those labels from the
reference. Start with an empty set, try adding each source sentence,
and keep the candidate that raises the score most. Section 4.2
describes the selection in terms of ROUGE-2. The
[released PreSumm code](https://github.com/nlpyang/PreSumm/blob/70b810e0f06d179022958dd35c1a3385fe87f28c/src/prepro/data_builder.py#L140)
sums unigram and bigram F1. It uses sets rather than counts, so a
bigram in two selected sentences appears only once in their union.

Take a short reference with two facts: *The desk received 12 requests
and closed 8 by Wednesday*. The first sentence of the report matches
five of the ten reference unigrams and three of the nine bigrams,
including *received 12* and *12 requests*. It has eight unigrams and
seven bigrams of its own, so the sum of F1 scores is
$2\cdot5/(8+10)+2\cdot3/(7+9)\approx0.931$. Alone, the second
sentence scores 0.762, the third 0.095, and the fourth zero. Once
the first sentence has been selected, adding the second raises
the score to 1.109, with nine matching unigrams and five matching
bigrams. The sum of two F1 scores can exceed one. Adding the third
instead lowers it to 0.601: the candidate
grows without matching any more of the reference. With a budget of
two sentences, the labels are `[1, 1, 0, 0]`. These are targets
for binary cross-entropy derived from the training reference;
they are not predictions made by the model.

For a new report there is no reference. BERTSumExt scores the
sentences and considers them in descending order. It skips a
candidate if a trigram in it already appears in the selected text.
This removes some verbatim repetition, but two sentences can still
state the same fact in different words.

Suppose our model gives the four sentences scores of 0.85, 0.93,
0.89, and 0.20. With a two-sentence budget, we return the second
and third sentences in document order. The contractor handoff is
now present, but the report no longer says when the requests came
in, and “those requests” has lost its explicit antecedent. A
sentence selector cannot fix that reference or rewrite the two
sentences into one.

<a id="sum-generation"></a>

## Copying words and generating new text

At each step of See, Liu, and Manning's pointer-generator, the decoder
forms two distributions. One is a softmax over a fixed vocabulary.
The other is attention over the positions in the source text.
When a word appears more than once, each occurrence contributes
its attention weight to that word's copy probability. If $g$ is
the generation weight,

$$
\begin{aligned}
p(w) &= g\,p_{\mathrm{vocab}}(w) + (1-g)c(w),\\
c(w) &= \sum_{i:x_i=w} a_i.
\end{aligned}
$$

The blue bars on the left are attention weights over source
positions. The green bars on the right give the vocabulary
distribution. The bars at the top combine them by word rather than
by position. For *Argentina*, the two routes both contribute.
The paper's example *2‑0* is outside the fixed vocabulary but can
still be copied.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/summarization-2026-11-22/see-pointer-generator-fig3.png|The pointer-generator weights the source attention by 1 minus p_gen and the vocabulary distribution by p_gen. Both distributions contribute to the final probability of Argentina.]]

*Abigail See, Peter J. Liu, and Christopher D. Manning, [Get To The Point, Figure 3](https://aclanthology.org/P17-1099.pdf#page=3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original diagram and labels.*

The word *requests* appears twice in our report. Suppose those
positions receive attention weights 0.20 and 0.15, and the
vocabulary assigns *requests* a probability of 0.05. With $g=0.60$,
the total is $0.60\cdot0.05+0.40\cdot(0.20+0.15)=0.17$.
The model recomputes $g$ from the context vector, decoder state,
and decoder input at each step. If *requests* is the target word,
the loss before penalties is $-\log(0.17)\approx1.77$. Copying
and generating have no separate supervision here. For a word
outside the fixed vocabulary, the first term is zero, but the
second can still be positive if the word occurs in the source.

The same paper adds coverage, the sum of earlier attention weights
at each source position. If a position received 0.20 and 0.30 in
earlier steps, it has coverage 0.50. At a new step with attention
0.25, that position contributes $\min(0.25,0.50)=0.25$ to the
coverage loss. The attention mechanism also takes the accumulated
weights as input. The loss adds the sum of these position-wise
penalties multiplied by $\lambda$. Returning to the same position
becomes costly, but the model can still attach 8 and 12 to the wrong actions, or
repeat a fact after reading it elsewhere in the document.

<a id="sum-bart-target"></a>

[BART](https://aclanthology.org/2020.acl-main.703.pdf#page=2) does
not need document–summary pairs for pretraining. From `A B C D E`,
we can produce `A B [MASK] E` by replacing the span `C D` with
one mask. The input no longer tells the model the length of that
span. The decoder learns to recover all of `A B C D E`, including
the unmasked words. In the
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer#t5-shifted-span|T5 example]],
the target contained only missing spans and their delimiters;
BART computes cross-entropy over the full original sequence.
In the figure, the decoder input starts with a start token and
is one position behind the target.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/summarization-2026-11-22/lewis-bart-fig1c.png|The bidirectional encoder on the left takes a corrupted sequence. The autoregressive decoder on the right reconstructs A, B, C, D, E in order.]]

*Mike Lewis et al., [BART, Figure 1(c)](https://aclanthology.org/2020.acl-main.703.pdf#page=2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the BART panel is shown.*

During summarization fine-tuning, the encoder sees the uncorrupted
document, and the target tokens come from an editor's shorter summary.
The training step gives the decoder the preceding target tokens.
At inference it must continue its own output, as in
[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод#mt-objective|translation]].
BART has no separate output for copying a word at position $i$.
If summaries in its training data usually mention only the 12
requests received, reconstruction pretraining does not make the
number closed a required part of the output.

<a id="sum-rouge"></a>

## Why ROUGE can prefer the wrong answer

When we evaluate a finished summary with ROUGE, we compare it
with an editor's text. ROUGE-N counts matching $n$-grams.
[Chin-Yew Lin's paper](https://aclanthology.org/W04-1013/)
defines ROUGE-N as recall: divide the overlap by the number of
reference $n$-grams. We can also report precision relative to the
candidate length and their F1. Comparisons should name the metric
variant and tokenization. ROUGE-2 counts adjacent pairs of words.
ROUGE-L uses the longest common subsequence, which preserves order
but can skip words.

Take a reference that covers only the first two facts, leaving out
the handoff: *The desk received 12 requests and closed 8 by
Wednesday*. After lowercasing and stripping punctuation, it has
ten words.

Compare two candidates. A gives the wrong count:
*The desk received 12 requests and closed 12 by Wednesday*.
B keeps the fact but rephrases it:
*Of the 12 requests, 8 were resolved by Wednesday*.

| Metric | A | B |
| --- | ---: | ---: |
| Matching words | 9 | 6 |
| Recall | 9/10 | 6/10 |
| Precision | 9/10 | 6/9 |
| F1 | 0.900 | 0.632 |

Repeated words only count up to the occurrence count in the
reference. The first candidate uses *12* twice, but only one of
those instances matches. The second matches *the*, *12*, *requests*,
*8*, *by*, and *Wednesday*. The faithful paraphrase scores lower
because it uses a different sentence structure. A gain in ROUGE on
a benchmark does not tell us whether numbers, dates, or causal
relations became more accurate.

<a id="sum-faithfulness"></a>

## Checking claims against the document

We can evaluate the repair summary by listing the facts we expect
it to cover and the claims it actually makes. If the weekly report
needs all three events, the opening summary covers $3/3$ and the
source supports $3/3$ of its claims. The version with 12 closures
gets only the intake right: it covers $1/3$ of the expected facts,
and $1/2$ of its claims are supported. Deleting the wrong claim
raises the second fraction to $1/1$ but leaves coverage at $1/3$.
We can check separately for facts the summary leaves out and
claims the document does not support.

In [Maynez et al.'s annotation scheme](https://aclanthology.org/2020.acl-main.173/),
“closed 12” is an *intrinsic hallucination*: it distorts something
in the source. “The contractor worked for free” is an *extrinsic
hallucination*: the report cannot verify it. That does not mean the
contractor was in fact paid. Checking faithfulness to a source does
not establish what happened outside it.

<a id="sum-qags"></a>

[QAGS](https://aclanthology.org/2020.acl-main.450.pdf#page=3)
checks a generated summary without a reference summary. It first
picks a possible answer from the summary, such as `12`. The
question generator receives that answer and the summary. The
system answers the resulting question from the summary and discards
it if the answer does not match the one it started with. For the
remaining questions, the same extractive QA model also answers from
the source document. The three rows in the original diagram show
a changed player's name, a question with no answer in the source,
and matching answers. For each question the system compares the
extracted strings with token-level F1, then takes the mean. Here
are two answer comparisons we can work out for the repair report:

| Question | Source answer | Summary answer | F1 |
| --- | --- | --- | ---: |
| How many requests came in? | 12 | 12 | 1 |
| How many requests were closed by Wednesday? | 8 | 12 | 0 |

The mean is 0.5 for these two hand-written questions. It is not a
score computed by QAGS on the example. The comparison catches the
wrong number only if the question is asked and the QA model
extracts both answers correctly. It need not catch the missing
contractor handoff, since the summary makes no claim about that
event to ask a question about. Nor do semantically identical
answers such as `eight` and `8` share a token. Checking coverage
requires questions written from the source or from the requirements
for the report.

<a id="sum-long-documents"></a>

## When the document exceeds the context window

One way to summarize a long log is to write summaries for its
sections and then combine them. In
[Summᴺ](https://aclanthology.org/2022.acl-long.112/), the source
$D$ is split at sentence boundaries into segments $S_i$ that fit
the model's context. One model per stage processes all segments
at that stage. The coarse summaries $C_i$ are concatenated into
$C$. If the result is still too long, the next stage splits and
compresses it again. The final model summarizes the combined text.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/summarization-2026-11-22/zhang-summn-workflow-fig1.png|Summᴺ splits source D into segments Sᵢ and matches reference sentences to obtain Tᵢ. A summarizer produces Cᵢ, and a separate final model turns their concatenation C into F.]]

*Yusen Zhang et al., [Summᴺ, Figure 1](https://aclanthology.org/2022.acl-long.112.pdf#page=2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original diagram and legend.*

<a id="sum-stage-targets"></a>

The lower line in the figure belongs to training. From the complete
reference $T$, the algorithm picks sentences for each $S_i$ by their
gain in ROUGE-1. The result is a local target $T_i$. If the
reference reports the eight closures and the contractor handoff
in separate sentences, the first log segment can be paired with
the first fact and the second with the other. Using the full
reference for every segment would ask a model to report a
handoff after reading only Monday's and Wednesday's entries.
[Algorithm 1](https://aclanthology.org/2022.acl-long.112.pdf#page=4)
does allow a reference sentence to match more than one segment.
The final training pair is different: the concatenated coarse
summaries are the input, and the complete original $T$ is the
target. At inference there is no reference; segmentation and
the trained summarizers do the work.

Suppose two log sections of 900 tokens each do not fit in a
1,024-token context. If their summaries are 170 and 140 tokens,
the 310-token concatenation fits the final model. But if the
first summary says “some requests were closed” and the second
“two of the remaining requests went to a contractor,” the model
cannot tell that eight of twelve were closed. For an auditable
report, keep links to the original entries and reopen them when
merging: check the eight against Wednesday's entry and the two
against Thursday's. “Of the remaining” connects the entries
even when they are on separate pages. The next chapter, on
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09a Связность текста|discourse coherence]],
looks at how readers and models recover those links.

<details>
<summary>Run the numerical examples in Python</summary>

```python
from collections import Counter
from math import isclose


def overlap(a, b):
    return sum((Counter(a) & Counter(b)).values())


def rouge1(candidate, reference):
    candidate, reference = candidate.split(), reference.split()
    hits = overlap(candidate, reference)
    precision = hits / len(candidate)
    recall = hits / len(reference)
    f1 = 2 * hits / (len(candidate) + len(reference))
    return precision, recall, f1


scores = [0.85, 0.93, 0.89, 0.20]
selected = sorted(
    sorted(range(1, 5), key=lambda i: scores[i - 1], reverse=True)[:2]
)
assert selected == [2, 3]

g = 0.60
requests_probability = g * 0.05 + (1 - g) * (0.20 + 0.15)
assert isclose(requests_probability, 0.17)
assert min(0.25, 0.20 + 0.30) == 0.25

reference = "the desk received 12 requests and closed 8 by wednesday"
wrong = "the desk received 12 requests and closed 12 by wednesday"
faithful = "of the 12 requests 8 were resolved by wednesday"
assert rouge1(wrong, reference) == (0.90, 0.90, 0.90)
assert isclose(rouge1(faithful, reference)[2], 12 / 19)

pairs = [("12", "12"), ("8", "12")]
answer_f1 = sum(
    2 * overlap(a.split(), b.split()) / (len(a.split()) + len(b.split()))
    for a, b in pairs
) / len(pairs)
assert answer_f1 == 0.50
print(selected, round(requests_probability, 2), round(12 / 19, 3), answer_f1)
```

</details>

## Sources

- Yang Liu and Mirella Lapata, [Text Summarization with Pretrained Encoders](https://aclanthology.org/D19-1387/), §§ 3.1–3.2 and 4: sentence representations, labels, and decoding.
- Abigail See, Peter J. Liu, and Christopher D. Manning, [Get To The Point](https://aclanthology.org/P17-1099/), §§ 2.2–2.3: the mixture distribution and coverage.
- Mike Lewis et al., [BART](https://aclanthology.org/2020.acl-main.703/), §§ 2–3: corruption functions and fine-tuning for generation.
- Shashi Narayan, Shay B. Cohen, and Mirella Lapata, [Extreme Summarization](https://aclanthology.org/D18-1206/), § 2: separating the BBC introduction from the body of the article.
- Chin-Yew Lin, [ROUGE](https://aclanthology.org/W04-1013/), §§ 2–3: $n$-gram and subsequence overlap.
- Joshua Maynez et al., [On Faithfulness and Factuality in Abstractive Summarization](https://aclanthology.org/2020.acl-main.173/), § 2: annotating factual errors.
- Alex Wang, Kyunghyun Cho, and Mike Lewis, [QAGS](https://aclanthology.org/2020.acl-main.450/), §§ 3–4: asking the same questions of the source and summary.
- Yusen Zhang et al., [[05 Источники/Papers/SummN — Long Input Summarization.md|Summᴺ]], §§ 3.1–3.4 and Algorithm 1: segment-level targets and training the final summarizer.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08a Грамматическая коррекция текста|Grammatical error correction]].
**Next:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09a Связность текста|Discourse coherence]].
