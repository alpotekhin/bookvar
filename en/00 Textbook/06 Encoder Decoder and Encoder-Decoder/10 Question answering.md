---
title: Question answering
description: "Passage retrieval, BERT span extraction, abstention when evidence is missing, and generation from several sources."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/10 Ответы на вопросы.md"
translation_status: current
canonical_revision: "df5971100fdcab63d0d5ba31f2663104cb0839c37e07cc0bcf6e7eb71b159228"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
reference_terms:
  - label: "Question answering over documents"
    anchor: qa-task
  - label: "Passage retrieval for question answering and DPR"
    anchor: qa-retrieval
  - label: "Extracting answer spans with BERT"
    anchor: qa-span
  - label: "Abstention in SQuAD 2.0"
    anchor: qa-no-answer
  - label: "Exact Match and token F1 for question answering"
    anchor: qa-metrics
  - label: "Generative question answering and Fusion-in-Decoder"
    anchor: qa-generation
primary_sources:
  - https://aclanthology.org/P17-1171/
  - https://aclanthology.org/2020.emnlp-main.550/
  - https://aclanthology.org/N19-1423/
  - https://aclanthology.org/D16-1264/
  - https://aclanthology.org/P18-2124/
  - https://rajpurkar.github.io/SQuAD-explorer/
  - https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_squad.py
  - https://aclanthology.org/2020.emnlp-main.437/
  - https://aclanthology.org/2021.eacl-main.74/
---

The workshop log says, “Staff sent the contractor two requests
Thursday.” The entry gives the count but does not name the contractor.
If there are several logs, we also have to find the entry for the right
Thursday. Taking “two requests” from the previous week's log can
produce the right-looking answer from the wrong source.

<a id="qa-task"></a>

## Reading a passage and searching a collection

In [SQuAD 1.1](https://aclanthology.org/D16-1264/) the model receives
a question and a passage. The answer must be a contiguous span in that
passage. Annotators record the answer text and its starting offset.
If “two requests” appears twice, the offset tells the model which
occurrence to find during training.

When no passage is given, the system searches a collection.
[DrQA, Section 3](https://aclanthology.org/P17-1171/) used
TF‑IDF vectors to retrieve five Wikipedia articles, then extracted
an answer from their text. To diagnose a mistake, supply the relevant
article and run the reader again. If it still gets the answer wrong,
fixing retrieval alone will not solve the problem.

<a id="qa-retrieval"></a>

## Term-based and vector retrieval

Suppose the archive contains these three passages:

| Passage | Text |
| --- | --- |
| A. Procedure | “Request intake on Thursday. Before forwarding a request to the contractor, check the address.” |
| B. Dispatch entry | “Staff sent the contractor two requests Thursday.” |
| C. Closure entry | “By Wednesday the workshop had closed eight requests from the same batch.” |

Matching terms help a fragment score well with BM25. The
procedure contains words from the question but gives no count.
If A ranks first and search returns one passage, the reader
never sees B. If B ranks second, returning two passages gives
the reader access to the evidence.

For [Dense Passage Retrieval, Section 3.1](https://aclanthology.org/2020.emnlp-main.550/)
the authors used two instances of BERT with separate weights.
One encodes questions; the other encodes passages. Each vector
is the final state at the `[CLS]` position. DPR can encode and
index the passages ahead of time. For each new query, it encodes
the question and looks up passages with the largest dot products.

Take two-dimensional vectors for the example. The question has
$v_q=(1,0.50)$ and B has $v_B=(0.30,0.84)$. Their dot product
is $1\cdot0.30+0.50\cdot0.84=0.72$.

| Passage | Vector | Retrieval score |
| --- | --- | ---: |
| A | (0.40, 0.20) | 0.50 |
| B | (0.30, 0.84) | 0.72 |
| C | (0.28, 0.36) | 0.46 |

<a id="qa-dpr-training"></a>

At retrieval time B ranks first. To use the same scores for
training, exponentiate them and divide by their sum. The target
passage B gets 0.389 of the softmax mass and the loss
$-\log(0.389)$ is about 0.945. Raising B's score or lowering the other two
reduces the loss. Adding candidates would change the
denominator. Neither the dot product of 0.72 nor the share of
0.389 is the probability that a reader will answer correctly.

In [DPR, Section 3.2](https://aclanthology.org/2020.emnlp-main.550/)
the positive passages for other questions in the same batch
also serve as negatives. The authors add high-ranking BM25 passages
that do not contain the answer string. Passage A illustrates why:
words such as “Thursday” and “contractor” occur in instructions
as well as in records of completed work.

If the supporting passages for three questions rank 2, 1, and
3, search hits the first result in $1/3$ of cases and one of
the first two in $2/3$. In the DPR plot, the vertical axis
is the share of questions whose reference answer string appears
in at least one of the first $k$ passages. Even that is an
approximation of supporting evidence: “two requests” might
refer to a different week.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/question-answering-2026-11-22/karpukhin-dpr-fig1.png|DPR on Natural Questions: the horizontal axis is the number of retrieved passages k. The vertical axis is top-k retrieval accuracy. Curves compare BM25 with DPR at different training set sizes.]]

*Vladimir Karpukhin et al., [Dense Passage Retrieval for Open-Domain Question Answering, Figure 1](https://aclanthology.org/2020.emnlp-main.550.pdf#page=5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Full plot cropped from the paper.*

Read across one curve to see how the same retriever changes
with $k$. Compare curves at a fixed $k$ to compare BM25
with different DPR models. These are retrieval results on
the Natural Questions development set. The reader can still
answer incorrectly after retrieval succeeds. Passing it more
text also raises the cost of reading and gives it more
similar-looking spans to choose from.

<a id="qa-span"></a>

## Start and end positions in BERT

BERT receives the question and passage in a single sequence:
`[CLS]`, question tokens, `[SEP]`, passage tokens, `[SEP]`. Unlike
DPR's separate encoders, the reader lets the representation
of each passage token depend on the question. The same token
“Thursday” can have different features for “Which day?” and
“How many requests?”.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/question-answering-2026-11-22/devlin-bert-qa-fig4c.png|BERT for SQuAD 1.1: a SEP token separates the question from the passage. Outputs over the passage positions supply start and end scores.]]

*Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova, [BERT, Figure 4(c)](https://aclanthology.org/N19-1423.pdf#page=15), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The question answering panel only.*

In the original BERT formulation, two learned vectors score
each output state $h_i$: $a_i=w_s^\top h_i$ for the start
and $b_i=w_e^\top h_i$ for the end. During training, each
set of scores gets its own softmax. For annotated boundaries
$i^\star$ and $j^\star$, the loss is

$$
\mathcal L=-\log p_s(i^\star)-\log p_e(j^\star).
$$

At inference, we score pairs. Within one window, adding the
logits $a_i+b_j$ ranks pairs in the same order as adding
the two log probabilities: the normalization constants do
not depend on the pair. A valid pair must be in the passage,
have $i\le j$, and have length $j-i+1\le L_{\max}$. An
answer cannot start in the question or join boundaries from
different windows.

In passage B, count one token per word and number the passage
separately from the question. The first four words are “Staff
sent the contractor.” The table gives the three strongest
candidates; other positions score lower.

| Word and position | Start | End |
| --- | ---: | ---: |
| two (5) | 2.8 | 1.6 |
| requests (6) | 1.2 | 2.4 |
| Thursday (7) | 3.1 | 0.5 |

The highest-scoring start is 7 and the highest-scoring end
is 6. We must discard $(7,6)$. With a three-token limit,
$(5,6)$ scores $2.8+2.4=5.2$, while $(5,5)$ scores 4.4.
“Thursday” by itself scores 3.6. The resulting pair $(5,6)$
returns “two requests.”

BERT scores subtokens. The
[authors' implementation](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_squad.py#L769-L827)
maps the selected subtoken positions back to the original words,
then aligns the answer string with the original text to preserve
its spelling and spacing. It splits long documents into overlapping
windows so that a short answer need not straddle a cut.

<a id="qa-no-answer"></a>

## Abstention in SQuAD 2.0

“What was the contractor's name?” is relevant to passage B,
but the name is missing. In
[SQuAD 2.0, Section 2](https://aclanthology.org/P18-2124/)
annotators wrote unanswerable questions whose paragraphs
were relevant and contained a plausible answer of the right
type. For our example, take “Aster Ltd audited the requests.”
It names a company without establishing that it was the contractor.

BERT marks no answer by putting both boundaries at `[CLS]`.
The code uses this
[label](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_squad.py#L410-L428)
for windows that do not contain the full annotated answer as well.
At inference it subtracts the best valid span score from the sum
of the `[CLS]` logits. If the difference exceeds a threshold $\tau$,
the model returns an empty string. The threshold is chosen on held-out
data; raising it makes the model abstain less often.

| Quantity | How many? | Contractor's name? |
| --- | --- | --- |
| Best span | two requests | contractor |
| Span score | 5.2 | 3.3 |
| `[CLS]` score | 2.0 | 4.1 |
| Difference | −3.2 | 0.8 |

At $\tau=0.5$, passage B yields “two requests” for the first
question and an empty string for the second. At $\tau=1$ the
second answer would be “contractor.” These are illustrative
logits, not confidence percentages.

<a id="qa-null-across-windows"></a>

### Combining scores across windows

For the first question, suppose one window contains B and a
neighboring window describes another part of the log. In that
second window the best span scores 3.8 and `[CLS]` scores 7.0.
Taking the maximum `[CLS]` score would let unrelated text
override the answer: $7.0-5.2=1.8$. The
[BERT code](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_squad.py#L769-L827)
takes the minimum `[CLS]` score across windows and separately
looks for the highest-ranking valid span. Here the difference is
$2.0-5.2=-3.2$, so “two requests” remains the answer at a threshold
of 0.5. If several windows contain a candidate start token, the
code favors the window with more room to its nearer edge, with
a small adjustment for window length. Both ends of the answer
must still come from the same window.

An empty answer means the system did not select a span in the
windows it received. It cannot establish that the name is absent
from the entire archive.

<a id="qa-metrics"></a>

## Exact Match and token F1

After normalization, SQuAD's Exact Match is one if the
prediction matches any reference exactly. The English
[evaluation script](https://rajpurkar.github.io/SQuAD-explorer/)
ignores case, punctuation, articles, and excess whitespace.
It does not account for Russian inflection; a different
collection needs its own normalization rules.

Suppose the only reference is “two requests.” “Two” does not
match it exactly, but its one token appears in the reference.
Precision is $1/1$, recall is $1/2$, and F1 is $2/3$. “Two”
could be a perfectly natural answer in conversation. The
difference in score here follows from how we chose the reference.

| Prediction | EM | F1 |
| --- | ---: | ---: |
| two requests | 1 | 1 |
| two | 0 | 0.667 |
| eight | 0 | 0 |
| empty against an empty reference | 1 | 1 |

With several references, each metric takes the best score
before averaging over questions. SQuAD 2.0 also reports
answerable and unanswerable subsets separately. A combined
average can hide a reader that guesses too often or abstains
too often. When there is a retrieval stage, measure evidence
hits as well as final answer quality.

<a id="qa-generation"></a>

## Generating an answer from several passages

A generative model can answer a question without any documents.
In [closed-book QA](https://aclanthology.org/2020.emnlp-main.437/) it relies on information learned during training.
It might have learned a well-known date, but the question alone
cannot tell it what the workshop recorded on Thursday. To answer
a question about the log, give the model access to the log.

“How many requests had been closed by Wednesday, and how many
were sent to the contractor on Thursday?” requires B and C.
Neither has a contiguous span that answers both parts. We
can combine them: “Eight were closed by Wednesday [C]; two
went to the contractor on Thursday [B].”

[Fusion-in-Decoder](https://aclanthology.org/2021.eacl-main.74/)
pairs the question with each retrieved passage separately.
The authors also include the passage title. The same encoder
processes each input independently. The “concat” box joins
their sequences of hidden states, and the decoder can attend
to all of them through cross-attention. It predicts the answer
one token at a time, as in
[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста#sum-generation|the chapter on summarization]].

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/question-answering-2026-11-22/izacard-fid-fig2.png|Question-plus-passage inputs pass independently through a shared encoder. Their hidden states are concatenated for the decoder, which produces the answer.]]

*Gautier Izacard and Edouard Grave, [Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering, Figure 2](https://aclanthology.org/2021.eacl-main.74.pdf#page=2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original diagram.*

If each input contains 64 tokens including the question, title,
and passage, the encoder
computes $2\cdot64^2=8192$ self-attention scores per head and layer
for B and C. Running self-attention on one 128-token input instead
would require $128^2=16384$. The decoder can still attend to all 128
states. That compares numbers of attention scores, not the runtime
of the whole model.
The labels in our example point
to the supporting passages; the original model learned to
produce the answer string without such citations. The
[[02 Areas/ML & DL/00 Учебник/15 Embeddings, Retrieval и RAG/63 RAG — полный конвейер|RAG chapter]] covers checking claims and their sources.

<a id="qa-fid-passage-count"></a>

### Passage counts in the FiD experiments

The two-part question needs both B and C. If search returns
A and B, “two requests” is present but the passages do not
say how many requests had been closed by Wednesday.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/question-answering-2026-11-22/izacard-fid-passage-count-fig3.png|Three FiD plots: Exact Match of generated answers against the number of passages on Natural Questions, TriviaQA, and SQuAD.]]

*Gautier Izacard and Edouard Grave, [Fusion-in-Decoder, Figure 3](https://aclanthology.org/2021.eacl-main.74.pdf#page=4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All three panels cropped from the paper.*

In the first panel, about 43% of answers on the Natural Questions
development set match a reference with ten passages; with a hundred,
about 46.5% do. This is Exact Match for the **generated answer**.
The DPR plot instead measures whether any retrieved passage contains
the answer string. Each point here uses the same number of passages
in both training and evaluation. To isolate the effect of retrieving
more passages at inference, we would have to keep the checkpoint fixed.

<details>
<summary>Check the retrieval, span, and metric calculations in Python</summary>

~~~python
from collections import Counter
from math import isclose


def dot(q, p):
    return sum(a * b for a, b in zip(q, p))


q = (1.0, 0.50)
passages = {"A": (0.40, 0.20), "B": (0.30, 0.84), "C": (0.28, 0.36)}
scores = {key: round(dot(q, vector), 2) for key, vector in passages.items()}
assert scores == {"A": 0.50, "B": 0.72, "C": 0.46}
assert sorted(scores, key=scores.get, reverse=True) == ["B", "A", "C"]
ranks = (2, 1, 3)
assert [sum(r <= k for r in ranks) for k in (1, 2)] == [1, 2]


def select_span(start, end, threshold=0.5):
    # Position 0 encodes no answer. Other keys are passage positions.
    score, span = max(
        (a + b, (i, j))
        for i, a in start.items() for j, b in end.items()
        if 0 < i <= j and j - i + 1 <= 3
    )
    difference = start[0] + end[0] - score
    return (None if difference > threshold else span), score, difference


span, score, delta = select_span(
    {0: 1.0, 5: 2.8, 6: 1.2, 7: 3.1},
    {0: 1.0, 5: 1.6, 6: 2.4, 7: 0.5},
)
assert span == (5, 6) and isclose(score, 5.2) and isclose(delta, -3.2)
missing_ru = ({0: 2.1, 7: 1.4}, {0: 2.0, 7: 1.9})
missing_en = ({0: 2.1, 4: 1.4}, {0: 2.0, 4: 1.9})
for missing, distractor in ((missing_ru, (7, 7)), (missing_en, (4, 4))):
    span, score, delta = select_span(*missing)
    assert span is None and isclose(score, 3.3) and isclose(delta, 0.8)
    assert select_span(*missing, threshold=1)[0] == distractor


def token_f1(answer, gold):
    if not answer or not gold:
        return float(answer == gold)
    hits = sum((Counter(answer) & Counter(gold)).values())
    return 2 * hits / (len(answer) + len(gold))


assert isclose(token_f1(["two"], ["two", "requests"]), 2 / 3)
assert token_f1(["two", "requests"], ["two", "requests"]) == 1
assert token_f1([], []) == 1
print("top B; span 5–6; null margin 0.8; partial F1 0.667")
~~~

</details>

The [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/04 GPT-1 — генеративное предобучение|GPT-1 chapter]] first looks at pretraining on text continuation, then at fine-tuning
for tasks that ask for a label or one of several possible answers.

## Sources

- Danqi Chen, Adam Fisch, Jason Weston, and Antoine Bordes, [Reading Wikipedia to Answer Open-Domain Questions](https://aclanthology.org/P17-1171/), §§ 3.1–3.2: separate retrieval and reading.
- Vladimir Karpukhin et al., [Dense Passage Retrieval](https://aclanthology.org/2020.emnlp-main.550/), §§ 3 and 5: dual encoders, negatives, and retrieval evaluation.
- Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova, [BERT](https://aclanthology.org/N19-1423/), §§ 4.2–4.3 and [implementation](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_squad.py): boundaries, [CLS], and thresholding.
- Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang, [SQuAD](https://aclanthology.org/D16-1264/), § 6.1; Pranav Rajpurkar, Robin Jia, and Percy Liang, [SQuAD 2.0](https://aclanthology.org/P18-2124/), §§ 2–4: answer spans, unanswerable questions, and evaluation.
- Gautier Izacard and Edouard Grave, [Fusion-in-Decoder](https://aclanthology.org/2021.eacl-main.74/), §§ 3–4, Figures 2–3: independent encoding, joint reading in the decoder, and experiments with passage counts.

**Previous:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09a Связность текста|Discourse coherence]].
**Next:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/04 GPT-1 — генеративное предобучение|GPT-1]].
