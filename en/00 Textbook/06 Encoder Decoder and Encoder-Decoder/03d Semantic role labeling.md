---
title: Semantic role labeling
description: "Predicate arguments, PropBank and FrameNet, BIO and span selection, and exact-match evaluation."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей.md"
translation_status: current
canonical_revision: "fc09e8bf14280a707b3f8a6d8e024f9e0b283121bf0cb459d81e55a941dbf1ee"
translation_reviewed: "2026-11-22"
last_updated: 2026-11-22
last_verified: 2026-11-22
reference_terms:
  - label: "PropBank and FrameNet: predicates, senses, and roles"
    anchor: srl-frames
  - label: "BIO tags for a given predicate"
    anchor: srl-bio
  - label: "Scoring and selecting argument spans"
    anchor: srl-spans
  - label: "Evaluation of semantic role labeling"
    anchor: srl-evaluation
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/22.pdf
  - https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/give.xml
  - https://aclanthology.org/P18-2058/
  - https://aclanthology.org/D18-1191/
  - https://aclanthology.org/2020.lrec-1.734/
previous: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов]]"
next: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте]]"
---

*The editor gave the intern a marked copy* and *A marked copy
was given to the intern by the editor* have different subjects.
They describe the same transfer: the editor gives the copy,
and the intern receives it. A dependency tree describes how the
words are joined grammatically. Semantic role labeling (SRL)
describes how the participants relate to a particular predicate.

<a id="srl-frames"></a>

## Predicates, senses, and participants

The predicate is the expression whose roles we are labeling. It
is often a verb, though an annotation scheme can also recognize
nominal predicates such as *transfer*. Take *The editor gave the
intern a marked copy on Tuesday.* The verb *gave* expresses a
transfer here. [PropBank](https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/give.xml) calls this sense `give.01`.
It defines three numbered roles. `ARGM-TMP` is a general-purpose
time modifier, not a numbered role in the frame file.

| Role | Meaning in this frame | Words |
| --- | --- | --- |
| `ARG0` | Giver | *The editor* |
| `ARG1` | Thing given | *a marked copy* |
| `ARG2` | Recipient | *the intern* |
| `ARGM-TMP` | Time | *on Tuesday* |

In the passive version, *a marked copy* is the subject and
still fills `ARG1`. The spans themselves can change: `by`
and `to` are part of the corresponding phrases in this
example. Take out *by the editor* and the sentence no longer
identifies the giver. The frame lists a possible role; that
does not mean an annotator must find a span for it.

The number alone does not define the role. For `fall.01`,
`ARG2` can be the amount fallen rather than a recipient.
`ARG0` and `ARG1` have frequent agent-like and patient-like
interpretations, but are not universal synonyms for *agent*
and *patient*. FrameNet groups lexical units that evoke
the same situation into frames, such as `Giving` with
the elements `Donor`, `Theme`, and `Recipient`. The
[`give.01` entry](https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/give.xml) records those correspondences.
Annotation guidelines have to account for the language: the
[Russian PropBank paper](https://aclanthology.org/2020.lrec-1.734/)
describes choices made for Russian syntax and morphology.

<a id="srl-bio"></a>

## BIO tags for a given predicate

If the position of `gave` is already known, SRL can be
set up like [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03a Распознавание именованных сущностей|named entity recognition]].
The beginning and inside tags carry a role; `O` means
outside. This time the labeler also needs to know which
predicate it is describing.

| Word positions | Words | Tags |
| --- | --- | --- |
| 1–2 | The editor | `B-ARG0 I-ARG0` |
| 3 | gave | `B-V` |
| 4–5 | the intern | `B-ARG2 I-ARG2` |
| 6–8 | a marked copy | `B-ARG1 I-ARG1 I-ARG1` |
| 9–10 | on Tuesday | `B-ARGM-TMP I-ARGM-TMP` |
| 11 | . | `O` |

The encoder can receive a feature set to one only at the
predicate position. A classifier produces tag scores from
each contextual word representation and learns from the
gold tags. Independent decisions can put `I-ARG1` just
after `O` with no tag marking its start. Constrained
decoding can rule out that transition. If the encoder
uses subtokens, the scores have to be mapped back to words
before evaluating these spans.

He et al. show a sentence with two predicates, `visit` and
`meet`. The two BIO rows at the bottom give one sequence per
predicate. In the `visit` row the phrase beginning `to meet`
is a purpose modifier (`AM-PRP`). In the `meet` row, the
words after the verb are `ARG1`. In the graph above, the
spans overlap because the edges come from different
predicates.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/semantic-roles-2026-11-22/he-span-graph-fig1.png|He et al.: the top graph has edges from visit and meet; the bottom gives a BIO row for each predicate. The purpose span for visit contains the argument of meet.]]

*Luheng He, Kenton Lee, Omer Levy, and Luke Zettlemoyer, [Jointly Predicting Predicates and Arguments in Neural Semantic Role Labeling](https://aclanthology.org/P18-2058/), [Figure 1](https://aclanthology.org/P18-2058.pdf#page=1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Complete figure extracted from the paper.*

<a id="srl-spans"></a>

## Scoring a whole span

A BIO classifier labels one word at a time and assembles
the words into spans. Ouchi et al. score the endpoints
together. There are $n(n+1)/2$ nonempty contiguous spans
in a sequence of $n$ words. Our example has 66 possible
spans when the period counts as a separate position.

The marked column $(3,5)$ in the figure stands for *a small
dog*. The one beside `bought` marks the given predicate.
Read the diagram from the bottom:

1. A bidirectional LSTM produces contextual word vectors.
2. The span representation concatenates the sum and
   difference of its two endpoint vectors:
   $h_{i:j}=[h_i+h_j;\,h_i-h_j]$.
3. A dot product with the row of weights for a role gives
   its score. The figure shows 2.1 for `A0` and 3.7 for
   `A1` in the marked column.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/semantic-roles-2026-11-22/ouchi-span-scores-fig1.png|Ouchi et al.: bought is marked with a one. Endpoint vectors for words three and five form the span representation. The top grid shows role scores for it and neighboring candidates.]]

*Hiroki Ouchi, Hiroyuki Shindo, and Yuji Matsumoto, [A Span Selection Model for Semantic Role Labeling](https://aclanthology.org/D18-1191/), [Figure 1](https://aclanthology.org/D18-1191.pdf#page=3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Complete figure extracted from the paper.*

The model normalizes **over spans for one role**, across a
row of the grid. For `A1`, *a small dog* competes with other
choices of endpoints. The single-word span at the predicate
position represents “no argument.” The loss for a role is
the negative log probability of its gold span, or of the
null span if the role is absent.

Picking the top span independently in each row can
assign *a marked copy* to `ARG1` and the overlapping
*intern a marked copy* to `ARG2`. Ouchi et al. use greedy
selection, declining a candidate that overlaps a span already
selected for that predicate. Each core role can be selected
at most once, while adjunct labels can repeat. A high-scoring
long span can still block several good shorter ones.

He et al. also consider the case without gold predicates.
They score triples of predicate position, span, and role.
A null label means that there is no edge for a particular
pair. With $n$ potential predicates and order $n^2$
spans, enumerating the full table is expensive. The model
caps span length and prunes argument and predicate candidates
before scoring pairs. A boundary lost during pruning cannot
be recovered by the role classifier.

<a id="srl-evaluation"></a>

## Evaluating the labeler

Suppose the labeler correctly identifies the editor,
the intern, and the time, but outputs *marked copy*
rather than *a marked copy* for `ARG1`. With exact span
matching, this is one false positive and one false negative.
Three of the four labels and spans agree, so precision
and recall are both $3/4$ and $F_1=0.75$.

~~~python
words = "The editor gave the intern a marked copy on Tuesday .".split()
given = 3
gold = {(given, 1, 2, "ARG0"), (given, 4, 5, "ARG2"),
        (given, 6, 8, "ARG1"), (given, 9, 10, "ARGM-TMP")}
pred = (gold - {(given, 6, 8, "ARG1")}) | {(given, 7, 8, "ARG1")}

assert len(words) * (len(words) + 1) // 2 == 66
assert " ".join(words[5:8]) == "a marked copy"
tp = len(gold & pred)
precision = tp / len(pred)
recall = tp / len(gold)
f1 = 2 * precision * recall / (precision + recall)
assert (tp, len(pred - gold), len(gold - pred), f1) == (3, 1, 1, 0.75)
print(f"66 candidate spans; 3 exact matches; F1={f1:.2f}")
~~~

With raw text, the system first has to find `gave`.
If that predicate is missed, all four of its links are
missed. Evaluation with gold predicates does not measure
that error. Another distinction is the scoring unit:
CoNLL-2005 and CoNLL-2012 require argument spans, while
other protocols ask for an argument's head word.

The roles describe what the sentence says. In *The intern
said the editor gave them a copy*, the transfer predicate
is embedded in a reported claim. Finding its arguments does
not establish that the transfer took place. And if the text
says *he* instead of *the editor*, identifying the giver
also involves [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов#ie-coreference|coreference resolution]].

## Sources

- Daniel Jurafsky and James H. Martin, [Semantic Role Labeling and Argument Structure](https://web.stanford.edu/~jurafsky/slp3/22.pdf), Sections 22.1–22.6: roles, PropBank and FrameNet, constituent and neural labeling, evaluation.
- [PropBank Frames, `give.xml`](https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/give.xml), entry `give.01`: role definitions and FrameNet mappings.
- Luheng He et al., [Jointly Predicting Predicates and Arguments in Neural Semantic Role Labeling](https://aclanthology.org/P18-2058/), Sections 2–4: pair scoring, pruning, and results with and without gold predicates.
- Hiroki Ouchi et al., [A Span Selection Model for Semantic Role Labeling](https://aclanthology.org/D18-1191/), Sections 2–3 and Appendix A: span scores, the null choice, and decoder constraints.
- [The Russian PropBank](https://aclanthology.org/2020.lrec-1.734/) and [Expanding Russian PropBank](https://aclanthology.org/2024.dmr-1.4/): Russian frames and annotation decisions.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов|Information extraction from documents]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте|Word senses in context]]. In PropBank, choosing a predicate sense gives us a set of roles. The next chapter treats sense selection as a task of its own.
