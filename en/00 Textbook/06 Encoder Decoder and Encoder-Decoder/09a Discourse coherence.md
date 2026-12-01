---
title: Discourse coherence
description: "Find relations between passages and test whether the order of sentences preserves the thread of a text."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09a Связность текста.md"
translation_status: current
canonical_revision: "e59bc492708d274741baea607351773ba7eab16ec0301572db100fd570bbf520"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
reference_terms:
  - label: "Explicit and implicit discourse relations (PDTB)"
    anchor: coherence-relations
  - label: "RST trees: segments, nuclei, and satellites"
    anchor: coherence-rst
  - label: "Entity grids and transitions between sentences"
    anchor: coherence-grid
  - label: "Evaluating discourse coherence"
    anchor: coherence-evaluation
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/25.pdf
  - https://catalog.ldc.upenn.edu/docs/LDC2019T05/PDTB3-Annotation-Manual.pdf
  - https://aclanthology.org/J08-1001/
  - https://aclanthology.org/P18-1052/
  - https://aclanthology.org/2023.emnlp-main.857/
  - https://aclanthology.org/P19-1410/
  - https://aclanthology.org/2019.dnd-10.5/
previous: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста]]"
next: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/10 Ответы на вопросы]]"
---

The editor received the manuscript. She sent it to the reviewer.
The reviewer returned comments. Swap the last two sentences and
the words stay the same, but the comments now come before the
editor sends the manuscript. A
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста|summary]]
can keep all three events and still make it harder to follow who
did what and when.

The reader links *manuscript* and *it* to the same object,
and takes the comments to be a response to the manuscript
being sent for review. In discourse coherence, these are
two different kinds of connection: links between mentions
and relations between statements.

<a id="coherence-relations"></a>

## Cause and effect between passages

In *The server went offline, so the editor didn't get the report*,
*so* points from the outage to the missing report. Write the clauses
as separate sentences and a reader may still infer the same
relation. Nothing in their adjacency guarantees that one caused
the other.

In the Penn Discourse Treebank (PDTB), annotators mark the two
spans linked by a relation. These are its arguments. Here is a
simplified annotation of the version with *so*:

| Item | Annotation |
| --- | --- |
| Arg1 | *The server went offline* |
| Connective | *so* |
| Arg2 | *the editor didn't get the report* |
| Sense | `Cause.Result`: Arg2 presents the effect |

<a id="coherence-arg-order"></a>

Under the [PDTB 3.0 manual, Section 3.1](https://catalog.ldc.upenn.edu/docs/LDC2019T05/PDTB3-Annotation-Manual.pdf#page=12),
Arg1 comes before Arg2 in relations across sentences and in
coordinate structures. In a subordinate construction, Arg2
is the subordinate clause, even when it comes first. In
*Because the server went offline, the editor didn't get the
report*, the first clause is therefore Arg2 and the second Arg1.
The events are linked in the same way, but the full label is now
`Contingency.Cause.Reason`: Arg2 gives the reason. In the example
with *so*, the label is `Contingency.Cause.Result` because Arg2
gives the result.

For the version with two separate sentences, an annotator can
insert *as a result* to express the inferred relation. The
connective belongs to the `Implicit` annotation, not to the
original text. Adjacency alone is insufficient: an annotator
can use `NoRel` between adjacent sentences in a paragraph when
no relation is found. The PDTB hierarchy also covers temporal
relations, comparison, and several forms of *Expansion*.

A parser has to find argument boundaries and label the relation.
A connective can be ambiguous: *since* signals time in *She hasn't
called since we spoke* and can signal cause in *Since the link
expired, we'll send a new one*. When there is no connective, the
classifier must use the two passages and what can be inferred from
them. Evaluating the sense on gold arguments leaves out errors
from boundary detection.

<a id="coherence-rst"></a>

## How local relations form a tree

Rhetorical Structure Theory (RST) describes a hierarchy. A passage can
elaborate another, and higher-level relations can connect groups of
passages. The leaves are elementary discourse units (EDUs), often
closer to clauses than to sentences. In *[The release was delayed]
[because the reviewer asked for revisions]*, a scheme can segment
the announcement and the reason separately. The corpus guidelines
determine the exact boundaries.

In a mononuclear relation, the nucleus carries the main point of
that node and the satellite supports it. A multinuclear relation can
join equally important items, as in a list. In Hu and Wan's figure,
EDU₁ is the nucleus; the group EDU₂–EDU₄ elaborates it. Inside
that group, the `joint` relations connect list items without
promoting one above the others. Dropping the whole right branch
keeps the main statement but loses its details. A set of PDTB
pairs does not have to form a tree or assign that kind of priority.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/discourse-coherence-2026-11-22/hu-rst-fig3c.png|RST tree: the root joins EDU 1 as nucleus with an Elaboration satellite covering EDUs 2–4. The list items in that branch are equally ranked.]]

*Xinyu Hu and Xiaojun Wan, [Exploring Discourse Structure in Document-level Machine Translation](https://aclanthology.org/2023.emnlp-main.857/), [Figure 3, panel (c)](https://aclanthology.org/2023.emnlp-main.857.pdf#page=4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tree panel is reproduced; the other panels are in the paper.*

The tree first separates EDU₁ from [2, 4], then EDU₂ from
[3, 4]. Only one split is possible for the last pair.
Because RST can relate groups of units, converting PDTB to
RST involves more than renaming the relations. For example,
[Demberg et al., Section 4.3](https://aclanthology.org/2019.dnd-10.5/)
included 5,141 PDTB relations in their mapping analysis. In
2,662 of these cases, the spans matched directly or differed
only in punctuation or whether they included the connective.

<a id="coherence-stack-pointer"></a>

In [Lin et al., Sections 3–4](https://aclanthology.org/P19-1410/),
segmentation and tree construction are separate decisions.
The segmenter points to the last token of each EDU. In the
figure, ten tokens form six units: the first ends at $x_2$,
the second at $x_4$, and the third at $x_6$. A bidirectional
GRU encodes the sentence. The state at the last token
represents each unit, so $e_3=h_6$ in this example.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/discourse-coherence-2026-11-22/lin-stack-pointer-fig2.png|Lin et al.’s parser shows six EDU boundaries, the pointers at three decoder steps, the stack of pending spans, and the final tree. The first pointer divides the EDUs into 1–3 and 4–6.]]

*Xiang Lin, Shafiq Joty, Prathyusha Jwalapuram, and M Saiful Bari,
[A Unified Linear-Time Framework for Sentence-Level Discourse Parsing, Figure 2](https://aclanthology.org/P19-1410.pdf#page=4),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The crop
retains all three decoder steps and the final tree.*

The stack starts with [1, 6]. On the first step, the decoder
points to $e_3$, producing [1, 3] and [4, 6]. The classifier
assigns `Attribution` with a nucleus on the left and a satellite
on the right. Both spans still need to be parsed. The decoder
takes the left span, [1, 3], and splits it after $e_1$. There
is only one split for [2, 3], so the classifier can immediately
label the relation and nuclearity of its two leaves. The decoder
then splits [4, 6] after $e_4$, leaving [5, 6] for the classifier.
A pointer can split the current span only at a boundary between
its EDUs. If the segmenter missed a token boundary, the parser
cannot add it back.

<a id="coherence-grid"></a>

## Following entities between sentences

An *entity grid* records who or what each sentence mentions.
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов#ie-coreference|Coreference resolution]]
links *she* in the opening example to the editor and *it* to
the manuscript. We hold those links fixed even after changing
the sentence order. Here `S` is a subject, `O` a direct object,
`X` another role, and a dash marks absence. In
[Barzilay and Lapata, Section 3.1](https://aclanthology.org/J08-1001.pdf#page=6),
if a sentence mentions an entity in several roles, the table
records one, preferring `S` over `O` over `X`.

In their paper, sentences are rows. The example below transposes
the grid: columns 1–3 correspond to the three opening sentences.

| Entity | 1 | 2 | 3 |
| --- | --- | --- | --- |
| Editor | S | S | — |
| Manuscript | O | O | — |
| Reviewer | — | X | S |

The editor's transitions are `S→S` and `S→—`; the reviewer's
are `—→X` and `X→S`. There are three entities and two neighboring
sentence pairs. The frequency of `S→S` is $1/6$. In order $1,3,2$,
the editor disappears and then returns, so that frequency is
zero; the reviewer's `X→S` becomes `S→X`. A full analysis
could also track other entities, such as the comments.

<details>
<summary>Check the transitions for three sentences</summary>

~~~python
from collections import Counter

rows = [("S", "O", "-"), ("S", "O", "X"), ("-", "-", "S")]

def transitions(order):
    return Counter((rows[a][i], rows[b][i])
                   for a, b in zip(order, order[1:])
                   for i in range(len(rows[0])))

original = transitions([0, 1, 2])
permuted = transitions([0, 2, 1])
assert sum(original.values()) == sum(permuted.values()) == 6
assert original["S", "S"] == 1 and permuted["S", "S"] == 0
assert original["X", "S"] == 1 and permuted["X", "S"] == 0
print("6 transitions per order; S→S: 1/6 versus 0")
~~~

</details>

<a id="coherence-pair-ranking"></a>

With four symbols there are 16 possible transitions of length
two, including `—→—`. Their frequencies form a vector
$\phi(x)$ for each text. [Barzilay and Lapata, Section 4.1](https://aclanthology.org/J08-1001.pdf#page=11)
score a text by $w^{\mathsf T}\phi(x)$ and learn the weights from
pairs of an original and a permutation. For illustration, give
`S→S` weight 2, `X→S` weight 1, and all other transitions
weight zero. The original scores $2/6+1/6=1/2$, and the
permutation scores zero. These are example weights, not the
paper's learned parameters. If two orders give identical
frequency vectors, this model cannot tell them apart.

The neural model in the figure looks up a vector for each role.
A width-two filter sees `S→S` and then `S→—` for the editor.
After the swap it sees `S→—` and then `—→S`. It learns the
filters and role vectors rather than counting a fixed set of
transitions. Max pooling keeps the strongest responses within
each window; a linear layer gives one score for the document.
The two orders share the same model parameters. Let $s_+$ score
the original and $s_-$ the permutation. The loss is
$\max(0,1-s_++s_-)$. With scores $1.2$ and $0.7$, the ordering
is right but the loss is still $0.5$.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/discourse-coherence-2026-11-22/mohiuddin-neural-entity-grid-fig1.png|Neural entity grid: role symbols become vectors; a convolution reads transitions, pooling combines features, and the final layer gives a coherence score.]]

*Tasnim Mohiuddin, Shafiq Joty, and Dat Tien Nguyen, [Coherence Modeling of Asynchronous Conversations](https://aclanthology.org/P18-1052/), [Figure 1](https://aclanthology.org/P18-1052.pdf#page=4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors show the underlying neural grid of Nguyen and Joty. Their extension to reply threads is in Section 4.*

<a id="coherence-evaluation"></a>

## What a coherence score tests

A reason can attach to a passage many sentences earlier.
Suppose the editor proposes delaying the release at the start
of a letter, lists the finished sections in the middle, and
explains at the end that the remaining revisions will take
another week. The last statement supports the proposal in
the first. In [argument mining, Section 25.5](https://web.stanford.edu/~jurafsky/slp3/25.pdf#page=17),
we can mark those two spans and label the support relation.
Counting transitions between neighboring sentences does not
identify that link.

Sentence permutations hold the words constant. They are imperfect
negatives: independent report items can be reordered without
hurting the text. Conversely, a flawed summary can change a
pronoun or a connective while leaving sentence order intact.
Other useful evaluation pairs substitute a wrong antecedent,
reverse a causal link, or put two dated events in the wrong order.

Scoring a discourse parser asks a different question. For RST,
compare the spans of the nodes, then also require their
nuclearity or relation labels to match. In
[Lin et al., Table 2](https://aclanthology.org/P19-1410.pdf#page=8),
the jointly trained model with gold segmentation gets 97.44
span F1 and 81.70 relation F1. With automatic segmentation in
[Table 3](https://aclanthology.org/P19-1410.pdf#page=9), relation
F1 is 77.52. The settings differ: the second score also
includes boundary errors. For PDTB, we can give the argument
spans and test only the sense, or ask the system to recover
the full relation. Neither score measures how often a model
prefers the original text to a permutation.

A coherent summary can still invent a connection. *The server
went offline, so the editor didn't get the report* reads well,
but the source might only support two separate events. In
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/10 Ответы на вопросы|question answering]],
we will check which passage supports an answer.

## Sources

- Daniel Jurafsky and James H. Martin, [Discourse Coherence](https://web.stanford.edu/~jurafsky/slp3/25.pdf), Sections 25.1–25.5.
- Bonnie Webber et al., [PDTB 3.0 Annotation Manual](https://catalog.ldc.upenn.edu/docs/LDC2019T05/PDTB3-Annotation-Manual.pdf), Sections 2, 3.1, and 5: arguments and relation senses.
- [Barzilay and Lapata, Modeling Local Coherence](https://aclanthology.org/J08-1001/), Section 3: grids, transition features, and ranking.
- [Mohiuddin, Joty, and Nguyen](https://aclanthology.org/P18-1052/), Sections 3.1 and 4 and Figure 1: the neural grid and its extension to reply threads.
- [Lin et al.](https://aclanthology.org/P19-1410/), Sections 2–5 and Figure 2: segmentation, stack-based splitting, and evaluation with gold or predicted boundaries.
- [Hu and Wan](https://aclanthology.org/2023.emnlp-main.857/), Section 2.3 and Figure 3: discourse trees in document translation.
- [Demberg et al.](https://aclanthology.org/2019.dnd-10.5/): differences in segmentation and relation labeling between PDTB and RST.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста|Text summarization]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/10 Ответы на вопросы|Question answering]].
