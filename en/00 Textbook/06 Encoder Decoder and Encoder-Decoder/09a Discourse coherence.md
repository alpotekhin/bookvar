---
title: Discourse coherence
description: "Find relations between passages and test whether the order of sentences preserves the thread of a text."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09a Связность текста.md"
translation_status: current
canonical_revision: "bf90c8973c59c29ab6ebf45f6ba9616ebc7f27e85547b84ee3fc68b01fdd2e39"
translation_reviewed: "2026-11-22"
last_updated: 2026-11-22
last_verified: 2026-11-22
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
every word and reported event survives. The reader now gets the
comments before finding out that the editor sent the manuscript.
A [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста|summary]] can cover all the source
facts and still leave its reader untangling the sequence.

Readers judge coherence by how passages relate and why they occur
in that order. Repeating *manuscript* or referring to it as *it*
keeps the same object in view. Those links between mentions do not
themselves tell us whether one event caused another.

<a id="coherence-relations"></a>

## Cause and effect between passages

In *The server went offline, so the editor didn't get the report*,
*so* points from the outage to the missing report. Write the clauses
as separate sentences and a reader may still infer the same
relation. Nothing in their adjacency guarantees that one caused
the other.

The Penn Discourse Treebank (PDTB) annotates two arguments for a
relation. A simplified annotation for the explicit version is:

| Item | Annotation |
| --- | --- |
| Arg1 | *The server went offline* |
| Connective | *so* |
| Arg2 | *the editor didn't get the report* |
| Sense | `Cause.Result`: Arg2 presents the effect |

For an explicit relation, Arg2 is the argument syntactically
associated with its connective. In *The editor didn't get the report
because the server went offline*, Arg2 is the cause and the sense
is `Cause.Reason`. For an implicit relation, an annotator may try
inserting *as a result* even though it is absent from the text.
The PDTB hierarchy also distinguishes time, comparison, and
relations such as conjunction and elaboration under *Expansion*.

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

Lin et al.'s sentence-level parser first segments the sentence.
It then splits the EDU sequence top-down. With four units it
can split after the first, second, or third; the tree above
requires a split after EDU₁, followed by splits inside the
right branch. It predicts a relation and nuclearity for each
split. If the segmenter misses the boundary after EDU₁, that
tree is no longer available. Segmentation, node spans, nuclearity,
and relation labels can therefore be evaluated separately.

<a id="coherence-grid"></a>

## Following entities between sentences

An *entity grid* follows what the text mentions from one sentence
to the next. Rows are sentences and columns are discourse
entities. [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов#ie-coreference|Coreference resolution]]
puts *she* under the editor and *it* under the manuscript.
Here `S` is a subject, `O` a direct object, `X` another kind
of mention, and a dash is absence.

| Sentence | Editor | Manuscript | Reviewer |
| --- | --- | --- | --- |
| 1. The editor received the manuscript. | S | O | — |
| 2. She sent it to the reviewer. | S | O | X |
| 3. The reviewer returned comments. | — | — | S |

The editor's transitions are `S→S` and `S→—`; the reviewer's
are `—→X` and `X→S`. There are three columns and two neighboring
row pairs. The frequency of `S→S` is $1/6$. In order $1,3,2$,
the editor disappears and then returns, so that frequency is
zero; the reviewer's `X→S` becomes `S→X`. We held the three
columns fixed for the calculation. A full analysis could also
track other entities, such as the comments.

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

Barzilay and Lapata learn a ranking function from transition
frequencies. A neural grid instead learns features from the
ordered roles. In the figure, each role becomes a vector and
a one-dimensional filter slides down an entity's column,
covering neighboring sentences. Max pooling keeps strong
filter responses, and a final layer scores the document.
Training favors the original sentence order over a permutation.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/discourse-coherence-2026-11-22/mohiuddin-neural-entity-grid-fig1.png|Neural entity grid: role symbols become vectors; a convolution reads transitions, pooling combines features, and the final layer gives a coherence score.]]

*Tasnim Mohiuddin, Shafiq Joty, and Dat Tien Nguyen, [Coherence Modeling of Asynchronous Conversations](https://aclanthology.org/P18-1052/), [Figure 1](https://aclanthology.org/P18-1052.pdf#page=4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors show the underlying neural grid of Nguyen and Joty. Their extension to reply threads is in Section 4.*

<a id="coherence-evaluation"></a>

## What a coherence score tests

Sentence permutations hold the words constant. They are imperfect
negatives: independent report items can be reordered without
hurting the text. Conversely, a flawed summary can change a
pronoun or a connective while leaving sentence order intact.
Other useful evaluation pairs substitute a wrong antecedent,
reverse a causal link, or put two dated events in the wrong order.

Scoring a discourse parser asks a different question. For RST,
compare the spans of the nodes, then also require their
nuclearity or relation labels to match. For PDTB, either give
the argument spans and test only the sense, or require the
system to recover the full relation. Neither score is the same
as the proportion of text pairs ranked in the intended order.

A coherent summary can still invent a connection. *The server
went offline, so the editor didn't get the report* reads well,
but the source might only support two separate events. The
next chapter has the same check for question answering: match
a plausible answer to the passage that actually supports it.

## Sources

- Daniel Jurafsky and James H. Martin, [Discourse Coherence](https://web.stanford.edu/~jurafsky/slp3/25.pdf), Sections 25.1–25.4.
- [Barzilay and Lapata, Modeling Local Coherence](https://aclanthology.org/J08-1001/), Section 3: grids, transition features, and ranking.
- [Mohiuddin, Joty, and Nguyen](https://aclanthology.org/P18-1052/), Sections 3.1 and 4 and Figure 1: the neural grid and its extension to reply threads.
- [Lin et al.](https://aclanthology.org/P19-1410/), Sections 2–4: segmentation, recursive splits, and evaluation.
- [Hu and Wan](https://aclanthology.org/2023.emnlp-main.857/), Section 2.3 and Figure 3: discourse trees in document translation.
- [Demberg et al.](https://aclanthology.org/2019.dnd-10.5/): differences in segmentation and relation labeling between PDTB and RST.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста|Text summarization]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/10 Ответы на вопросы|Question answering]].
