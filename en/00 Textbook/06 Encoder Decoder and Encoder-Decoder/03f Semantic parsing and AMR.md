---
title: Semantic parsing and AMR
description: "From a sentence to a meaning graph: concepts and roles, shared nodes, negation scope, SPRING, and Smatch."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR.md"
translation_status: current
canonical_revision: "cf80a660cb7fda6fe2d5c55789c8a7c9ce55c5f727325f8cf27b0af2a7e642b8"
translation_reviewed: "2026-11-30"
last_updated: 2026-11-30
last_verified: 2026-11-30
reference_terms:
  - label: "Meaning graphs and AMR"
    anchor: amr-graph
  - label: "Negation scope in AMR"
    anchor: amr-negation
  - label: "AMR parsing as sequence prediction"
    anchor: amr-linearization
  - label: "Smatch: comparing graphs by triples"
    anchor: amr-smatch
primary_sources:
  - https://aclanthology.org/W13-2322/
  - https://aclanthology.org/2023.emnlp-main.662/
  - https://ojs.aaai.org/index.php/AAAI/article/view/17489
  - https://aclanthology.org/P13-2131/
  - https://github.com/snowblink14/smatch/tree/c01a838f39f25e7a424a65337dbd5f7540cc20f8
previous: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте]]"
next: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer]]"
---

*The boy wants to go* mentions the boy once. He nevertheless has
two roles: he does the wanting, and he is the one who would go.
If we store the arguments of the two verbs separately, we still
need to say that they refer to the same person. A graph can give
the same node two incoming edges.

<a id="amr-graph"></a>

## From a sentence to a graph

**Semantic parsing** maps a sentence to a formal representation
of its meaning. Abstract Meaning Representation (AMR) uses a
rooted, directed graph. Its nodes represent participants, events,
and other concepts; labeled edges specify their relationships.
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей|Semantic role labeling]]
already introduced PropBank argument inventories. AMR connects
nodes rather than spans, and a single graph can contain arguments
of several predicates.

A semantic parser can also target a different representation.
A flight search system might map *flights from Kazan to Samara*
to `origin=Kazan` and `destination=Samara`, then pass those
fields to a timetable query. That representation depends on the
application's schema. AMR instead records relationships among
concepts in the sentence.

The [original AMR paper](https://aclanthology.org/W13-2322.pdf#page=2)
shows several ways to write the graph for the sentence about the boy.
Here it is in PENMAN notation, with the current capitalization of
role labels:

~~~text
(w / want-01
   :ARG0 (b / boy)
   :ARG1 (g / go-01
            :ARG0 b))
~~~

`(w / want-01)` introduces the variable `w` for an instance of
`want-01`. The number after the hyphen identifies a predicate sense,
not a node. For `want-01`, `:ARG0` identifies who wants something,
and `:ARG1` points to the desired event. Inside `go-01`, `:ARG0 b`
points back to the boy. Writing `:ARG0 (c / boy)` instead would add
a second boy. The two incoming edges at `b` form a *reentrancy*.

In a [[00 Учебник/02 Представление текста и токенизация/04 Синтаксический разбор|dependency tree]],
nodes correspond to words, and `boy` cannot have two parents. AMR
nodes need not correspond one-to-one to words; for example, the
graph has no node for `the`. It does not preserve exact wording
or word order, so we cannot recover the original sentence verbatim.

In the GrAPES example *The mechanic ran across the room to the
centrifuge and turned it off*, a pronoun signals a shared node.
The `and` root has two branches, `run-02` and `turn-off-07`.
Follow the `destination` edge from `run-02` and the `ARG1` edge
from `turn-off-07`: they reach the same `centrifuge` node.
Pointing the second edge to `room` would change what the graph
says was turned off. The two `ARG0` edges both reach `mechanic`,
the person who ran and turned off the centrifuge.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/amr-2026-11-30/grapes-amr-fig1.png|The and root branches to run-02 and turn-off-07. The destination and ARG1 edges share the centrifuge node, and two ARG0 edges share the mechanic.]]

*Jonas Groschwitz, Shay B. Cohen, Lucia Donatelli, and Meaghan Fowlie, [GrAPES](https://aclanthology.org/2023.emnlp-main.662/), [Figure 1](https://aclanthology.org/2023.emnlp-main.662.pdf#page=1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Complete graph extracted without changing its labels.*

<a id="amr-negation"></a>

## What does the negation apply to?

Compare two readings: *it is not the case that the boy wants
to go* and *the boy wants not to go*. The first denies the desire;
the second places the negation inside what the boy wants. For the
first reading, attach `:polarity -` to `want-01`:

~~~text
(w / want-01
   :ARG0 (b / boy)
   :ARG1 (g / go-01
            :ARG0 b)
   :polarity -)
~~~

For the second, attach the same attribute to `go-01`. This graph
also uses new variable names; the renaming has no semantic effect:

~~~text
(x / want-01
   :ARG0 (y / boy)
   :ARG1 (z / go-01
            :ARG0 y
            :polarity -))
~~~

Both graphs contain `go-01`, but neither asserts that the boy
went. That event is embedded in the content of a desire.
An [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов#ie-events|event extraction system]]
cannot record the departure as an observed event based on that
node alone. Here the two readings are specified in advance. In
ordinary text the scope can depend on context, so the position
of *not* alone cannot determine the attachment.

<a id="amr-linearization"></a>

## How a model learns to produce the graph

Training pairs contain a sentence and its annotated graph.
To use an [[00 Учебник/05 Attention и Transformer/03 Полный Transformer|encoder–decoder]],
serialize the graph into a sequence. Start at `want-01`, write
the entire `:ARG0` branch, then the `:ARG1` branch with its
nested `go-01`, and finally the polarity attribute of `want-01`.
The closing parentheses tell us where each branch ends. This is
a depth-first traversal.

In [SPRING](https://ojs.aaai.org/index.php/AAAI/article/view/17489),
Bevilacqua et al. fine-tune BART on such pairs. Their depth-first
variant uses special node tokens. In the paper's notation, the
branch for the boy could begin with `( <R1> boy )`; underneath
`go-01`, `:ARG0 <R1>` refers to the same node. Introducing a
node with a concept label and referring to its identifier are
different operations. The authors add frequent role and frame
labels to BART's vocabulary so the tokenizer need not split
them into long sequences of subtokens. Their paper compares
[PENMAN, depth-first, and breadth-first linearizations](https://ojs.aaai.org/index.php/AAAI/article/download/17489/17296#page=3).

The encoder reads the input sentence. The decoder learns to
predict the next token given the gold prefix; at inference, it
continues the prefix it generated. After generation, the system
reads that string back into a graph, resolving references and
checking its nesting. SPRING repairs some syntax errors after
decoding, such as unbalanced parentheses. A syntactically valid
graph can still attach `:polarity -` to the wrong predicate.

<a id="amr-smatch"></a>

## Comparing two graphs

Smatch compares triples extracted from the graphs. The first
graph with negation has three concept labels, three argument
edges, and one polarity attribute. The
[reference implementation](https://github.com/snowblink14/smatch/tree/c01a838f39f25e7a424a65337dbd5f7540cc20f8)
adds a `TOP` attribute to mark the root, for eight triples in total.

Take the first graph as gold and the second as the prediction.
A literal string comparison would reject even identical graphs
with different variable names. Smatch searches for the one-to-one
node mapping that maximizes triple matches. Here
`x → w`, `y → b`, and `z → g` match the three concept labels,
the three argument edges, and the root. The remaining triple
attaches negation to `want-01` in the gold graph but to `go-01`
in the prediction. No other mapping can match all eight:
the three distinct concept labels already determine the mapping.
Precision and recall are both $7/8$, so their harmonic mean is $0.875$.

For large graphs, trying every mapping is too expensive.
The reference implementation improves initial mappings by local
moves and runs the search from several starting points.
A high score also does not guarantee any particular edge.
In [GrAPES](https://aclanthology.org/2023.emnlp-main.662/),
the example with the centrifuge illustrates a more specific check:
do the destination of the run and the object turned off point to
the same node? Where negation determines a downstream decision,
scope deserves a similarly targeted check.

## Sources

- Laura Banarescu et al., [Abstract Meaning Representation for Sembanking](https://aclanthology.org/W13-2322/), Sections 2–3: graphs, PENMAN, reentrancies, and negation.
- Michele Bevilacqua, Rexhina Blloshmi, and Roberto Navigli, [One SPRING to Rule Them Both](https://ojs.aaai.org/index.php/AAAI/article/view/17489), Sections 3.1–3.3: linearization, vocabulary expansion, and graph reconstruction.
- Shu Cai and Kevin Knight, [Smatch](https://aclanthology.org/P13-2131/), Sections 2–3: variable mapping and heuristic search.
- Jonas Groschwitz et al., [GrAPES](https://aclanthology.org/2023.emnlp-main.662/), Sections 3 and 5 and Appendix B.2: separate checks for coreference and other reentrancies.
- Daniel Jurafsky and James H. Martin, [Logical Representations of Sentence Meaning](https://web.stanford.edu/~jurafsky/slp3/H.pdf), Section H.1: AMR alongside logical formulas and slot-filling representations.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте|Word senses in context]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer|T5 — text-to-text Transformer]]. Here the decoder wrote out a graph. T5 also expresses translations and class labels as output sequences.
