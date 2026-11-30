---
title: Semantic parsing and AMR
description: "Meaning graphs and logical forms: shared nodes, negation and quantifier scope, SPRING, and Smatch."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR.md"
translation_status: current
canonical_revision: "233f5623dccedac89ed0cc97859a1dbc3e7e1ea7dff0fc63186d66dd3506e668"
translation_reviewed: "2026-11-30"
last_updated: 2026-11-30
last_verified: 2026-11-30
reference_terms:
  - label: "Meaning graphs and AMR"
    anchor: amr-graph
  - label: "Negation scope in AMR"
    anchor: amr-negation
  - label: "Logical form and quantifier scope"
    anchor: amr-quantifiers
  - label: "Composing the meanings of noun phrases"
    anchor: amr-composition
  - label: "Representing quantifier scope in UMR"
    anchor: amr-umr
  - label: "AMR parsing as sequence prediction"
    anchor: amr-linearization
  - label: "Smatch: comparing graphs by triples"
    anchor: amr-smatch
primary_sources:
  - https://aclanthology.org/W13-2322/
  - https://aclanthology.org/2023.emnlp-main.662/
  - https://web.stanford.edu/~jurafsky/slp3/H.pdf
  - https://aclanthology.org/2024.tacl-1.41/
  - https://aclanthology.org/W19-3303/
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

<a id="amr-quantifiers"></a>

## A donkey for each farmer or one donkey for all?

*Every farmer owns a donkey* can be true when Anna and Boris own
different donkeys. On one reading, each farmer owns at least one
donkey. On the other, there must be a donkey all the
farmers own. Both readings relate a farmer to a donkey through
ownership. They differ in when the donkey is chosen.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/logical-form-2026-11-30/kamath-scope-fig1-top.png|Four farmers appear with several donkeys at left. The same four farmers appear with one donkey at right.]]

*Gaurav Kamath, Sebastian Schuster, Sowmya Vajjala, and Siva Reddy,
[Scope Ambiguities in Large Language Models, Figure 1](https://aclanthology.org/2024.tacl-1.41.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The crop retains the two illustrated readings and excludes the experiment diagrams.*

In first-order logic, let $F(x)$ mean that $x$ is a farmer,
$D(y)$ that $y$ is a donkey, and $O(x,y)$ that $x$ owns $y$.
The first two predicates test a property of an object, the third
a relation between two objects. The symbol $\forall$ requires
that a condition hold for all substitutions; $\exists$ requires
at least one. In the surface reading, the farmer quantifier is
on the outside:

$$
\forall x\,(F(x)\to \exists y\,(D(y)\land O(x,y))).
$$

For each object satisfying $F(x)$, find a $y$ for which both
$D(y)$ and $O(x,y)$ hold. For other objects we need not check
ownership: the implication is true when $F(x)$ is false.
Since $\exists y$ is in the scope of $\forall x$, the donkey
may change with the farmer, but it need not change. In the
inverse reading we start with a donkey and ask whether every
farmer owns it:

$$
\exists y\,(D(y)\land \forall x\,(F(x)\to O(x,y))).
$$

Suppose that, in our model, Anna owns only $d_1$ and Boris owns
only $d_2$. The first formula is true: use $d_1$ for Anna
and $d_2$ for Boris. The second is false: either choice leaves
one of the farmers without that donkey. If both own $d_1$,
both formulas are true, even if they each own other donkeys
too. The inverse reading entails the surface reading because
the shared donkey can be used for each farmer. The surface
reading neither requires nor rules out shared ownership.

<a id="amr-composition"></a>

### How the noun phrases give us the formula

The syntax gives us the subject *every farmer* and the verb phrase
*owns a donkey*. Let the verb denote the relation $O(x,y)$.
Each noun phrase takes a condition $P$ on one object and turns it
into a statement:

$$
\begin{aligned}
Q_F(P)&=\forall x\,(F(x)\to P(x)),\\
Q_D(P)&=\exists y\,(D(y)\land P(y)).
\end{aligned}
$$

For instance, if $P$ is *owns* $d_1$, $Q_F(P)$ says that every
farmer owns $d_1$. To attach *a donkey* to *owns*, leave the
owner $x$ open for now. The notation $\lambda y.\,O(x,y)$
is a one-argument condition: supply an object to test whether
$x$ owns it. Apply $Q_D$ to obtain $\exists y\,(D(y)\land O(x,y))$.
This is a condition on the owner. Applying $Q_F$ to it gives
the surface reading.

For the inverse reading, leave the donkey $y$ open. Apply
$Q_F$ to $\lambda x.\,O(x,y)$, giving the condition that every
farmer owns this donkey. Then $Q_D$ asks whether a donkey
satisfies that condition. The ordinary verb phrase combines
the verb and object before the subject. Getting the inverse
reading requires a way to choose scope separately from that
composition order. The two readings have the same word order;
context can help us choose between them.

<a id="amr-umr"></a>

### Representing scope in a graph

In ordinary AMR, argument roles say who owns what. Even if a
graph marks *every*, it need not tell us whether the same object
must satisfy the relation for all owners. Pustejovsky, Xue,
and Lai proposed an extension, Uniform Meaning Representation
(UMR), with a separate `scope` node. In their diagram,
`be-located-at-91` still links a computer to a desk. The
dashed `pred` edge identifies the predicate. The other edges
from `scope` specify the quantifier order: `ARG0` points to
the desk and `ARG1` to the computer. The formula says that for
every desk there is a computer located on it. The solid edges
give the different roles of the original predicate: its `ARG0`
is the object located, and its `ARG1` is the location.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/logical-form-2026-11-30/pustejovsky-umr-example11.png|Dashed edges from scope point to be-located-at-91 as pred, desk as ARG0, and computer as ARG1. The solid edges from the predicate use the opposite argument order.]]

*James Pustejovsky, Nianwen Xue, and Kenneth Lai,
[Modeling Quantification and Scope in Abstract Meaning Representations, example (11b)](https://aclanthology.org/W19-3303.pdf#page=4),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The crop retains the full graph and all its labels.*

The graph and formula can be related even with a single quantifier.
In the earlier example let $m$ name the mechanic and $c$ the
centrifuge. *The mechanic turned off the centrifuge* asserts
that there is a turning-off event $e$ with those two participants:

$$
\exists e\,(\mathrm{Off}(e)\land A(e,m)\land T(e,c)).
$$

Here $A$ identifies the agent and $T$ the affected object.
Adding *at noon* adds a time condition on the same $e$ without
changing the arity of the other predicates. The stronger statement
entails the statement without the time condition. In the example
about wanting to go, we cannot assert a departure in this way:
`go-01` occurs inside the content of a desire.

### What follows from the formula

Suppose *every farmer owns a donkey* is a rule and *Anna is a farmer*
is a fact. Substitute Anna for $x$ in the first formula. The antecedent
is true, so Anna owns at least one donkey. That inference does not
identify the donkey. In the example with $d_1$ and $d_2$, we specified
all the ownership facts in our model. An incomplete knowledge base
may lack an ownership record even when the relation holds.

Description logics express rules about classes of objects and
binary relations between them. We can write the same rule as

$$
\mathsf{Farmer}\sqsubseteq\exists\,\mathsf{owns}.\mathsf{Donkey}.
$$

The class on the right contains objects that own at least one
donkey. The symbol $\sqsubseteq$ says that every farmer belongs to
that class. The rule goes in the terminology (TBox), while
$\mathsf{Farmer}(\mathsf{Anna})$ is a fact about an individual
(ABox). Knowing only that Anna owns a donkey would not make her
a farmer: the inclusion goes in just one direction.

<a id="amr-linearization"></a>

## How a model learns to produce the graph

AMR training pairs contain a sentence and its annotated graph.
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
- Daniel Jurafsky and James H. Martin, [Logical Representations of Sentence Meaning](https://web.stanford.edu/~jurafsky/slp3/H.pdf), Sections H.1 and H.3–H.5: representations, quantifiers, lambda notation, truth conditions, event variables, and description logics.
- Gaurav Kamath et al., [Scope Ambiguities in Large Language Models](https://aclanthology.org/2024.tacl-1.41/), Section 1 and Figure 1: two readings of one sentence.
- James Pustejovsky, Nianwen Xue, and Kenneth Lai, [Modeling Quantification and Scope in Abstract Meaning Representations](https://aclanthology.org/W19-3303/), Sections 2–3 and examples (11)–(13): quantifier order in an extension of AMR and translation into a logical form.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте|Word senses in context]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer|T5 — text-to-text Transformer]]. Here the decoder wrote out a graph. T5 also expresses translations and class labels as output sequences.
