---
title: Semantic parsing and AMR
description: "Meaning graphs and logical forms: shared nodes, negation and quantifier scope, SPRING, and Smatch."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR.md"
translation_status: current
canonical_revision: "6cc2f9a688d6fac6a32f95a73933b81e32142d71e64112059989edddb22849ef"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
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
  - https://aclanthology.org/2022.coling-1.485/
  - https://aclanthology.org/P13-2131/
  - https://github.com/snowblink14/smatch/tree/c01a838f39f25e7a424a65337dbd5f7540cc20f8
previous: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте]]"
next: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer]]"
---

In *The boy wants to go*, the noun phrase *the boy* fills a role for
both verbs. The boy wants to go, and he is the one who would go.
If we store the arguments of the two verbs separately, we still
need to say that they refer to the same person. A graph can give
the same node two incoming edges.

<a id="amr-graph"></a>

## From a sentence to a graph

A semantic parser gives a program a structured account of what
a sentence says. For a flight search, *from Kazan to Samara*
might yield `origin=Kazan` and `destination=Samara`. A request for
*from Samara to Kazan* swaps the fields while naming the same cities.

Abstract Meaning Representation (AMR) is not tied to that search
schema. It uses a rooted, directed graph whose nodes represent
participants, events, and other concepts. Its labeled edges record
their relationships. Predicates use the PropBank roles from the
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей|semantic roles chapter]].
Here a role connects graph nodes, so several predicates can share
one participant.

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
`want-01`. The suffix `-01` selects a PropBank sense, so renaming `w`
does not change it. For `want-01`, `:ARG0` identifies who wants something,
and `:ARG1` points to the desired event. Inside `go-01`, `:ARG0 b`
points back to the boy. Writing `:ARG0 (c / boy)` instead would add
a second `boy` node. The two incoming edges at `b` form a *reentrancy*.

An `:ARG0` edge points from predicate to argument. Writing the relation
from `b` to `w` as [`:ARG0-of`](https://aclanthology.org/W13-2322.pdf#page=3)
keeps the same role assignment: the boy is the one who wants to go. The chosen root is still part of the graph.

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
to go* and *the boy wants not to go*. The first allows indifference:
he need not want to go or want to stay. The second says he wants
not to go. For the first reading, attach `:polarity -` to `want-01`:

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

In both graphs `go-01` describes the content of a desire. Its
presence identifies the action under discussion; it does not assert
that the boy went.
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

Ordinary AMR edges tell us who owns what. Marking the owner with
*every* does not settle whether all owners share one donkey. In a
[2019 UMR proposal](https://aclanthology.org/W19-3303.pdf#page=3),
Pustejovsky, Xue, and Lai put quantifier order in a separate `scope`
node (UMR stands for Uniform Meaning Representation). In their diagram,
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

Let $D(d)$ mean that $d$ is a desk, $C(c)$ that $c$ is a computer,
and $L(c,d)$ that computer $c$ is on desk $d$. The outer quantifier
chooses a desk and the inner one a computer:

$$
\forall d\,(D(d)\to\exists c\,(C(c)\land L(c,d))).
$$

With two desks, different computers may satisfy the inner condition.
If only one desk has a computer, the formula is false. Reversing the
`scope` edges would change the quantifier order without changing the
roles of `be-located-at-91`.

### Events and their participants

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

Each training example pairs a sentence with an annotated graph.
To fine-tune an [[00 Учебник/05 Attention и Transformer/03 Полный Transformer|encoder–decoder]],
first write the graph as a string. A depth-first traversal starts
at `want-01`, finishes its `:ARG0` branch, and then follows
`:ARG1` to `go-01`. A closing parenthesis returns to the parent.

[SPRING](https://ojs.aaai.org/index.php/AAAI/article/download/17489/17296#page=3)
uses tokens such as `<R0>` and `<R1>` in place of variable names.
The depth-first variant drops the PENMAN slash. The graph from
the start of the chapter can be written as follows:

~~~text
(<R0> want-01
   :ARG0 (<R1> boy)
   :ARG1 (<R2> go-01
            :ARG0 <R1>))
~~~

`(<R1> boy)` introduces a node with a concept label.
The final `:ARG0 <R1>` only adds an edge to that node. The
reconstructed graph has three nodes, even though `<R1>`
occurs twice. Cheng et al. show the same structure with
`play-01` instead of `go-01`: both black `ARG0` edges end at
the node labeled `boy`.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/amr-2026-11-30/cheng-bibl-amr-linearization-fig1.png|The left side shows the sentence and depth-first string. R1 is introduced with boy and later used by play-01. In the graph at right both ARG0 edges share that node.]]

*Ziming Cheng, Zuchao Li, and Hai Zhao, [BiBL: AMR Parsing and Generation with Bidirectional Bayesian Learning](https://aclanthology.org/2022.coling-1.485/), [Figure 1](https://aclanthology.org/2022.coling-1.485.pdf#page=1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original figure with its labels intact.*

SPRING compares this format with PENMAN and breadth-first traversal.
The latter lists the root's neighbors before writing `<stop>` and
moving on to their branches. All three strings can represent the same
graph, but each training example needs a particular target sequence.
The authors add pointers and frequent frame and edge labels to BART's
vocabulary so they need not be assembled from subwords.

For parsing, the encoder reads the input sentence. The decoder
learns the next token from the gold prefix: for instance, after
`(<R2> go-01 :ARG0` it should predict `<R1>`. At inference
it continues its own output. Postprocessing can close a missing
parenthesis. If the decoder produced `(<R3> boy)` instead of a
reference, the parentheses are fine; repairing the syntax cannot
restore the shared node.

In the reverse task, AMR-to-text, the encoder reads a linearized
graph and the decoder writes a sentence. SPRING fine-tunes separate
models of the same architecture for the two directions. A sentence
can convey the graph's meaning without reproducing the original wording.

<a id="amr-smatch"></a>

## Comparing two graphs

Smatch extracts triples from each graph. The first graph with
negation contains `(instance, w, want-01)`, `(ARG0, g, b)`,
and `(polarity, w, -)`, among others. In all there are three
concept labels, three argument edges, and one polarity attribute.
The [reference implementation](https://github.com/snowblink14/smatch/tree/c01a838f39f25e7a424a65337dbd5f7540cc20f8)
also counts `(TOP, w, top)`, for eight triples.

Take this graph as the gold answer and the one with negation on
`go-01` as the prediction. Variable names are arbitrary. Before
counting matches, Smatch aligns the nodes, without mapping two
nodes in one graph to the same node in the other. The mapping
`x → w`, `y → b`, `z → g` preserves three concept labels,
three edges, and the root. But `(polarity, g, -)` does not match
`(polarity, w, -)`. All eight cannot match, since the distinct
concept labels already fix a mapping that disagrees on negation.
If $m$ triples match, precision divides $m$ by the predicted
triple count and recall divides it by the gold count. Both are
$7/8$ here, so $F_1=0.875$.

<a id="amr-smatch-reentrancy"></a>

### Scoring a duplicated participant

Use the original graph without negation as gold (seven triples).
Suppose the prediction puts `:ARG0 (c / boy)` under `go-01`
instead of `:ARG0 b`. It now has eight triples because it
has a second `instance` triple for `boy`. An alignment can
match the edge to the boy from `want-01` or the edge from
`go-01`, but not both: that would map `b` and `c` to a
single gold node. Matching the nodes with the same names keeps
three concept labels, two edges, and the root. Six is the maximum.
Precision is $6/8$, recall is $6/7$, and $F_1=2\cdot6/(8+7)=0.8$.

Trying every alignment is too expensive for larger graphs.
[Smatch's heuristic](https://aclanthology.org/P13-2131.pdf#page=3)
tries moving a match to a free node or swapping two matches.
It takes the best improving move and stops when no move improves
the count. Several starts help avoid a poor local optimum, but
do not guarantee the best alignment.

Both examples lose one gold triple, but one changes the scope
of negation and the other changes the number of participants.
[GrAPES, Section 4](https://aclanthology.org/2023.emnlp-main.662.pdf#page=5)
scores specific phenomena. For example, given `run-02` and
`centrifuge`, we can check whether `:destination` connects them.
If the parser labels the centrifuge `machine`, that edge check
also fails. GrAPES therefore checks separately whether the required
nodes exist. Its coreference check asks whether the destination
and the object turned off share one node.

## Sources

- Laura Banarescu et al., [Abstract Meaning Representation for Sembanking](https://aclanthology.org/W13-2322/), Sections 2–3: graphs, PENMAN, reentrancies, and negation.
- Michele Bevilacqua, Rexhina Blloshmi, and Roberto Navigli, [One SPRING to Rule Them Both](https://ojs.aaai.org/index.php/AAAI/article/view/17489), Sections 3.1–3.3: linearization, vocabulary expansion, and graph reconstruction.
- Ziming Cheng, Zuchao Li, and Hai Zhao, [BiBL](https://aclanthology.org/2022.coling-1.485/), Figure 1: a sentence, its graph, and its pointer serialization.
- Shu Cai and Kevin Knight, [Smatch](https://aclanthology.org/P13-2131/), Sections 2–3: variable mapping and heuristic search.
- Jonas Groschwitz et al., [GrAPES](https://aclanthology.org/2023.emnlp-main.662/), Sections 3 and 5 and Appendix B.2: separate checks for coreference and other reentrancies.
- Daniel Jurafsky and James H. Martin, [Logical Representations of Sentence Meaning](https://web.stanford.edu/~jurafsky/slp3/H.pdf), Sections H.1 and H.3–H.5: representations, quantifiers, lambda notation, truth conditions, event variables, and description logics.
- Gaurav Kamath et al., [Scope Ambiguities in Large Language Models](https://aclanthology.org/2024.tacl-1.41/), Section 1 and Figure 1: two readings of one sentence.
- James Pustejovsky, Nianwen Xue, and Kenneth Lai, [Modeling Quantification and Scope in Abstract Meaning Representations](https://aclanthology.org/W19-3303/), Sections 2–3 and examples (11)–(13): quantifier order in an extension of AMR and translation into a logical form.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте|Word senses in context]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer|T5 — text-to-text Transformer]]. Here the decoder wrote out a graph. T5 also expresses translations and class labels as output sequences.
