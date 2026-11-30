---
title: Syntactic parsing
description: "Constituency and dependency trees: CKY, PCFGs, Combinatory Categorial Grammar, stack transitions, and graph-based decoding."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/02 Представление текста и токенизация/04 Синтаксический разбор.md"
translation_status: current
canonical_revision: "828538adbf468361ef4c5d63c017575cd95090cbb8da9ee6635d4e615af976d0"
translation_reviewed: "2026-11-30"
last_updated: 2026-11-30
last_verified: 2026-11-30
reference_terms:
  - label: "Constituency and dependency trees"
    anchor: syntax-two-trees
  - label: "CKY constituency parsing"
    anchor: syntax-cky
  - label: "Chomsky normal form"
    anchor: syntax-cnf
  - label: "Rule and parse probabilities in a PCFG"
    anchor: syntax-pcfg
  - label: "Inside–outside and PCFG estimation"
    anchor: syntax-inside-outside
  - label: "Lexicalized PCFGs"
    anchor: syntax-lexicalized
  - label: "Lexical categories in CCG"
    anchor: syntax-ccg
  - label: "Type raising and composition in CCG"
    anchor: syntax-ccg-composition
  - label: "Supertags and CCG parsing"
    anchor: syntax-supertags
  - label: "Arcs in Universal Dependencies"
    anchor: syntax-ud
  - label: "The arc-standard dependency parser"
    anchor: syntax-arc-standard
  - label: "Chu–Liu/Edmonds dependency decoding"
    anchor: syntax-graph
  - label: "Biaffine arc scores"
    anchor: syntax-biaffine
  - label: "Evaluating syntactic parses"
    anchor: syntax-evaluation
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/19.pdf
  - https://web.stanford.edu/~jurafsky/slp3/20.pdf
  - https://web.stanford.edu/~jurafsky/slp3/E.pdf
  - https://web.stanford.edu/~jurafsky/slp3/F.pdf
  - https://aclanthology.org/W16-5901/
  - https://aclanthology.org/2020.emnlp-main.392/
  - https://aclanthology.org/J03-4003/
  - https://aclanthology.org/2020.tacl-1.42/
  - https://web.stanford.edu/~jurafsky/slp3/G.pdf
  - https://aclanthology.org/2021.cmcl-1.3/
  - https://aclanthology.org/N16-1026/
  - https://link.springer.com/article/10.1007/s10579-025-09826-3
  - https://aclanthology.org/P17-1076/
  - https://aclanthology.org/D14-1082/
  - https://aclanthology.org/2020.emnlp-main.390/
  - https://aclanthology.org/K17-3002/
  - https://universaldependencies.org/u/dep/root.html
  - https://universaldependencies.org/format.html
---

In *I saw a man with a telescope*, the observer may have used the
telescope, or the man may have had it. On the first reading, *with a
telescope* describes how the observer saw the man. On the second,
it describes which man the observer saw. The part-of-speech tags
are the same on both readings. To tell them apart, we need to see
where the phrase attaches.

<a id="syntax-two-trees"></a>

## Constituents and dependencies

A constituency tree divides a sentence into nested phrases. `NP`
stands for noun phrase, `VP` for verb phrase, and `PP` for
prepositional phrase. On both readings, `[PP with [NP a telescope]]`
is one phrase. The brackets show where it attaches within the verb
phrase. Part-of-speech tags are omitted.

~~~text
The observer has the telescope:
[VP [VP saw [NP a man]]
    [PP with [NP a telescope]]]

The man has the telescope:
[VP saw
    [NP [NP a man] [PP with [NP a telescope]]]]
~~~

In the first tree, the `PP` and the shorter verb phrase `saw a man`
are siblings under `VP`. In the second, the `PP` sits inside an
`NP` that covers `a man with a telescope`. In either case, the full
sentence `S` joins the subject `I` with the outer verb phrase.

A dependency tree uses words as nodes and draws arcs from heads to
dependents. The figure shows both annotations for one Italian sentence.
Above the words, `PP` covers *in puro stile scream*. Below the words,
the corresponding attachment is the `obl` arc from *cantata* to
*stile*. The preposition *in* has its own `case` arc from *stile*.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/syntax-2026-11-22/parallel-trees-fig1.png|A phrase tree above La canzone è cantata in puro stile scream contains a PP. Dependency arcs below run from cantata to stile and from stile to in.]]

*Chiara Alzetta, Alessio Miaschi, Felice Dell’Orletta, Giulia Venturi, and Simonetta Montemagni,
[Parallel Trees, Figure 1](https://link.springer.com/article/10.1007/s10579-025-09826-3#Fig1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original figure, unchanged.*

In [[#syntax-ud|Universal Dependencies]], *telescope* is the head of
*with a telescope* on both readings. If the observer used it, the arc is
`saw → telescope`. If the man had it, the arc is `man → telescope`.
Moving the phrase in the constituency tree changes the incoming arc
to *telescope* in the dependency tree.

<a id="syntax-cky"></a>

## How CKY builds parses bottom up

Number the boundaries between the words. A span $[i,j)$ runs from
boundary $i$ up to boundary $j$; the first word occupies $[0,1)$.

~~~text
0 I 1 saw 2 a 3 man 4 with 5 a 6 telescope 7
~~~

A small context-free grammar is enough for this sentence. The symbol
on the left of an arrow names a category. The right side contains
either a word or two adjacent categories. For example, `NP → D N`
allows a determiner and a noun to form a noun phrase. The vertical bar
separates alternative rules. `NP → I` stands in for a more detailed
analysis of the pronoun.

~~~text
S  → NP VP
VP → V NP  | VP PP
NP → D N   | NP PP
PP → P NP

NP → I     V → saw     D → a
N  → man | telescope   P → with
~~~

Fill a chart with the single words first. Span $[2,3)$ has category
`D` and $[3,4)$ has `N`. For a longer span $[i,j)$, try each interior
boundary $k$. If the chart contains `B` on $[i,k)$ and `C` on
$[k,j)$ and the grammar has `A → B C`, add `A` on $[i,j)$.
Save $k$ and the two child categories with the entry. They are enough
to recover the tree without parsing those words again.

| Span | Children | Result |
| --- | --- | --- |
| $[2,4)$ | `D` *a* and `N` *man* | `NP` |
| $[5,7)$ | `D` *a* and `N` *telescope* | `NP` |
| $[1,4)$ | `V` *saw* and `NP` *a man* | `VP` |
| $[4,7)$ | `P` *with* and `NP` *a telescope* | `PP` |
| $[2,7)$ | `NP` *a man* and `PP` *with a telescope* | `NP` |
| $[1,7)$, $k=2$ | `V` and the longer `NP` | `VP` |
| $[1,7)$, $k=4$ | The shorter `VP` and `PP` | `VP` |
| $[0,7)$ | `NP` *I* and `VP` with its two alternatives | `S` |

At $k=2$ the prepositional phrase stays inside the longer `NP`.
At $k=4$ it attaches to the shorter `VP`. The `S` entry on $[0,7)$
points to one `VP` entry on $[1,7)$. That entry records two splits,
so one root gives us two trees. If we keep only one split for `VP`,
the other tree cannot be recovered.

The Cocke–Kasami–Younger algorithm (CKY) reuses results for smaller
spans, much as [[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/03 Морфология и разметка последовательностей#hmm-viterbi|Viterbi]]
reuses results for prefixes. Here a state has two boundaries and a
category. Each step joins two neighboring spans rather than extending a
tag sequence by one position. Trying every triple of boundaries $i,k,j$
and every binary rule in $R_{\mathrm{bin}}$ takes
$O(n^3|R_{\mathrm{bin}}|)$ time. A chart of
Boolean entries or best scores uses $O(n^2|\mathcal N|)$ space,
where $\mathcal N$ is the set of categories. Storing every split can
take cubic space, and enumerating all the trees can take exponential
time. Other grammars may have rules such as `NP → Pron` or rules with
more than two children. Those rules need conversion or a parser that
handles them directly.

<details>
<summary>Converting a grammar to Chomsky normal form</summary>

<a id="syntax-cnf"></a>

### Preparing a grammar for CKY

Take a different grammar for the same sentence. This time it
labels the pronoun `Pron`, allows *perhaps* at the beginning, and
can attach *with a telescope* directly alongside a verb and its
object. Write `ε` for the empty string.

~~~text
S    → Adv NP VP
Adv  → perhaps | ε
NP   → Pron | D N | NP PP
Pron → I
VP   → saw NP | saw NP PP
PP   → with NP
D    → a
N    → man | telescope
~~~

The chart above uses only `A → B C` and `A → a`: two nonterminals
or one terminal. This is **Chomsky normal form** for nonempty
strings. We can convert the new grammar as follows.

1. Since `Adv` can disappear, add `S → NP VP` to keep the reading
   without *perhaps*, then remove `Adv → ε`. In general, find
   every category that can generate the empty string, including
   those that can do so indirectly. For each right-hand side,
   add variants that omit any subset of those nullable positions.
2. Replace `NP → Pron → I` with `NP → I`. For longer chains
   of unit productions `A → B`, copy the non-unit productions
   of each reachable `B` to `A`. Then remove the unit rules and
   the now unreachable `Pron`.
3. In right-hand sides of length greater than one, replace each
   terminal by a new category. The rules `V → saw` and `P → with`
   fill the single-word cells. The longer productions use `V` and `P`.
4. Split `VP → V NP PP` into `VP → V Tail` and `Tail → NP PP`.
   Likewise, introduce `Core → NP VP` for `S → Adv NP VP`.

~~~text
S    → Adv Core | NP VP
Core → NP VP
Adv  → perhaps
NP   → I | D N | NP PP
VP   → V NP | V Tail
Tail → NP PP
PP   → P NP
V    → saw
P    → with
D    → a
N    → man | telescope
~~~

CKY still finds two parses for *I saw a man with a telescope*.
With noun attachment, cell `[2,7)` holds the `NP` *a man with a
telescope*, which combines with `V`. With verb attachment, the same
cell holds `Tail`: `NP` *a man* and `PP` *with a telescope* first
combine under this helper node. To recover the original tree,
remove `Tail` and put its children directly under `VP`.
The chart needs the helper node, but the original grammar does not.

If the original start symbol can generate the empty string, handle
it separately: allow `S₀ → ε` for a fresh start symbol `S₀` that
never appears on a right-hand side. CKY on nonempty spans does not
use that rule. The conversion preserves the set of strings, not
necessarily the original trees or their number. Preserving the
language is insufficient for a probabilistic grammar. For simple
binarization, for example, put the original rule's probability on
the first step and give its private helper a single rule of
probability 1.

</details>

<a id="syntax-scoring"></a>

### Choosing a parse

The grammar admits both readings. Give `VP → VP PP` a score of
$-0.2$, `NP → NP PP` a score of $-0.7$, and all other rules a score
of zero. These are illustrative scores. Score each tree by adding its
rule scores. Now each chart entry can keep the maximum and the
backpointer that produced it. For `VP` on $[1,7)$ we get $-0.2$ at
$k=4$ and $-0.7$ at $k=2$. The verb attachment wins.

Write $S_A(i,j)$ for the best score of category $A$ on $[i,j)$.
For a single word it is the score of the lexical rule; an absent
category has score $-\infty$. For a longer span, compare splits and
rules:

$$
\begin{aligned}
S_A(i,j)
&=\max_{\substack{i<k<j\\A\to BC}}\big[s(A\to BC)\\
&\qquad{}+S_B(i,k)+S_C(k,j)\big].
\end{aligned}
$$

<a id="syntax-pcfg"></a>

### The probability of a tree or a sentence

In a probabilistic context-free grammar (PCFG), each rule has a
probability. If 75 of 100 `VP` nodes in a treebank expand to `V NP`
and 25 expand to `VP PP`, the estimates are $75/100$ and $25/100$.
Only nodes in the category being expanded enter the denominator.
For `NP`, count its own expansions, including `NP → I`.
The probabilities of alternatives for the same left side sum to one.

Use these illustrative probabilities for our grammar. A category
with one rule, such as `S` or `PP`, uses it with probability 1.

| Category | Right side and probability |
|---|---|
| `VP` | `V NP`: 0.75; `VP PP`: 0.25 |
| `NP` | `D N`: 0.60; `NP PP`: 0.10; `I`: 0.30 |
| `N` | `man`: 0.50; `telescope`: 0.50 |

To get the probability of a tree, multiply the rule probabilities
at all its nodes. Count a rule again each time it is used. The
`NP` entry on $[2,4)$ for `a man` has $0.60\cdot1\cdot0.50=0.30$,
from `NP → D N`, `D → a`, and `N → man`. The entry for
`a telescope` has the same value. Jurafsky and Martin show how
to fill the first two-word cell for a different sentence in
[Figure E.4](https://web.stanford.edu/~jurafsky/slp3/E.pdf#page=7).

Both complete trees use the subject `I`, two `NP → D N` expansions
with their words, and one `VP → V NP`. Together those rules give
a common factor $C=0.30\cdot0.30\cdot0.30\cdot0.75=0.02025$.
Verb attachment contributes an additional $0.25$ for
`VP → VP PP`; noun attachment contributes $0.10$ for
`NP → NP PP`.

| Attachment of `PP` | Tree probability |
|---|---:|
| To `VP` | 0.0050625 |
| To `NP` | 0.002025 |

Probabilistic CKY substitutes $\log P(A\to BC)$ for $s(A\to BC)$
in the recurrence above. Its maximum gives the tree in which the
observer has the telescope. The probability of the **sentence**
requires both mutually exclusive ways of generating those words.
Their probabilities sum to $0.0070875$. The inside probability
of a chart entry collects mass from all its subtrees. For each split,
multiply the rule probability by the two inside probabilities of
the children; then sum across splits and rules. In log space this
uses `logsumexp` rather than max, much like the
[[00 Учебник/02 Представление текста и токенизация/03 Морфология и разметка последовательностей#hmm-viterbi|forward algorithm for HMMs]].

Given the words, the verb attachment has probability
$0.25C/(0.25C+0.10C)=5/7$. The other parse gets $2/7$.
Without a labeled tree, we can add $5/7$ to the count of
`VP → VP PP` and $2/7$ to the count of `NP → NP PP`.
Those are the expected counts for this sentence. In general we
can compute them from the chart without enumerating complete trees.

<details>
<summary>Learning a PCFG without labeled trees: inside–outside</summary>

<a id="syntax-inside-outside"></a>

### Outside probabilities and rule estimation

Write $I_A(i,j)$ for the inside probability and $Z=I_S(0,n)$
for the probability of the sentence. The outside weight $O_A(i,j)$
sums the weights of parses that leave an unexpanded `A` on $[i,j)$.
It includes the rules above this node and the subtrees over the
other words, but no rules inside the node. Multiplying $I_A(i,j)$
by $O_A(i,j)$ gives the mass of complete trees containing the node.
Dividing by $Z$ gives its probability after observing the sentence.

First compute the inside entries from short spans to long ones.
Fill the outside entries in reverse order. Start with $O_S(0,n)=1$:
there is nothing above the root. Suppose parent `A` on $[i,j)$
uses rule $r:A\to BC$ at split $k$. To leave a hole at the child
`B`, multiply the parent's outside weight by $p(r)$ and by the
inside weight of its sibling `C`. For the other child, swap their roles:

$$
\begin{aligned}
O_B(i,k)&\mathrel{+}=O_A(i,j)\,p(r)\,I_C(k,j),\\
O_C(k,j)&\mathrel{+}=O_A(i,j)\,p(r)\,I_B(i,k).
\end{aligned}
$$

Add each contribution to the chart entry: the same child can
appear in several larger parses.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/pcfg-training-2026-11-30/drozdov-chart-passes-fig2.png|Left: two neighboring spans form their parent. Right: the target span's context combines its sibling with the context outside their parent.]]

*Andrew Drozdov et al.,
[Unsupervised Parsing with S-DIORA, Figure 2](https://aclanthology.org/2020.emnlp-main.392.pdf#page=3),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The picture shows the span geometry of the two passes. Their model
computes neural vectors and scores, not PCFG probabilities.
The figure uses inclusive endpoints; our right endpoints are exclusive.*

In the telescope sentence, $O_{\mathrm{VP}}(1,7)=0.30$.
Use `S → NP VP` with probability 1 and the inside probability for
the subject `I`. Now consider the `NP` *a man* on $[2,4)$.
Two contexts contribute to its outside weight.

| Parent of `NP` | Outside contribution |
|---|---:|
| Short `VP` *saw a man* | $0.30\cdot0.25\cdot0.30\cdot0.75=0.016875$ |
| Long `NP` *a man with a telescope* | $0.30\cdot0.75\cdot0.10\cdot0.30=0.00675$ |

In the first row the factors are the subject, the rule `VP → VP PP`,
the inside probability of the sibling `PP`, and the rule `VP → V NP`.
The second row goes through `VP → V NP` and `NP → NP PP` instead.
The lexical rule `V → saw` has probability 1. The weights sum
to 0.023625. Multiplying by the inside probability of *a man*, 0.30,
gives $Z=0.0070875$. This node appears in both parses even though
they give it different parents.

For a count of a particular rule, use only the contribution from
that rule and those children, rather than the parent's entire inside
probability:

$$
\frac{O_A(i,j)\,p(r)\,I_B(i,k)\,I_C(k,j)}{Z}.
$$

For `VP → VP PP`, the only matching split is $k=4$. The inside
weight of the short `VP` is $0.75\cdot0.30=0.225$, while that of
`PP` is 0.30. The numerator is therefore
$0.30\cdot0.25\cdot0.225\cdot0.30=0.0050625$.
Dividing by $Z$ gives $5/7$. The same calculation gives
`NP → NP PP` a count of $2/7$. For a rule that can occur in
several positions, sum their contributions. A lexical rule has
no child subtrees: multiply the outside weight by the rule's
probability and divide by $Z$.

This gives one step of EM. Sum the expected counts across sentences
and normalize them for each left-hand side. In a one-sentence corpus
containing our example, `VP → V NP` occurs once in each parse.
The expected count of `VP → VP PP` is $5/7$. Normalizing gives
$7/12$ and $5/12$ instead of $0.75$ and $0.25$. This update uses
one sentence; it does not establish who actually had the telescope.

The outside pass also follows by backpropagation:
$O_A(i,j)=\partial Z/\partial I_A(i,j)$. Each product in a parent's
inside sum has three factors: a rule probability and two child
weights. Differentiating with respect to one child weight leaves
the other two factors. Contributions from all parents are added.
[Eisner, Sections 5–6](https://aclanthology.org/W16-5901.pdf#page=5)
derives the algorithm this way.

</details>

<a id="syntax-lexicalized"></a>

### How heads change the attachment

Replace *telescope* with *beard*. The noun attachment now sounds
more natural, but the original PCFG multiplies both tree
probabilities by the same final lexical probability. That factor
cancels, leaving the same odds of $0.25/0.10$.

A lexicalized grammar records a head word in each category:
`VP(saw)`, `NP(man)`, and, with our choice of head rule,
`PP(telescope)`. A phrase inherits the head of one of its children.
Verb attachment uses `VP(saw) → VP(saw) PP(telescope)`;
noun attachment uses `NP(man) → NP(man) PP(telescope)`.
In this example the `PP` inherits its head from the noun phrase,
as in the UD annotation below. Other conventions can choose the
preposition instead.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/pcfg-training-2026-11-30/zhu-lexicalized-tree-fig1.png|In The dog is chasing the cat, NP is annotated DOG, and both VP nodes and the root S inherit CHASING.]]

*Hao Zhu, Yonatan Bisk, and Graham Neubig,
[The Return of Lexical Dependencies, Figure 1](https://aclanthology.org/2020.tacl-1.42.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The crop preserves the tree and its original labels.*

Keep the two structural weights, $0.25$ and $0.10$, but change
how the model chooses the head of the prepositional phrase.
Replace the shared lexical factor for the final word with
$q(w\mid h)$, the probability of its head $w$ given the head
$h$ of the phrase it attaches to. For this example allow just
two words. Given *saw*, the probabilities of *telescope* and
*beard* are 0.9 and 0.1. Given *man*, they are 0.2 and 0.8.
These are illustrative values, not corpus estimates.

With *telescope*, compare $0.25\cdot0.9=0.225$ for `VP`
with $0.10\cdot0.2=0.02$ for `NP`. With *beard*, the two
scores are $0.25\cdot0.1=0.025$ and $0.10\cdot0.8=0.08$.
The shared factor is still irrelevant, but the conditional factor
now favors attaching the beard to the man. In a chart, alternatives
with different heads must stay separate even if they have the same
`NP` or `VP` label: a parent may score them differently.

Many fully specified rules will never occur in a treebank.
[Collins](https://aclanthology.org/J03-4003/) factors a rule into
the choice of a head child and sequences of dependent phrases on
its left and right. A `STOP` event ends each sequence. The
model can estimate more frequent parts of a rule even when it
has not seen the complete expansion.

### Neural span scores

A learned parser can score spans using context from both sides.
Stern, Andreas, and Klein subtract states at the span boundaries
in each direction of a bidirectional network. One network maps the
resulting vector to label scores; another gives the span itself a score.
The two scores for $[i,k)$ and $[k,j)$ enter the choice of split
$k$. The chart decoder adds the best subtree scores to these.
The authors also give a greedy top-down decoder.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/syntax-2026-11-22/stern-top-down-fig1.png|The left panel splits She enjoys playing tennis plus a period, first at 1 and then at 4. The right panel shows the S tree with NP, VP, and the period.]]

*Mitchell Stern, Jacob Andreas, and Dan Klein,
[A Minimal Span-Based Neural Constituency Parser, Figure 1](https://aclanthology.org/P17-1076.pdf#page=4),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Figure from the PDF, cropped from the surrounding page.*

The decoder starts with $[0,5)$ and splits after *She* at $k=1$.
The right span *enjoys playing tennis.* receives the empty label
$\varnothing$: it is needed for splitting but does not become a node
in the output tree. A split at $k=4$ separates the period from the
`VP`, so the period ends up directly under `S`. Greedy top-down
decoding chooses a split before building its children. Bottom-up search
can compare splits using the best scores of both subtrees.

<a id="syntax-ccg"></a>

## Combinatory Categorial Grammar

In *Mary reads papers*, *reads* takes a subject to its left and
an object to its right. The context-free grammar above expressed
those requirements in two rules, `VP → V NP` and `S → NP VP`.
Combinatory Categorial Grammar (CCG) puts both requirements in the
category of the verb itself: `(S\NP)/NP`.

`S` stands for a sentence, `NP` for a noun phrase, and `N` for
a nominal without a determiner. `X/Y`
combines with an adjacent `Y` to its right and returns `X`.
`X\Y` does the same with a `Y` to its left. The outer slash
in `(S\NP)/NP` tells us that the verb combines first with the
`NP` on the right. This gives *reads papers* the category
`S\NP`. Combining it with *Mary* on the left gives `S`.
The figures mark these steps with `>` (forward application)
and `<` (backward application). The line spans the pieces being
combined, and the resulting category appears below the line.

We can calculate a meaning alongside the category. Let $m$
stand for *Mary*, $p$ for *papers*, and $\mathrm{read}(y,x)$
for $y$ reading $x$. The verb has the meaning
$\lambda x.\lambda y.\mathrm{read}(y,x)$. The first application
substitutes $p$ for $x$, leaving $\lambda y.\mathrm{read}(y,p)$.
Substituting $m$ for $y$ gives $\mathrm{read}(m,p)$. We use $p$
for the whole object here without analyzing the semantics of the
bare plural.

<details>
<summary>Parsing Mary reads before seeing the object</summary>

<a id="syntax-ccg-composition"></a>

### Type raising and composition

If we start with *Mary reads*, there is no noun phrase on the
right for *reads* to take. CCG can change the category of *Mary*
from `NP` to `S/(S\NP)`. This is **type raising**. Now *Mary*
takes a verb phrase of category `S\NP` to its right. Its meaning
is $\lambda q.q(m)$: take a predicate $q$ and apply it to $m$.

The verb does not yet have category `S\NP`, but it will return
that category once it gets an object. Forward composition,
`X/Y Y/Z → X/Z`, combines two functions in this position:
the second still needs a `Z`, but its eventual result `Y`
is the first function's argument. If their meanings are $f$
and $g$, composition gives $\lambda z.f(g(z))$. Here `X` is `S`,
`Y` is `S\NP`, and `Z` is `NP`. The category of *Mary reads*
is `S/NP` and its meaning is $\lambda x.\mathrm{read}(m,x)$.
Combining it with *papers* gives the same $\mathrm{read}(m,p)$
as the first derivation.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/ccg-2026-11-30/stanojevic-derivations-fig1.png|At left, reads combines with papers before taking Mary. At right, Mary undergoes type raising and composes with reads first. Both yield reads′(mary′, papers′).]]

*Miloš Stanojević et al.,
[Modeling Incremental Language Comprehension in the Brain with Combinatory Categorial Grammar, Figure 1](https://aclanthology.org/2021.cmcl-1.3.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Both panels and their original labels are retained in the PDF crop.
`>T` marks type raising and `>B` marks forward composition.
The figure writes $m$ and $p$ as $\mathrm{mary}'$ and $\mathrm{papers}'$.*

The category `S/NP` also lets us parse *Mary reads and John writes
papers*. Both *Mary reads* and *John writes* have the same category:
each still needs its object. The conjunction joins them into a single
`S/NP`. When that phrase combines with *papers*, both verbs take
the same object.

In *the flower that you love*, the object of *love* is *flower*,
which appears before the relative clause. Type raising *you* and
composing it with *love* gives *you love* the category `S/NP`.
It means “you love $x$,” with $x$ still to be supplied. Here
*that* has category `(N\N)/(S/NP)`. It takes `S/NP` on the
right and returns `N\N`, a modifier that takes a noun on the left.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/ccg-2026-11-30/stanojevic-relative-fig2.png|In The flower that you love, you love has category S/NP, and that you love has N\N. The top arc connects flower to the object position of love.]]

*Stanojević et al.,
[same paper, Figure 2](https://aclanthology.org/2021.cmcl-1.3.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The original diagram marks the declarative form with `[dcl]`.
The categories in the prose omit that feature.*

Combining `N\N` with *flower* gives an `N` again, but the
result now has two conditions:

$$
\lambda x.\bigl(\mathrm{flower}(x)\land\mathrm{love}(u,x)\bigr),
$$

where $u$ is the person addressed by *you*. *The* has category
`NP/N`, so it takes the resulting `N` and returns a noun phrase
`NP`. The top arc in the figure connects *flower* to the object
of *love*, with no extra word at the end of the clause. The
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR#amr-composition|semantic parsing chapter]]
uses the same substitution of arguments to build a logical form.

</details>

<a id="syntax-supertags"></a>

### How a parser chooses categories

At the start of the chapter, *with a telescope* could attach in
two places. In CCG, the category of *with* can decide where.
With `(NP\NP)/NP`, the preposition takes *a telescope* on its right
and returns `NP\NP`, which modifies *a man* on the left. With
`((S\NP)\(S\NP))/NP`, the phrase instead becomes `(S\NP)\(S\NP)`
and attaches to the verb phrase *saw a man*. The part of speech
stays the same; the modifier takes a different category.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/ccg-2026-11-30/lewis-supertags-fig1.png|Top: with nuts modifies squirrels, and with binoculars modifies saw squirrels. Bottom: of Paris attaches either to houses in suburbs or to suburbs despite identical lexical categories.]]

*Mike Lewis, Kenton Lee, and Luke Zettlemoyer,
[LSTM CCG Parsing, Figure 1](https://aclanthology.org/N16-1026.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The PDF crop preserves all four parses and their labels.*

In the top two parses, different categories of *with* determine
the attachment. In the bottom two, the category of *of Paris*
is `NP\NP` in both cases. Two spans on its left have category
`NP`: *suburbs* and *houses in suburbs*. A fixed sequence of
categories can therefore leave more than one possible tree.

These lexical categories are called **supertags**. In Lewis et al.,
a bidirectional LSTM reads the sentence and scores the candidate
tags for each word. The parser uses those scores to search for a
valid tree. Suppose *Mary* is fixed as `NP`, *reads* is assigned
`(S\NP)/NP` with probability 0.8 or `S\NP` with probability 0.2,
and *papers* is assigned `N` with 0.6 or `NP` with 0.4.
Our toy grammar has no rule converting `N` to `NP`. Choosing the
best tag for each word gives $0.8\cdot0.6=0.48$, but the tags cannot
form a tree: the verb needs an `NP`, and nothing can take the `N`.
A complete parse uses the less likely `NP` for *papers*. The
product of its tag probabilities is $0.8\cdot0.4=0.32$.

A parser can store categories and their scores by span in a chart,
as in CKY. An $A^*$ search prioritizes a partial parse by an upper
bound on its complete score. If *Mary reads* scores 0.8, the bound
is $0.8\cdot0.6=0.48$: before we check the grammar, no tag for the
remaining word scores more than 0.6. Application to *papers* yields
a valid continuation with score 0.32. The paper computes the bound
in log space, adding the best tag scores for the words outside the
span to the scores of the tags already chosen.

<a id="syntax-ud"></a>

## Both readings in Universal Dependencies

In the basic UD tree, each word's row records the ID of its
governor (`HEAD`) and a dependency label (`DEPREL`). CoNLL-U numbers
words from 1, so `I` is word 1 and `0` is the artificial root.
The main word has `HEAD=0` and label `root`. Every other word in
the basic tree is reachable from the root, and there are no cycles.

| ID | Word | Observer has telescope: HEAD, DEPREL | Man has telescope: HEAD, DEPREL |
| ---: | --- | --- | --- |
| 1 | I | `2, nsubj` | `2, nsubj` |
| 2 | saw | `0, root` | `0, root` |
| 3 | a | `4, det` | `4, det` |
| 4 | man | `2, obj` | `2, obj` |
| 5 | with | `7, case` | `7, case` |
| 6 | a | `7, det` | `7, det` |
| 7 | telescope | `2, obl` | `4, nmod` |

The CKY span $[4,7)$ corresponds to words 5–7 here. The arcs
inside the phrase are the same: `telescope → with` with label
`case` and `telescope → a` with label `det`. The incoming arc to
*telescope* changes. Its head is either the verb *saw*, with label
`obl`, or the noun *man*, with label `nmod`. Other annotation
schemes may choose the preposition as the head of the phrase.
CoNLL-U stores the arcs in the same rows as the part-of-speech
tags and morphological features.

<a id="syntax-arc-standard"></a>

## Dependency parsing with a stack

The arc-standard algorithm has a stack, a buffer of unread words,
and a set of arcs. Start with only `0` on the stack. `SHIFT` moves
the next word onto the stack. If the top two words are `[…, a, b]`
with `b` on top, `LEFT-ARC` adds `b → a` and pops `a`.
`RIGHT-ARC` adds `a → b` and pops `b`. The operation names
indicate which side the dependent is on. The artificial root cannot
be a dependent; the final arc attaches the main word to the root.

Two `SHIFT` operations put `[0, 1, 2]` on the stack.
`LEFT-ARC(nsubj)` removes `I` and adds `2 → 1`.
Read `a man` and use `LEFT-ARC(det)` to attach the article to `man`.
The stack is now `[0, 2, 4]` and the buffer is `[5, 6, 7]`.

| Point in the parse | Observer has the telescope | Man has the telescope |
| --- | --- | --- |
| Stack `[0, 2, 4]` | `RIGHT-ARC(obj)`: `2 → 4`, leaving `[0, 2]` | Keep `4` on the stack |
| Three `SHIFT` operations | `[0, 2, 5, 6, 7]` | `[0, 2, 4, 5, 6, 7]` |
| `LEFT-ARC(det)`, `LEFT-ARC(case)` | Add `7 → 6` and `7 → 5`, leaving `[0, 2, 7]` | Same arcs, leaving `[0, 2, 4, 7]` |
| Attach `7` | `RIGHT-ARC(obl)`: `2 → 7` | `RIGHT-ARC(nmod)`: `4 → 7`, then `RIGHT-ARC(obj)`: `2 → 4` |
| `RIGHT-ARC(root)` | `0 → 2`, leaving `[0]` | `0 → 2`, leaving `[0]` |

Once a greedy parser pops `man` with `RIGHT-ARC(obj)`, it can no
longer make `man` the head of `telescope`. A transition classifier
scores the valid next actions using the stack, buffer, and arcs
built so far. Chen and Manning train a neural network to predict
transitions from gold trees, using features from words, parts of speech,
and existing dependency labels. Either trace above takes seven shifts
and seven attachments. This counts transitions, not the work the
classifier performs for each transition.

Both trees are projective: every word between a head and its dependent
is a descendant of that head. Basic arc-standard builds only projective
trees. Non-projective dependencies require another transition system or
graph-based decoding.

<a id="syntax-graph"></a>

## Finding a tree from arc scores

After `RIGHT-ARC(obj)`, the stack parser can no longer choose
`man → telescope`. A graph-based parser can compare that arc with
`saw → telescope` without choosing a sequence of transitions.
For each allowed arc $i\to j$, it scores how well $i$ serves as
the head of $j$. The score of a parse is the sum of its arc
scores. Each word other than `ROOT` must have one incoming arc, and
following the arcs from `ROOT` must reach every word without a cycle.

Keep five arcs from the UD example fixed: `0 → saw`, `saw → I`,
`man → a` for the first article, and `telescope → with` and
`telescope → a` for the second. Allow two possible heads for each of
the remaining words. The scores are illustrative; the five fixed
arcs contribute the same amount to every choice.

| Dependent | Candidate heads and scores |
|---|---|
| `man` | `telescope`: 9; `saw`: 7 |
| `telescope` | `man`: 8; `saw`: 5 |

Choosing each head independently gives 9 for `man` and 8 for
`telescope`. Each word now has a head, but neither is reachable from
`ROOT`: the two arcs form a cycle. Attaching `man` to `saw` replaces
the arc scored 9 and preserves `man → telescope`, for $7+8=15$.
Attaching `telescope` to `saw` instead leaves `telescope → man`,
for $5+9=14$. The third choice attaches both words to `saw` and
scores $7+5=12$. The best valid tree attaches *with a telescope* to
*man*. The cycle's score of 17 does not count as a parse.

Chu–Liu/Edmonds starts by choosing the best incoming arc at each node.
If this is already a tree, exchanging arcs cannot improve its score.
If the chosen arcs contain a cycle $C$, contract the cycle into a
single node. An incoming arc $i\to j$ from outside the cycle tells us
which internal arc $e_j$ it would replace. Zmigrod et al. give the
incoming arc this weight in the contracted graph:

$$
s'(i\to C)=s(i\to j)+W_C-s(e_j),
$$

where $W_C$ is the total weight of the cycle. In our example
$W_C=17$. The new arc for the entrance at `man` scores $7+17-9=15$;
the entrance at `telescope` scores $5+17-8=14$. Arcs leaving the cycle
keep their scores, as do arcs with both ends outside it. Keep track of
the original endpoints when contracting. Search the smaller graph,
contracting another cycle if necessary. On expansion, restore every
arc of the cycle except the one entering the word where the tree
enters the cycle.

A connected, acyclic tree can still violate the UD constraint that
`ROOT` has exactly one child. Add `0 → man` with weight 8 to our
example. It can now score 16 together with `man → telescope`. All
words are reachable, but both `saw` and `man` are children of `ROOT`.
One exact solution is to keep just one candidate arc out of `ROOT`
at a time, find the best tree for each feasible choice, and take the
best result. [Section 2.2 of Zmigrod et al.](https://aclanthology.org/2020.emnlp-main.390.pdf#page=4)
gives an algorithm that does not restart the search for each candidate.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/graph-parsing-2026-11-30/zmigrod-root-fig2.png|Five panels contract the cycle 2 → 4 → 3 → 2 into c. The tree with two arcs out of ρ is replaced by ρ → 1 → 3 → 2 → 4.]]

*Ran Zmigrod, Tim Vieira, and Ryan Cotterell,
[Please Mind the Root, Figure 2](https://aclanthology.org/2020.emnlp-main.390.pdf#page=3),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
All panels and their original labels are retained in the PDF crop.*

The cycle in the figure weighs $60+70+50=180$. Entering from $\rho$
at node 2 gives $40+180-50=170$. Entering from node 1 at node 3
gives $10+180-70=120$. Panel (b) selects both arcs out of $\rho$,
scored 90 and 170. Panel (c) keeps $\rho\to1$ and enters the cycle
from node 1, for $90+120=210$. Keeping only the root arc scored 170
would require an arc scored 20 into node 1, for a total of 190.
Panel (d) expands the cycle at node 3: `4 → 3` is dropped, and
`3 → 2` and `2 → 4` are restored.

<a id="syntax-biaffine"></a>

### How a neural parser scores an arc

In the parser by Dozat, Qi, and Manning, a bidirectional LSTM reads
the sentence and returns a contextual vector $r_i$ for each word.
Two learned networks give it a head representation $u_i$ and a
dependent representation $v_i$. The arc `man → telescope` uses
$u_{\mathrm{man}}$ and $v_{\mathrm{telescope}}$. The reverse arc
uses the other two vectors. Both networks share their parameters
across positions. The biaffine arc score is

$$
s(i\to j)=u_i^\top U v_j+b^\top u_i .
$$

The score is affine in $u_i$ when $v_j$ is fixed, and in $v_j$ when
$u_i$ is fixed. Hence the name biaffine. For two vectors of length
$d$, the matrix $U$ is $d\times d$. The term $b^\top u_i$ depends
on the head alone and can reduce the score for an article,
regardless of the dependent. Let $v_{\mathrm{telescope}}=(1,1)$,
let $U$ be diagonal with entries $(2,1)$, and let $b=(1,0)$. Then
$Uv_{\mathrm{telescope}}=(2,1)$. With $u_{\mathrm{saw}}=(1,2)$ the
score is $2+2+1=5$. With $u_{\mathrm{man}}=(2,2)$ it is $4+2+2=8$.
These toy vectors reproduce the two scores for `telescope` above.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/graph-parsing-2026-11-30/dozat-parser-fig1.png|At left, a bidirectional RNN and four projections per word. At right, arc-dep and arc-head score an arc, while rel-dep and rel-head score its labels.]]

*Timothy Dozat, Peng Qi, and Christopher D. Manning,
[Stanford’s Graph-based Neural Dependency Parser, Figure 1](https://aclanthology.org/K17-3002.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The full diagram is cropped from the PDF page. The authors use $j$
for the head and $i$ for the dependent, the reverse of our notation.*

For $n$ words the score matrix has $n$ dependent columns and $n+1$
candidate head rows, including `ROOT`. Mask out impossible choices
such as a word heading itself. Softmax normalizes each column over
the candidate heads. If only `man` and `saw` can head `telescope`,
the probability of `man` is $1/(1+e^{-3})\approx0.953$. The head
cross-entropy is the negative log probability of the gold head.
If the gold head is `saw`, its probability is $1/(1+e^3)$ and the
loss at this position is $\log(1+e^3)\approx3.05$.

Picking the most likely head in each column can still yield a cycle.
A graph decoder such as the one above can use this score matrix.
The CoNLL-2017 implementation tried candidate roots and repaired
cycles; the authors proposed adding Chu–Liu/Edmonds later (footnote 4).
A decoder can sum either scores or log probabilities: every tree
uses one arc per dependent, so the same
normalizing terms cancel when comparing any two trees. The same
does not hold when summing the probabilities themselves.

A second classifier uses its own head and dependent representations
to score the labels of each selected arc. After choosing
`man → telescope` it considers labels such as `nmod`. For
`saw → telescope` it can select `obl`. In this setup a label
prediction does not change the selected head.

<a id="syntax-evaluation"></a>

## What parsing metrics count

Suppose the gold tree gives the telescope to the observer and the
parser attaches it to the man. For dependencies, unlabeled attachment
score (`UAS`) credits a correct head. Labeled attachment score (`LAS`)
requires both the head and the label. The mistake in row 7 yields
$6/7$ for both metrics. If the prediction were `2, nmod` instead of
`2, obl`, UAS would rise to $7/7$ but LAS would stay at $6/7$.

For constituency, compare triples of the form (label, start, end).
Count spans longer than one word here, including `S`. Five out of
six match: `S` $[0,7)$, `VP` $[1,7)$, `NP` $[2,4)$, `PP` $[4,7)$,
and `NP` $[5,7)$. The prediction omits `VP` $[1,4)$ and adds
`NP` $[2,7)$. Precision and recall are both $5/6$, so $F_1=5/6$.
The $6/7$ attachment score and the $5/6$ span score measure different
outputs of the same attachment decision. When comparing real parsers,
fix the corpus, word alignment, punctuation handling, and any handling
of artificial nodes and unary chains before comparing scores.

<details>
<summary>Verify the two parses and their scores in Python</summary>

~~~python
from collections import defaultdict, deque
from functools import cache
from itertools import product

words = "I saw a man with a telescope".split()
lex = {"I": "NP", "saw": "V", "a": "D", "man": "N", "with": "P", "telescope": "N"}
rules = [
    ("S", "NP", "VP"),
    ("VP", "V", "NP"), ("VP", "VP", "PP"),
    ("NP", "D", "N"), ("NP", "NP", "PP"),
    ("PP", "P", "NP"),
]
n = len(words)
chart = defaultdict(list)
for i, word in enumerate(words):
    chart[i, i + 1, lex[word]].append(None)
for width in range(2, n + 1):
    for i in range(n - width + 1):
        j = i + width
        for k in range(i + 1, j):
            for a, b, c in rules:
                if chart.get((i, k, b)) and chart.get((k, j, c)):
                    chart[i, j, a].append((k, b, c))


@cache
def trees(i, j, a):
    result = []
    for back in chart[i, j, a]:
        if back is None:
            result.append(((a, i, j),))
        else:
            k, b, c = back
            children = product(trees(i, k, b), trees(k, j, c))
            result.extend(((a, i, j),) + left + right for left, right in children)
    return tuple(result)


assert chart[1, 7, "VP"] == [(2, "V", "NP"), (4, "VP", "PP")]
noun, verb = [set(node for node in tree if node[2] - node[1] > 1)
              for tree in trees(0, n, "S")]
assert noun - verb == {("NP", 2, 7)}
assert verb - noun == {("VP", 1, 4)}
assert len(noun & verb) == 5 and len(verb) == len(noun) == 6

# S moves the next word onto the stack. L/R attach and remove the dependent.
prefix = ["S", "S", "L:nsubj", "S", "S", "L:det"]
pp = ["S", "S", "S", "L:det", "L:case"]
verb_actions = prefix + ["R:obj"] + pp + ["R:obl", "R:root"]
noun_actions = prefix + pp + ["R:nmod", "R:obj", "R:root"]


def parse(actions):
    stack, buffer, arcs = [0], deque(range(1, n + 1)), {}
    for action in actions:
        if action == "S":
            stack.append(buffer.popleft())
            continue
        direction, label = action.split(":")
        dep_slot = -2 if direction == "L" else -1
        head = stack[-1 if direction == "L" else -2]
        dep = stack.pop(dep_slot)
        assert dep != 0 and dep not in arcs
        if head == 0:
            assert label == "root" and stack == [0] and not buffer
        arcs[dep] = (head, label)
    assert stack == [0] and not buffer and len(arcs) == n
    return arcs


gold, pred = parse(verb_actions), parse(noun_actions)
assert (gold[7], pred[7]) == ((2, "obl"), (4, "nmod"))
assert sum(gold[i][0] == pred[i][0] for i in gold) == 6  # UAS numerator
assert sum(gold[i] == pred[i] for i in gold) == 6         # LAS numerator
~~~

</details>

An application can use a parse to propose relations between words.
For instance, the arc from *saw* to *telescope* suggests an instrument,
while the arc from *man* to *telescope* suggests a modifier of the
person. If earlier sentences tell us who held the telescope, a parser
that receives only this sentence does not have that information.

Dozat and colleagues give their parser the whole sentence, so it
can use context on both sides of a word. When a language model
generates a continuation, it cannot read the words it has yet to
produce. In the [[00 Учебник/04 RNN, LSTM и Seq2Seq/01 RNN и BPTT#rnn-state|next chapter]],
a recurrent network reads in one direction, updates its state after
each token, and uses that state to predict what comes next.

## Sources

- Dan Jurafsky and James H. Martin, *Speech and Language Processing*, [Chapter 19](https://web.stanford.edu/~jurafsky/slp3/19.pdf), Sections 19.5–19.8: ambiguity, CKY, span scoring, and evaluation; [Chapter 20](https://web.stanford.edu/~jurafsky/slp3/20.pdf), Sections 20.1–20.4: dependencies, transition and graph-based parsing, and evaluation.
- Jurafsky and Martin, [Appendix E](https://web.stanford.edu/~jurafsky/slp3/E.pdf), Sections E.1–E.4: tree and sentence probabilities, probabilistic CKY, learning rules, and the assumptions of a PCFG.
- Jurafsky and Martin, [Appendix F](https://web.stanford.edu/~jurafsky/slp3/F.pdf), Section F.5: grammar equivalence and normal form; see also [OpenDSA, Transforming Grammars](https://opendsa-server.cs.vt.edu/OpenDSA/Books/Catalog/html/CFGTransformations.html) for elimination of empty and unit productions.
- Jason Eisner, [Inside-Outside and Forward-Backward Algorithms Are Just Backprop](https://aclanthology.org/W16-5901/), Sections 5–6, Algorithm 2: the outside pass and expected rule counts.
- Andrew Drozdov et al., [Unsupervised Parsing with S-DIORA](https://aclanthology.org/2020.emnlp-main.392/), Section 2.1, Figure 2: how each pass divides the sentence into spans.
- Michael Collins, [Head-Driven Statistical Models for Natural Language Parsing](https://aclanthology.org/J03-4003/), Sections 2.4 and 3.1; Hao Zhu, Yonatan Bisk, and Graham Neubig, [The Return of Lexical Dependencies](https://aclanthology.org/2020.tacl-1.42/), Section 2.3, Figure 1: lexical heads and the probabilities of expansions.
- Jurafsky and Martin, [Appendix G](https://web.stanford.edu/~jurafsky/slp3/G.pdf), Sections G.1–G.3 and G.5–G.6: categories, composition rules, ambiguity, and decoding.
- Miloš Stanojević et al., [Modeling Incremental Language Comprehension in the Brain with Combinatory Categorial Grammar](https://aclanthology.org/2021.cmcl-1.3/), Section 3 and Figures 1–2: different derivations with the same meaning, and a relative clause.
- Mike Lewis, Kenton Lee, and Luke Zettlemoyer, [LSTM CCG Parsing](https://aclanthology.org/N16-1026/), Sections 2–3 and Figure 1: supertags, attachment ambiguities, and the $A^*$ upper bound.
- Chiara Alzetta et al., [Parallel Trees](https://link.springer.com/article/10.1007/s10579-025-09826-3), Section 2.1 and Figure 1: two annotations of the same sentence.
- Mitchell Stern, Jacob Andreas, and Dan Klein, [A Minimal Span-Based Neural Constituency Parser](https://aclanthology.org/P17-1076.pdf), Sections 2–4: scores, the chart decoder, and top-down parsing.
- Danqi Chen and Christopher D. Manning, [A Fast and Accurate Dependency Parser using Neural Networks](https://aclanthology.org/D14-1082.pdf), Sections 2–3: stack transitions and the transition classifier.
- Ran Zmigrod, Tim Vieira, and Ryan Cotterell, [Please Mind the Root](https://aclanthology.org/2020.emnlp-main.390/), Sections 2.1–2.2 and Figure 2: cycle contraction and the single-root constraint.
- Timothy Dozat, Peng Qi, and Christopher D. Manning, [Stanford’s Graph-based Neural Dependency Parser](https://aclanthology.org/K17-3002/), Section 2.1, Equations (4)–(11), and Figure 1: arc and label scores.
- Universal Dependencies, [CoNLL-U](https://universaldependencies.org/format.html#syntactic-annotation), [obl](https://universaldependencies.org/u/dep/obl.html), [nmod](https://universaldependencies.org/u/dep/nmod.html), and [case](https://universaldependencies.org/u/dep/case.html).

**Previous:** [[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/03 Морфология и разметка последовательностей|Morphology and sequence labeling]] ·
**Next:** [[02 Areas/ML & DL/00 Учебник/04 RNN, LSTM и Seq2Seq/01 RNN и BPTT|RNNs and BPTT]].
