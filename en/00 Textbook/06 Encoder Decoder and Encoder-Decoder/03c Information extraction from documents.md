---
title: Information extraction from documents
description: "Coreference, entity linking, event arguments, time normalization, and temporal ordering in one document."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов.md"
translation_status: current
canonical_revision: "63c7b66dd5ef557b42a2dee3187bd83a1ef821424aff5d2436d7615b036d45fd"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
reference_terms:
  - label: "Mention boundaries and entity IDs"
    anchor: ie-mentions
  - label: "Coreference and antecedent scoring"
    anchor: ie-coreference
  - label: "Entity linking to a catalog"
    anchor: ie-linking
  - label: "Document-level relation extraction"
    anchor: ie-relations
  - label: "Events and time normalization"
    anchor: ie-events
  - label: "Temporal relations between events"
    anchor: ie-temporal-relations
  - label: "Consistent temporal relation decoding"
    anchor: ie-temporal-consistency
  - label: "Evaluating information extraction"
    anchor: ie-evaluation
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/21.pdf
  - https://web.stanford.edu/~jurafsky/slp3/24.pdf
  - https://aclanthology.org/D17-1018/
  - https://aclanthology.org/2020.emnlp-main.519/
  - https://aclanthology.org/P19-1074/
  - https://aclanthology.org/D19-1585/
  - https://aclanthology.org/L12-1122/
  - https://aclanthology.org/P18-1122/
  - https://aclanthology.org/2022.emnlp-main.60/
  - https://aclanthology.org/D19-1642/
  - https://aclanthology.org/D17-1108/
  - https://aclanthology.org/S13-2001/
  - https://aclanthology.org/P14-2006/
---

In 2021, biologist Anna Levina went to work at the North Institute.
Two years later, she took over as director of the institute.

Suppose we need to record the appointment: who became director,
of which organization, and in what year. The second sentence
reports the event but gives us “she,” “the institute,” and
“two years later.” We need the first sentence to fill all three
fields.

<a id="ie-mentions"></a>

## Mentions and entities

[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03a Распознавание именованных сущностей|Named entity recognition]] can mark *Anna Levina*
as a person's name and *North Institute* as an organization. Coreference
also needs *she* and *the institute* in sentence 2. Those are mentions too:
they occur at different positions but refer to the entities already named.

Sentence numbers appear in parentheses.

| Mention | Document entity |
| --- | --- |
| $m_1$: Anna Levina (1) | `person:1` |
| $m_2$: North Institute (1) | `org:1` |
| $m_3$: she (2) | `person:1` |
| $m_4$: the institute (2) | `org:1` |

In a data set, each mention also has boundaries in the original
document, such as character offsets. Identical strings at different
positions can refer to different entities. The IDs `person:1` and
`org:1` are local to this document. To combine records across
documents, a system can map these entities to entries in a catalog.

<a id="ie-coreference"></a>

## Scoring antecedents for “she”

An antecedent is an earlier mention that a later expression refers
back to. For `she`, the model compares `Anna Levina`, `North Institute`,
and the option of no antecedent. It can also link `the institute`
to `North Institute`. The resulting clusters are $\{m_1,m_3\}$
and $\{m_2,m_4\}$.

The model of Lee et al. takes a document rather than a list of names.
It enumerates spans up to a length limit and represents each span
using the contextual vectors at its ends, an attention-weighted
sum of the vectors inside it, and a width feature. The model uses
$s_m(i)$ to keep likely mentions before comparing pairs. Even eight tokens give $8+7+6=21$ spans of at
most three tokens. With $n$ tokens and maximum length $L\le n$,
the initial count is on the order of $nL$. A real mention
pruned at this step cannot be an antecedent later.

For a surviving pair $(i,j)$ with $j$ earlier than $i$, the model
scores the compatibility $s_a(i,j)$. It adds both mention scores:

$$
s(i,j)=s_m(i)+s_m(j)+s_a(i,j).
$$

Suppose the mention scores are $0.4$ for *she*, $0.7$ for the
name, and $0.5$ for the institute. Give the first pair a
compatibility score of $1.1$ and the second $-1.2$. The resulting
scores are $2.2$ and $-0.3$. The dummy antecedent has a fixed
score of zero. Softmax over these three options assigns the name
about $0.838$. These numbers are illustrative. In the learned model,
the scores depend on context, distance, and learned parameters.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/information-extraction-2026-11-22/lee-antecedents-fig2.png|For the company, two pairwise paths compare General Electric and the Postal Service; a third path supplies the dummy antecedent score of zero to softmax.]]

*Kenton Lee, Luheng He, Mike Lewis, and Luke Zettlemoyer,
[End-to-end Neural Coreference Resolution, Figure 2](https://aclanthology.org/D17-1018.pdf#page=3),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Figure cropped from the surrounding PDF page.*

In the figure, *the company* plays the role of *she*.
Two paths combine pair and mention scores. The third contributes
a fixed zero. A dummy antecedent is needed, for example, at
the first mention of a new entity.

<a id="ie-coref-training"></a>

### When two antecedents fit

Add the start of the next sentence: “That same year, after her
appointment, Levina opened a new lab.” The new mention *Levina*
($m_5$) can refer back to either the name ($m_1$) or *she* ($m_3$).
The annotation puts all three in one cluster. It does not choose
one arrow out of $m_5$. In
[Lee et al.'s training objective, §6](https://aclanthology.org/D17-1018.pdf#page=4),
sum the probabilities of all correct antecedents that remain
in the candidate set. Let $G_i$ be that set and $p_i(j)$ be
candidate $j$'s probability after softmax for mention $i$:

$$
\ell_i=-\log\sum_{j\in G_i}p_i(j).
$$

Suppose the logits for $m_1$, $m_3$, $m_2$, and the dummy
antecedent are $1.4$, $0.9$, $-0.6$, and $0$. The name and
pronoun together receive about $0.808$ of the probability, for
a loss of about $0.213$. Counting only the name would put
just $0.503$ into the sum and raise the loss to about $0.687$.
If pruning removes every correct antecedent, the model trains
on the dummy antecedent for this mention. That is a rule for
the surviving candidates, not evidence that the entity is new.

At inference, we can pick one antecedent. If $m_5$ links to $m_3$
and $m_3$ to $m_1$, all three join the same cluster without a
separate link from $m_5$ to $m_1$.

Annotation guidelines determine what counts as one entity.
*The institute* refers to the organization, but *its lab* may
denote a separate unit. A part-whole relation is not coreference
even if the two expressions occur close together.

<a id="ie-linking"></a>

## Finding Anna Levina in a catalog

Two people can share a name. In a toy catalog, `P17` is Anna Levina
the biologist, `P54` is an architect with the same name, and `P81`
is an athlete with a similar name. The document does not list these
records. Entity linking returns `P17` using the name and the context
that she is a biologist who joined the North Institute. The pronoun
*she* can inherit the ID found for a more informative mention in
the same cluster.

BLINK encodes the mention in context as a vector $q$ and encodes a
record's title and description separately as $e$. The catalog vectors
can be computed in advance. The system retrieves the top $K$ candidates
by dot product $q^\top e$. Take $q=(0.8,0.6)$ and three two-dimensional
catalog vectors:

| Record | Vector | Retrieval score |
| --- | --- | ---: |
| `P54`, architect | $(0.8,0.6)$ | $1.00$ |
| `P17`, biologist | $(0.6,0.8)$ | $0.96$ |
| `P81`, athlete | $(0,1)$ | $0.60$ |

With $K=2$, the right record reaches the reranker in second place.
A cross-encoder reads the context and each description together.
It can match *biologist* in the document to the profession in the
record. With logits of $1.1$ for `P54` and $2.7$ for `P17`,
`P17` ranks first and has about $0.832$ of the softmax mass over
these two candidates. With $K=1$, only `P54` would be available.
The reranker cannot recover a record excluded by retrieval.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/information-extraction-2026-11-22/wu-blink-fig1.png|The bi-encoder places the Jaguar context and entity records in one space. The cross-encoder compares the context with the roller coaster and car records.]]

*Ledell Wu, Fabio Petroni, Martin Josifoski, Sebastian Riedel, and Luke Zettlemoyer,
[Scalable Zero-shot Entity Linking with Dense Entity Retrieval, Figure 1](https://aclanthology.org/2020.emnlp-main.519.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Figure cropped from the surrounding PDF page.*

In the authors' example, retrieval keeps two senses of *Jaguar*
and the cross-encoder prefers the roller coaster. Unlike a coreference
model, it compares document text with a description from outside the
document. Wu et al. evaluate given mentions whose gold entities are
in the catalog. Mentions can still corefer when no record exists.
If the catalog has no matching record, the system can return `NIL`
or send the match for review. Softmax over retrieved descriptions cannot tell whether
the correct entity is in the set. With one candidate it gives that
candidate probability one even if the candidate is wrong.

<a id="ie-relations"></a>

## Which relations does the document support?

Suppose the database has predicates `works_for`, `heads`, and
`founded`. The pair (Levina, North Institute) supports the first
two; neither sentence says she founded the institute. The schema
fixes the argument order: `heads(Levina, North Institute)`, not
`heads(North Institute, Levina)`.

The first sentence supports employment on its own. A local rule can
look for a construction like *went to work at* between a person and
an organization. [[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/04 Синтаксический разбор|A syntactic parse]] helps identify the arguments when
word order changes. But the sentence *Levina did not work at the
North Institute* contains the same names. The negation has to be
interpreted. So do expressions like *may take over*. If the schema
cannot represent plans or uncertainty, the extractor should not
store those cases as events that took place.

The sentence about the appointment has only *she* and *the institute*.
A document-level model works with clusters of mentions, so it can assign
`heads` to the same local pair. The record can cite sentence 2 for the
appointment and sentence 1 for the arguments and time anchor. In
[DocRED, §3.1](https://aclanthology.org/P19-1074.pdf#page=3),
annotators select sentences that support each triple. Seeing two
names together does not establish a specific relation.

A learned classifier can pool the contextual vectors of each entity's
mentions and score the ordered pair. Several predicates may apply at
once. One design uses a logit and sigmoid per predicate. It trains
each predicate with binary cross-entropy. A single-label classifier
would miss one of the two valid relations. Type
constraints reduce the search space: `heads` takes a person first
and an organization second in this schema. Type compatibility does
not establish the relation itself.

<a id="ie-events"></a>

## Event roles and time

`heads(Levina, North Institute)` does not separate a 2023 appointment
from a statement about who runs the institute now. A database that
tracks changes can store an event triggered by *took over as director*.
The arguments fill roles: new director, organization, and start time.
The phrase *two years later* adds two years to the 2021 anchor from
the first sentence. Neither a month nor a day nor an end date is given.

~~~yaml
event: assume_directorship
person: P17
organization: O01
year: 2023
evidence_sentences: [1, 2]
~~~

`O01` stands for the North Institute record in the same toy catalog.
Time expressions can yield intervals or unresolved references.
For example, *last week* may need a publication date; without an
anchor the calendar interval remains unknown. [SUTime](https://aclanthology.org/L12-1122/)
distinguishes detecting a time expression from normalizing it with
a reference time. Connecting *two years later* to the earlier event
is another step, which cannot be done from the phrase alone.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/information-extraction-2026-11-22/wadden-dygie-fig1.png|DyGIE++ feeds sentences to BERT, enumerates spans, and passes span representations through a graph. Separate outputs score entities, relations, events, and auxiliary coreference.]]

*David Wadden, Ulme Wennberg, Yi Luan, and Hannaneh Hajishirzi,
[Entity, Relation, and Event Extraction with Contextualized Span Representations, Figure 1](https://aclanthology.org/D19-1585.pdf#page=1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Figure cropped from the surrounding PDF page.*

DyGIE++ illustrates how several tasks can share span representations.
BERT encodes a sentence with its neighbors, then the model enumerates
candidate spans. Predicted connections can update their vectors
through a graph. Separate heads score entity types, relations,
event triggers, and argument roles; coreference is auxiliary.
In the paper, the relation classifier operates on span pairs
within a sentence. Context from nearby sentences does not remove
that output constraint. Catalog linking and calendar normalization
are also outside the architecture shown.

<a id="ie-temporal-relations"></a>

## Putting events in time order

Continue Levina's document:

> (3) That same year, after her appointment, Levina opened a new lab.
>
> (4) Preparation for the lab began before her appointment and ended a week after it.
>
> (5) After the opening, Levina spoke at a seminar. The report also says that she gave an interview.
>
> (6) The institute plans to open a branch.

In sentence 3, *her appointment* refers to the event in sentence 2,
much as *she* referred to Levina. *That same year* inherits 2023
as a calendar anchor. *After her appointment* gives a different
constraint: the opening follows the appointment, even though
both took place in 2023. Here the year is the interval from January
1, 2023, up to January 1, 2024. It does not specify a day or make
the two events simultaneous.

Call the appointment `A`, the lab opening `L`, and the seminar
talk `S`. *After the opening* connects `L` to `S`. If we mark the
start of each event, the document gives `A BEFORE L` and
`L BEFORE S`. That implies `A BEFORE S`, even though the text
never mentions the appointment and the talk together. The
reverse direction is `S AFTER A`.

For the lab preparation, we need both a start and an end.
Let `P` be the preparation interval and treat the appointment
as a point. Sentence 4 gives
$\operatorname{start}(P)<A<\operatorname{end}(P)$.
Preparation started before the appointment and was still
under way when the appointment happened. `P BEFORE A` is
true if we compare starts. It is false if `BEFORE` means that
the first interval must end before the second begins. The
same label can mean different things in different data sets. We
know when preparation ended relative to the appointment, but
not on a calendar.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/temporal-relations-2026-11-30/maven-ere-timeline-fig1-bc.png|Left: the date contains the battle, and moving precedes attacking, which precedes lost. Right: the date and battle are intervals on the main timeline; maneuvering is on a separate one.]]

*Xiaozhi Wang et al., [MAVEN-ERE, Figure 1, panels (b) and (c)](https://aclanthology.org/2022.emnlp-main.60.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The graph is on the left and event boundaries on the right.
The crop omits panel (a), which contains the source text.*

In the MAVEN-ERE figure, *moving* and *attacking* fall within
the battle. The battle itself falls within the calendar day
February 13, 1812. The `BEFORE` arrow puts moving before
attacking; `CONTAINS` places both inside the battle interval.
TimeML annotates event mentions and time expressions separately
(`EVENT` and `TIMEX3`). A `TLINK` can connect two events or an
event and a time expression, or two time expressions.
The document creation time (DCT)
can serve as another anchor.

The interview and seminar are comparable, but the passage does
not tell us which started first. In
[Ning et al., Sections 2–4](https://aclanthology.org/P18-1122.pdf#page=3),
that pair can take the label `VAGUE`, meaning that the start
order is unresolved. It does not mean `EQUAL`. The proposed
branch is different: we do not know whether it will open at all.
This annotation puts the intended opening on a separate axis;
it does not assign `VAGUE` to that pair. A future event can
still be on the main axis if it anchors to the main chronology.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/temporal-relations-2026-11-30/ning-temporal-axes-fig1.png|Three diagrams put restore order, hardest hit, and rebuilding on separate intention, opinion, and hypothetical axes. Crossed-out links indicate omitted comparisons.]]

*Qiang Ning, Hao Wu, and Dan Roth,
[A Multi-Axis Annotation Scheme for Event Temporal Relations, Figure 1](https://aclanthology.org/P18-1122.pdf#page=3),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
All three original diagrams and labels are preserved in the crop.*

For example, *tried* and *killed* are on the main axis,
while *restore order* is on the intention axis. Reporting
the attempt does not establish that order was restored.
Even when a passage contains a word like *before* or *after*,
the extractor still has to identify which event it modifies
and which part of the sentence it belongs to.

<a id="ie-temporal-consistency"></a>

### Choosing a consistent set of relations

Once the events are identified, a pairwise classifier can
use contextual vectors of the triggers, cue words like
*before* and *after*, grammatical tense, and nearby sentences.
If it chooses the label for each pair independently, none of
the choices constrains the others. Consider the three event
starts below and illustrative scores for the two orders:

| Pair | First before second | Second before first |
| --- | ---: | ---: |
| `A`, `L` | 0.85 | 0.15 |
| `L`, `S` | 0.80 | 0.20 |
| `A`, `S` | 0.45 | 0.55 |

Taking the winner for each pair independently gives the cycle
`A → L → S → A`. A strict order cannot contain it. For three
events we can try every permutation. For example, `A → L → S`
scores $0.85\cdot0.80\cdot0.45=0.306$; the last factor comes
from the “First before second” column for `A` and `S`.

| Order | Product of scores |
| --- | ---: |
| `A → L → S` | 0.3060 |
| `S → A → L` | 0.0935 |
| `A → S → L` | 0.0765 |
| `L → S → A` | 0.0660 |
| `L → A → S` | 0.0540 |
| `S → L → A` | 0.0165 |

The first row keeps the two higher-confidence decisions,
`A BEFORE L` and `L BEFORE S`, and reverses the order of `A`
and `S`. Keeping `S BEFORE A` would require changing at least
one of those two decisions.

Instead of enumerating permutations in a large graph,
[Ning et al., Section 3](https://aclanthology.org/D19-1642.pdf#page=2)
use integer linear programming with one label per pair, a joint
score, and constraints on sets of labels for triples. Let $y_{ij}$
be 1 if $i$ comes before $j$ and 0 otherwise. One constraint for
our three events is $y_{AL}+y_{LS}+y_{SA}\le 2$: it forbids the
three edges of the cycle from being chosen together. See
[Ning, Feng, and Roth, Section 3.1](https://aclanthology.org/D17-1108.pdf#page=4)
for the formulation over sets of labels.

The toy example only orders start times; summing log scores would give
the same ordering as multiplying the positive scores. Interval
overlap follows different rules: `[0, 2)` overlaps `[1, 3)`,
which overlaps `[2, 4)`, but the first and last do not overlap.
Putting the appointment, opening, and seminar in order still
does not give the interview a date.

<a id="ie-evaluation"></a>

## Measuring errors at each stage

If all four mention boundaries are correct but *she* is a singleton,
named entity scores miss the coreference error. For $B^3$, compare
each mention's predicted cluster $C$ to its gold cluster $G$.
Its precision is $|C\cap G|/|C|$ and its recall is $|C\cap G|/|G|$.
Average over mentions. Precision is 1 for all four here. Recall is
$1/2$ for each Levina mention and 1 for each institute mention.
That gives $P=1$, $R=3/4$, and $F_1=6/7$. These calculations use
aligned spans. With predicted mentions, alignment and singleton
handling must follow the evaluation protocol. This example is not
the full CoNLL score.

Merging all four mentions has the opposite effect. Each predicted
cluster contains the entire gold cluster, so recall is 1. But
precision is $2/4=1/2$ for every mention: half of its predicted
cluster refers to another entity.

For linking, measure whether the gold record reached the candidate
set (recall@$K$), then evaluate the top-ranked choice. Suppose
retrieval finds the gold record for eight of ten linkable mentions
and reranking selects six correctly. That is $8/10$ candidate
recall, $6/8$ accuracy conditional on retrieval success, and $6/10$
end-to-end linking accuracy on the ten aligned mentions. Score
missing catalog records and mention boundary errors separately.

For relation extraction with fixed entities, compare sets of triples.
Suppose the classifier scores `works_for` at $0.86$, `heads` at $0.75$,
and `founded` at $0.58$. A $0.7$ threshold keeps the two gold triples.
A $0.5$ threshold also keeps the unsupported one: precision drops to
$2/3$, recall stays at 1, and $F_1=0.8$. In end-to-end scoring, a correct predicate with the wrong entity
ID does not count. If retrieval kept `P54` instead of `P17`,
`heads(P54, O01)` is a false positive, while `heads(P17, O01)`
is missed. A run with gold entities isolates predicate errors.

<a id="ie-evidence-scoring"></a>

### A correct triple with incomplete evidence

Suppose the system returns `heads(P17, O01)` but cites only
sentence 2. That sentence reports the appointment, but “she”
and “the institute” do not name the participants. For this
example, the gold evidence is sentences 1 and 2. Scoring the
sentence IDs separately gives precision $1/1=1$, recall $1/2$,
and $F_1=2/3$. The triple itself is correct. If we store only
the triple, we cannot measure that difference.
[DocRED, Supporting Evidence Prediction](https://aclanthology.org/P19-1074.pdf#page=8)
evaluates which sentences the system selects to support the
relation it returns.

For events, evaluate the trigger, participant roles, and time
separately. For instance, *took over* and `P17` can match the
gold record even with the wrong year, 2021. The full record is
still wrong: 2021 is when she joined; she became director two
years later.

Temporal links can be evaluated with gold events and times or
end to end from the text. The first isolates relation errors.
In the second, missing the appointment also loses a correct
link from the appointment to the opening. The evaluator must
also decide what to do with inferred links. If the gold graph
contains only `A BEFORE L` and `L BEFORE S`, adding `A BEFORE S`
would lower literal edge precision to $2/3$. TempEval-3 removes
redundant links from each graph and checks the remaining links
against the other graph's closure, the set of all relations it
implies. The two graphs give the same order here, so the
additional transitive link is not an error.

<details>
<summary>Verify the scores, clusters, and triples in Python</summary>

~~~python
from math import exp, isclose, log

def softmax(scores):
    shift = max(scores)
    weights = [exp(s - shift) for s in scores]
    return [w / sum(weights) for w in weights]

# m3: rank m1, m2, and the empty antecedent.
p = softmax([0.4 + 0.7 + 1.1, 0.4 + 0.5 - 1.2, 0.0])
assert round(p[0], 3) == 0.838

# m5 can point to either m1 or m3 under the gold clustering.
p5 = softmax([1.4, 0.9, -0.6, 0.0])
gold_mass = sum(p5[:2])
assert round(gold_mass, 3) == 0.808 and round(-log(gold_mass), 3) == 0.213
assert round(p5[0], 3) == 0.503 and round(-log(p5[0]), 3) == 0.687

q = (0.8, 0.6)
catalog = {"P17": (0.6, 0.8), "P54": (0.8, 0.6), "P81": (0.0, 1.0)}
dense = {k: sum(a * b for a, b in zip(q, v)) for k, v in catalog.items()}
assert isclose(dense["P17"], 0.96)
top2 = sorted(dense, key=dense.get, reverse=True)[:2]
assert top2 == ["P54", "P17"]
cross = dict(zip(top2, softmax([1.1, 2.7])))
assert max(cross, key=cross.get) == "P17"
assert round(cross["P17"], 3) == 0.832

def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0

gold_clusters = [{1, 3}, {2, 4}]
pred_clusters = [{1}, {3}, {2, 4}]
def membership(groups):
    return {m: group for group in groups for m in group}
g, c = membership(gold_clusters), membership(pred_clusters)
bp = sum(len(c[m] & g[m]) / len(c[m]) for m in g) / len(g)
br = sum(len(c[m] & g[m]) / len(g[m]) for m in g) / len(g)
assert (bp, br) == (1.0, 0.75) and isclose(f1(bp, br), 6 / 7)

pair = ("P17", "O01")
gold = {(pair[0], r, pair[1]) for r in ("works_for", "heads")}
scores = dict(zip(("works_for", "heads", "founded"), (0.86, 0.75, 0.58)))
for threshold, expected in [(0.7, (1, 1, 1)), (0.5, (2 / 3, 1, 0.8))]:
    pred = {(pair[0], r, pair[1]) for r, score in scores.items() if score >= threshold}
    p, r = len(pred & gold) / len(pred), len(pred & gold) / len(gold)
    assert all(isclose(a, b) for a, b in zip((p, r, f1(p, r)), expected))

# The second sentence provides the offset; the first provides its anchor.
records_by_mention = {1: "P17", 2: "O01"}
def verified_ids(groups):
    result = {}
    for group in groups:
        ids = {records_by_mention[m] for m in group if m in records_by_mention}
        if len(ids) == 1:
            result.update({m: next(iter(ids)) for m in group})
    return result

linked = verified_ids(gold_clusters)
event = ("assume_directorship", linked[3], linked[4], 2021 + 2, (1, 2))
assert event == ("assume_directorship", "P17", "O01", 2023, (1, 2))
assert 3 not in verified_ids(pred_clusters)

relation = ("P17", "heads", "O01")
wrong_id = ("P54", "heads", "O01")
assert {wrong_id} - {relation} == {wrong_id}
assert {relation} - {wrong_id} == {relation}
gold_evidence, found_evidence = {1, 2}, {2}
matched = len(gold_evidence & found_evidence)
p_e = matched / len(found_evidence)
r_e = matched / len(gold_evidence)
assert p_e == 1 and r_e == 0.5 and isclose(f1(p_e, r_e), 2 / 3)
~~~

</details>

A model that generates the whole record can be evaluated with the same
metrics. Its output can be valid YAML and still name the wrong person or
year. The next chapter turns to event roles: who acted and who or
what the action affected.

## Sources

- Daniel Jurafsky and James H. Martin, *Speech and Language Processing*: [Chapter 21](https://web.stanford.edu/~jurafsky/slp3/21.pdf) on relations, events, and time; [Chapter 24](https://web.stanford.edu/~jurafsky/slp3/24.pdf) on coreference and linking.
- Kenton Lee et al., [End-to-end Neural Coreference Resolution](https://aclanthology.org/D17-1018/), Sections 2–6: spans, antecedent scores, and training.
- Ledell Wu et al., [Scalable Zero-shot Entity Linking with Dense Entity Retrieval](https://aclanthology.org/2020.emnlp-main.519/), Sections 3–4: given mention spans, retrieval, and reranking.
- Yuan Yao et al., [DocRED](https://aclanthology.org/P19-1074/), Section 3: entity clusters, relations, and supporting sentences.
- David Wadden et al., [DyGIE++](https://aclanthology.org/D19-1585/), Section 2: task outputs and contextual span representations.
- Xiaozhi Wang et al., [MAVEN-ERE](https://aclanthology.org/2022.emnlp-main.60/), Section 2 and Figure 1: mentions, intervals, and temporal annotation.
- Qiang Ning, Hao Wu, and Dan Roth, [A Multi-Axis Annotation Scheme for Event Temporal Relations](https://aclanthology.org/P18-1122/), Sections 2–4: comparable events, start points, and vague order; Ning et al., [An Improved Neural Baseline for Temporal Relation Extraction](https://aclanthology.org/D19-1642/), Section 3: pairwise scores and global constraints.
- Naushad UzZaman et al., [TempEval-3](https://aclanthology.org/S13-2001/), Sections 3.3 and 4.2: temporal links with given mentions or from raw text, and evaluation with closure.
- Angel X. Chang and Christopher Manning, [SUTime](https://aclanthology.org/L12-1122/), Sections 2–3: rules and normalization; Sameer Pradhan et al., [Scoring Coreference Partitions of Predicted Mentions](https://aclanthology.org/P14-2006/), Section 2: evaluating gold and predicted mentions.

**Previous:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03b Классификация документов|Document classification]] ·
**Next:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей|Semantic role labeling]].
