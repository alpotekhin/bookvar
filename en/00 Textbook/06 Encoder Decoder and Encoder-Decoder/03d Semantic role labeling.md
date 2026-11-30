---
title: Semantic role labeling
description: "Predicate arguments, PropBank and FrameNet, BIO and span selection, exact-match evaluation, and connotation frames."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей.md"
translation_status: current
canonical_revision: "16d87325d1d6f84cd94c4be6c0ad631cc4ba6f8bab3d76a63616ab9a33b33578"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
reference_terms:
  - label: "PropBank and FrameNet: predicates, senses, and roles"
    anchor: srl-frames
  - label: "BIO tags for a given predicate"
    anchor: srl-bio
  - label: "Scoring and selecting argument spans"
    anchor: srl-spans
  - label: "Evaluation of semantic role labeling"
    anchor: srl-evaluation
  - label: "Verb connotations: attitudes toward event participants"
    anchor: srl-connotation-frames
  - label: "Connotations of power and agency"
    anchor: srl-power-agency
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/22.pdf
  - https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/give.xml
  - https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/fall.xml
  - https://aclanthology.org/P18-2058/
  - https://aclanthology.org/D18-1191/
  - https://aclanthology.org/2020.lrec-1.734/
  - https://aclanthology.org/P16-1030/
  - https://aclanthology.org/D17-1247/
previous: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов]]"
next: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте]]"
---

An editor gives an intern a marked copy. To record the transfer, we
need to know who gave it, who received it, and what changed hands.
In *A marked copy was given to the intern by the editor*, the copy
becomes the subject, but it still fills the same slot in the record.
Semantic role labeling (SRL) assigns that role, and the others, with
respect to a particular predicate.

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

Read the number with the predicate sense. In *The price fell by ten
dollars*, *by ten dollars* is `ARG2`, the amount for
[`fall.01`](https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/fall.xml).
In *The meeting falls on a Tuesday*, `fall.04` uses that number
for when or where something occurs. Choosing the sense can change
the inventory of roles. `ARG0` is often agent-like and `ARG1`
patient-like; the frame entry gives the precise interpretation.

FrameNet groups lexical units that evoke the same situation.
The `Giving` frame has the elements `Donor`, `Theme`, and `Recipient`. The
[`give.01` entry](https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/give.xml) records those correspondences.
Annotation guidelines have to account for the language: the
[Russian PropBank paper](https://aclanthology.org/2020.lrec-1.734/)
describes choices made for Russian syntax and morphology.

<a id="srl-bio"></a>

## From parse trees to BIO tags

A constituent parser offers one way to find the arguments of
`gave`. The noun phrase *The editor* gives a whole candidate
span. In the active sentence, its path to the verb goes up to
the sentence node and down through the verb phrase. The path
from *a marked copy* starts inside the verb phrase. In
[Jurafsky and Martin, Section 22.6.1](https://web.stanford.edu/~jurafsky/slp3/22.pdf#page=10),
a classifier can use the path, voice, and head word together.
In the passive sentence, the subject is still a noun phrase,
but voice changes the likely role. With these candidates, a
span that has no node in the parse cannot reach the classifier.

Given the position of `gave`, another option is to tag words
directly, as in [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03a Распознавание именованных сущностей|named entity recognition]].
`B` starts an argument, `I` continues it, and `O` is outside.
The tags describe one predicate at a time. Word positions in the
table start at 1; `B-V` marks the predicate itself.

| Words and positions | Tags |
| --- | --- |
| The editor (1–2) | `B-ARG0 I-ARG0` |
| gave (3) | `B-V` |
| the intern (4–5) | `B-ARG2 I-ARG2` |
| a marked copy (6–8) | `B-ARG1 I-ARG1 I-ARG1` |
| on Tuesday (9–10) | `B-ARGM-TMP I-ARGM-TMP` |
| . (11) | `O` |

The encoder can receive a predicate feature set to 1 at position 3
and 0 elsewhere. A classifier scores tags from the contextual word
vectors. The gold tags are `B-ARG1` at position 6 and `I-ARG1` at
positions 7 and 8. Independent predictions could put `O` at
position 6 and still put `I-ARG1` at 7 and 8. Constrained decoding
rules out `O → I-ARG1`: it must score valid sequences that either
start the argument or change the following tags. When an encoder
uses subtokens, decoding and evaluation still have to agree with
the word boundaries used in the annotation.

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

In [Ouchi et al., Section 2.2](https://aclanthology.org/D18-1191.pdf#page=2),
softmax runs across a row of the grid. Fix `A1` and compare
*a small dog* with other spans. Comparing 3.7 and 2.1 within
that column does not give a probability for `A1`: the two
roles use different denominators. In each row, the single-word
span $(p,p)$ at the predicate position represents an absent role.
Training uses the negative log probability of the gold span.
If the role is absent, $(p,p)$ is the target.

<a id="srl-span-decoding"></a>

### Choosing arguments after softmax

Return to the editor and intern. Suppose the model assigns the
following probabilities. For each role, the other spans share the
remaining 0.04. These are illustrative scores.

| Role and candidate | Probability |
| --- | ---: |
| `ARG1`: *the intern a marked copy* (4–8) | 0.48 |
| `ARG1`: *a marked copy* (6–8) | 0.40 |
| `ARG1`: null span (3–3) | 0.08 |
| `ARG2`: *the intern* (4–5) | 0.44 |
| `ARG2`: *intern* (5–5) | 0.18 |
| `ARG2`: null span (3–3) | 0.34 |

[The decoder in Appendix A](https://aclanthology.org/D18-1191.pdf#page=12)
first removes spans that include the predicate and candidates
scoring below the null span **for the same role**. That rules
out *intern*, since $0.18<0.34$. The remaining span–role pairs
are visited in descending order of probability. If the decoder
takes 4–8 first, it rejects both shorter spans because they overlap
it. Taking `ARG2` at 4–5 and `ARG1` at 6–8 is valid and gives a sum
of $0.84$ instead of $0.48$, but greedy search never tries that set.
The decoder also allows at most one span per core role. This does
not rule out repeated adjuncts or overlap across different predicates
such as `visit` and `meet`.

<a id="srl-pair-labels"></a>

### Choosing a role for a predicate–span pair

[He et al., Sections 2–3](https://aclanthology.org/P18-2058.pdf#page=2)
normalize over a different set. Fix `meet` and *Many tourists*.
The argument representation includes its two endpoints, an
attention-weighted sum of its word vectors, and a width feature.
The predicate uses the contextual vector at the verb. In the
figure, the lower nodes give separate scores for the argument
and predicate. The model adds them to a compatibility score
specific to the role. The null label $\epsilon$ always scores zero.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/semantic-roles-2026-11-22/he-pair-classifier-fig3.png|Representations of Many tourists and meet feed separate scores and compatibility scores for ARG0 and ARG1. The no-relation label has score zero. Softmax is over labels for this pair.]]

*Luheng He et al., [Jointly Predicting Predicates and Arguments in Neural Semantic Role Labeling](https://aclanthology.org/P18-2058/), [Figure 3](https://aclanthology.org/P18-2058.pdf#page=3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Diagram extracted from the page with its labels intact.*

Suppose the separate scores are $0.7$ and $0.3$, and the
compatibility scores are $1.0$ for `ARG0` and $-1.4$ for
`ARG1`. The softmax inputs are $2.0$, $-0.4$, and $0$.
Among these three choices, `ARG0` gets about $0.816$.
Choosing $\epsilon$ omits the edge for **this pair**.
Ouchi et al.'s null span instead competes with the other
spans for **one role** of a given predicate. He et al. classify
pairs independently, so two arguments of a single predicate
can both get `ARG0`. In their Table 3, enforcing core-role
uniqueness removed 69 such violations on CoNLL-2005 development
data, while edge-level $F_1$ went from 82.3 to 82.4.

He et al. do not need gold predicates as input. For 11 words
there are $11\cdot66=726$ pairs before choosing a role.
Instead, the model caps span width and ranks predicates and
arguments separately. Keeping, for example, four predicate
positions and six argument spans leaves just 24 pairs.
If a gold span falls out, the pair classifier cannot recover it.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/semantic-roles-2026-11-22/he-predicate-recall-fig5.png|The x-axis is retained predicates per word; the y-axis is recall of gold predicates with arguments. The beam curve rises steeply up to about 0.4 and then flattens. Markers show part-of-speech filters.]]

*Luheng He et al., [Jointly Predicting Predicates and Arguments in Neural Semantic Role Labeling](https://aclanthology.org/P18-2058/), [Figure 5](https://aclanthology.org/P18-2058.pdf#page=5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Plot extracted with the original axes and legend.*

This curve measures how many gold argument-bearing predicates
survive pruning, not how many arguments the model labels correctly.
At 0.4 positions per word, the beam kept over $99.7\%$ of these
predicates on the CoNLL-2012 development data. In a ten-word
sentence that setting budgets four positions. The markers give
a different baseline: keeping only predicted verbs has already
excluded some predicates. The corpus also has nominal predicates.

<a id="srl-evaluation"></a>

## Evaluating the labeler

Suppose the labeler correctly identifies the editor,
the intern, and the time, but outputs *marked copy*
rather than *a marked copy* for `ARG1`. With exact span
matching, this is one false positive and one false negative.
Three of the four labels and spans agree, so precision
and recall are both $3/4$ and $F_1=0.75$.

~~~python
from math import exp, isclose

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

# Probabilities already normalized separately for each role.
candidates = [(4, 8, "ARG1", .48), (6, 8, "ARG1", .40),
              (4, 5, "ARG2", .44), (5, 5, "ARG2", .18)]
null = {"ARG1": .08, "ARG2": .34}
for role, p_null in null.items():
    assert isclose(sum(p for _, _, r, p in candidates if r == role) + p_null + .04, 1)
eligible = [(i, j, r, p) for i, j, r, p in candidates
            if not (i <= given <= j) and p >= null[r]]
assert (5, 5, "ARG2", .18) not in eligible

selected = []
used = set()
for i, j, r, p in sorted(eligible, key=lambda x: -x[-1]):
    if r in used or any(max(i, a) <= min(j, b) for a, b, _, _ in selected):
        continue
    selected.append((i, j, r, p))
    used.add(r)
assert selected == [(4, 8, "ARG1", .48)]
assert 5 < 6 and isclose(.44 + .40, .84)

# The pair classifier normalizes labels for a single pair.
logits = [.7 + .3 + 1, .7 + .3 - 1.4, 0]
weights = [exp(x) for x in logits]
assert round(weights[0] / sum(weights), 3) == .816
assert 11 * 66 == 726 and 4 * 6 == 24
assert isclose((-1 * 12 + 0 * 3) / 15, -.8)
~~~

The scoring unit can change the result. Unlabeled exact spans
would still give three matches: the prediction dropped *a*.
With argument heads alone, both candidates have the head `copy`,
so that error would disappear. Span SRL in CoNLL-2005 and CoNLL-2012
requires both the right endpoints and the right role. Micro-averaged
precision, recall, and $F_1$ come from counts pooled across sentences,
not an average of sentence scores.

With no list of predicates supplied, the system can miss `gave`
and lose all four edges. Its recall on our sentence is then zero,
even if it would have found every argument when given `gave`.
[Section 4 of He et al.](https://aclanthology.org/P18-2058.pdf#page=3)
reports the two setups separately.

The roles describe what the sentence says. In *The intern
said the editor gave them a copy*, the transfer predicate
is embedded in a reported claim. Finding its arguments does
not establish that the transfer took place. And if the text
says *he* instead of *the editor*, identifying the giver
also involves [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов#ie-coreference|coreference resolution]].

<a id="srl-connotation-frames"></a>

## Connotations of event participants

*The company honored the agreement* and *The company violated the
agreement* name the same two participants. In the second, the choice
of verb casts the company's action in a negative light. As in
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03b Классификация документов#doccls-sentiment-lexicons|lexicon-based sentiment analysis]],
a negative sentence need not express a negative view of everyone or
everything in it. The violated agreement is presented as an obligation
that was worth respecting.

Rashkin et al.'s *connotation frame* records these judgments one at a
time. In the figure for *violate*, the minus on the arrow from the
writer to the agent means disapproval; the plus on the arrow to the
theme means sympathy or support. The arrow between the participants
asks what attitude the interaction implies. The violator can be
antagonistic toward the affected party even though the writer casts
that party sympathetically.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/connotation-frames-2026-11-30/rashkin-violate-fig1.png|The frame for violate. The writer's perspective is negative toward the agent and positive toward the theme. Value, effect, and mental state are shown separately below for each.]]

*Hannah Rashkin, Sameer Singh, and Yejin Choi, [Connotation Frames: A Data-Driven Investigation](https://aclanthology.org/P16-1030/), [Figure 1](https://aclanthology.org/P16-1030.pdf#page=1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Complete figure extracted without relabeling.*

Three lines below each participant describe its value, what happened
to it, and how it might feel afterward. An agreement can be valuable
or undermined; it cannot be upset. In *The union alleged that the
company violated the agreement*, the verb occurs inside the union's
claim. More context is needed to attribute that judgment to the
journalist.

To build the lexicon, Rashkin et al. used five short sentences
with typical subjects and objects for each English verb. Three
annotators answered questions about each sentence. The researchers
averaged the answers separately for each relation. Suppose an arrow
from writer to agent receives twelve negative answers scored as $-1$
and three neutral answers scored as $0$. Its mean would be $-0.8$.
That is negative under the paper's thresholds: means from $-0.25$ to
$0.25$, inclusive, are neutral. These numbers illustrate the procedure;
they are not reported annotations for *violate*. The label in
[Section 4.1](https://aclanthology.org/P16-1030.pdf#page=6) summarizes
typical contexts for a verb. It cannot settle an author's attitude
in a particular new passage.

For verbs outside the lexicon, the authors trained classifiers on
word embeddings. One classifier predicts the writer's attitude toward
the subject, another toward the object, and so on for nine labels:
three directed attitudes and three attributes of each participant.
The figure has arrows in both directions between the participants.
For training, the authors treat the two attitudes as reciprocal and
predict one label. This is a simplifying assumption: an employee
can fear a manager who is indifferent to them. The joint model can
also learn that some labels tend to agree. An
event that harms someone, for example, may leave them feeling worse.
A compatibility term can favor that pair of labels. Evidence
for a different mental state can outweigh that term. The authors
held out entire verbs to test whether the model could extend the lexicon.

<a id="srl-power-agency"></a>

### Who can influence the outcome

In Sap et al.'s example, a person implores a tribunal to show mercy.
Change *implores* to *demands* and keep the same person, tribunal, and
request. *Implores* casts the tribunal as the side that gets to decide.
*Demands* presents the speaker as asserting the right to tell the
tribunal what to do. It does not establish that the tribunal will
comply. The authors call that implied difference in authority
*power*.

*Agency* describes how much the actor drives events through the action.
The bottom half of the figure shows a princess waiting for a prince.
The authors give *wait* low agency without saying who has more authority
in the relationship. Conversely, a person can act decisively when
dealing with someone who holds more power.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/connotation-frames-2026-11-30/sap-power-agency-fig2.png|Top: implore puts the petitioner below the tribunal in power. Bottom: wait gives the actor low agency without comparing the participants' power.]]

*Maarten Sap et al., [Connotation Frames of Power and Agency in Modern Films](https://aclanthology.org/D17-1247/), [Figure 2](https://aclanthology.org/D17-1247.pdf#page=2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both panels extracted without relabeling.*

## Sources

- Daniel Jurafsky and James H. Martin, [Semantic Role Labeling and Argument Structure](https://web.stanford.edu/~jurafsky/slp3/22.pdf), Sections 22.1–22.6: roles, PropBank and FrameNet, constituent and neural labeling, evaluation.
- [PropBank Frames, `give.xml`](https://github.com/propbank/propbank-frames/blob/c66e0ccf28b53f00051b187db83e937b5bee2e32/frames/give.xml), entry `give.01`: role definitions and FrameNet mappings.
- Luheng He et al., [Jointly Predicting Predicates and Arguments in Neural Semantic Role Labeling](https://aclanthology.org/P18-2058/), Sections 2–5 and Figures 1, 3, and 5: BIO and graphs, pair scores, pruning, and comparison with and without gold predicates.
- Hiroki Ouchi et al., [A Span Selection Model for Semantic Role Labeling](https://aclanthology.org/D18-1191/), Sections 2–3 and Appendix A: span scores, the null choice, and decoder constraints.
- [The Russian PropBank](https://aclanthology.org/2020.lrec-1.734/) and [Expanding Russian PropBank](https://aclanthology.org/2024.dmr-1.4/): Russian frames and annotation decisions.
- Hannah Rashkin, Sameer Singh, and Yejin Choi, [Connotation Frames: A Data-Driven Investigation](https://aclanthology.org/P16-1030/), Sections 2–4.2: directed relations, joint modeling, annotations, and evaluation on held-out verbs.
- Maarten Sap et al., [Connotation Frames of Power and Agency in Modern Films](https://aclanthology.org/D17-1247/), Section 2: relative power and agency.
- Daniel Jurafsky and James H. Martin, [Lexicons for Sentiment, Affect, and Connotation](https://web.stanford.edu/~jurafsky/slp3/23.pdf#page=18), Section 23.9: connotation frames in sentiment analysis.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов|Information extraction from documents]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте|Word senses in context]]. In PropBank, choosing a predicate sense gives us a set of roles. The next chapter treats sense selection as a task of its own.
