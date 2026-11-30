---
title: Word senses in context
description: "Use WordNet, simplified Lesk, and contextual models to select a word's intended sense."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте.md"
translation_status: current
canonical_revision: "425389ae49ef414ec145b13192f6e99e9f03e44a9af66a5e4638e5b05debb3eb"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
reference_terms:
  - label: "Lemma, sense, and WordNet synset"
    anchor: wsd-inventory
  - label: "Most frequent sense and simplified Lesk"
    anchor: wsd-baselines
  - label: "Contextual embeddings and sense prototypes"
    anchor: wsd-context
  - label: "GlossBERT and the BEM bi-encoder"
    anchor: wsd-gloss
  - label: "Evaluating rare and unseen senses"
    anchor: wsd-eval
primary_sources:
  - https://wordnet.princeton.edu/
  - https://wordnet.princeton.edu/documentation/senseidx5wn
  - https://web.stanford.edu/~jurafsky/slp3/I.pdf
  - https://aclanthology.org/E17-1010/
  - https://aclanthology.org/D19-1355/
  - https://aclanthology.org/2020.acl-main.95/
  - https://aclanthology.org/N19-1128/
previous: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей]]"
next: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR]]"
---

In *The plant grew new roots* and *The plant, a steel mill, shut
down*, the noun has the same spelling and part of speech. A
translator into Russian nevertheless needs two different words:
*растение* and *завод*. Word sense disambiguation (WSD) isolates
that choice. Given a text and a target occurrence, return the key
of the dictionary sense that fits.

<a id="wsd-inventory"></a>

## How a dictionary records senses

As nouns, the forms *plant* and *plants* lead to one **lemma**.
WordNet records several senses for it. Each has a short definition,
or *gloss*, and may have usage examples. A **synset** groups particular
senses of words that name the same concept. The industrial senses of
*plant* and *works* share a synset. The botanical sense is in another.

In WordNet 3.0's [`index.sense`](https://wordnet.princeton.edu/documentation/senseidx5wn),
`plant%1:06:01::` and `works%1:06:02::` point to the same noun synset
at offset `03956922`. These are two sense keys for two lemmas, but one
shared record, including its gloss. The botanical `plant%1:03:00::` points to `00017222`
instead. The 1 after the percent sign identifies a noun in all three
keys. A synset offset is an address in that version's data file, not a
sense number.

WordNet names relations between senses. *Organism* is a
more general concept than *plant* in the botanical sense:
every plant is an organism, but the reverse does not hold.
This is hypernymy. A root, on the other hand, is part of a
plant, not a kind of plant. Vector proximity on its own
cannot tell us which relation applies.

Build the candidate set $S(w)$ from the lemma and, when
known reliably, its part of speech. For our noun *plant*,
keep two teaching labels, *living plant* and *factory*.
WordNet 3.0 has four noun senses and six verb senses for this lemma.
If a [[00 Учебник/02 Представление текста и токенизация/03 Морфология и разметка последовательностей|part-of-speech tagger]]
marks the noun as a verb, it removes both choices. To diagnose a
mistake, separate what the candidate generator returned from how
the model ranked that list.

Some contexts support more than one reading. A storm can
affect a factory or a living plant. In *plant the seeds* and
*plant a microphone*, the verb has different uses, yet both
involve putting something in a particular place. How finely
to divide such uses depends on the dictionary and annotation
guidelines.

<a id="wsd-baselines"></a>

## Frequency and dictionary overlap

With sense-labeled training data, record the most frequent
sense (MFS) for each lemma and part of speech. At test time,
this baseline returns the same answer for both occurrences
of *plant*. If most uses in the test set are botanical, the
baseline may score well without reading the sentence.
The WordNet S1 baseline instead takes the first listed sense.
For the noun *plant* in WordNet 3.0, that is the factory. If the
training corpus favors botanical uses, MFS and S1 disagree.

[Simplified Lesk](https://web.stanford.edu/~jurafsky/slp3/I.pdf#page=13)
counts the words shared by a gloss and the context. Here we compare sets of lemmas, remove
function words, and leave out the target itself. After
normalization, our two short teaching glosses are
`living organism grow leaf root` and `industrial site steel mill`.

| Normalized context | Living plant | Factory |
| --- | ---: | ---: |
| `grow new root` | 2 | 0 |
| `steel mill shut` | 0 | 2 |
| `grow beside steel mill` | 1 | 2 |

The third row comes from *The plant grew beside the steel
mill*. If the preceding text makes clear that *plant* is a sapling,
we want the botanical sense. Lesk still picks the factory:
`steel` and `mill` outvote `grow`. The algorithm
does not know which clues describe the target. Nor will it
match *sprouted* to *grow* after ordinary lemmatization.
Specify what happens when all the scores are zero or two
glosses tie. One option is to use frequency to break ties.

<a id="wsd-context"></a>

## Embedding a particular occurrence

Word2Vec looks up one row per word type. It returns the same
vector for both senses of *plant*. BERT reads the entire
sentence first, so its output at the position of *plant* can
differ. If the tokenizer splits the target into several pieces,
average the output vectors over those positions. Averaging over
the whole sentence may capture its topic while losing the
difference between two occurrences of the same word within it.

Blevins and Zettlemoyer plotted contextual embeddings for
uses of *plant* in SemCor. The left panel uses frozen
BERT-base. The right uses the context encoder trained to
distinguish senses. Colors indicate the human annotations.
The legend labels the plotted groups, not their order in WordNet 3.0.
The two noun groups separate on the right, while the rarer
verb groups remain close. These are t-SNE projections.
Distances in the picture are not distances in the original
space, and the plot does not measure accuracy on held-out
examples.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/word-senses-2026-11-22/blevins-zettlemoyer-plant-tsne-fig2.png|Two projections of embeddings for plant. The left uses BERT-base and the right uses the trained BEM encoder. The original legend identifies two noun senses and three verb senses.]]

*Terra Blevins and Luke Zettlemoyer, [Moving Down the Long Tail of Word Sense Disambiguation with Gloss Informed Bi-encoders](https://aclanthology.org/2020.acl-main.95/), [Figure 2](https://aclanthology.org/2020.acl-main.95.pdf#page=7), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both panels and the legend are unchanged. The authors took the definitions in the legend from [WordNet](https://wordnet.princeton.edu/).*

Average the training embeddings that carry the same sense label.
Suppose the botanical sense has two vectors, $(1,0)$ and $(0.6,0.8)$.
Their mean $(0.8,0.4)$ is its prototype. The factory has just one
training example and takes its vector $(0,1)$ as the prototype.
For a new occurrence at $(0.8,0.6)$, the two cosine similarities
are about $0.984$ and $0.600$. The botanical prototype wins. These
are illustrative vectors. A sense with no labeled examples has no
mean to compute, but it may still have a dictionary definition
we can encode.

<a id="wsd-gloss"></a>

## Scoring an occurrence against a gloss

### GlossBERT: encode the context and gloss together

For *The plant grew new roots*, our two candidates make two inputs
of the form `[CLS] context [SEP] gloss [SEP]`. Pair the sentence
with the botanical definition and the training label is `yes`.
Pair the same sentence with the factory definition and the label
is `no`. GlossBERT trains the same classifier on such pairs for different lemmas
([Section 2.3](https://aclanthology.org/D19-1355.pdf#page=2)).

Huang et al.'s table gives four pairs for *research*. One is marked
`Yes` and three are marked `No`. Its lower half encloses the
target occurrence in quotation marks and prefixes each gloss with
the lemma. The quotation marks identify which occurrence to classify
if the word shows up more than once. The prefix ties the gloss to
the target. This variant classifies from the `[CLS]` output; another
uses the output vectors of the target's subword pieces.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/word-senses-2026-11-22/huang-glossbert-pairs-table1.png|Each block has four definitions for research, with only the first labeled Yes. In the lower block the target is quoted in context and research precedes each gloss. The final column gives the sense keys.]]

*Luyao Huang, Chi Sun, Xipeng Qiu, and Xuanjing Huang, [GlossBERT](https://aclanthology.org/D19-1355/), [Table 1](https://aclanthology.org/D19-1355.pdf#page=2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original table. The authors took the sentence from SemEval-2007 and the glosses from WordNet.*

At inference, each pair has its own `yes` probability. Suppose
the `no`, `yes` logits are $(0.2,1.8)$ for the botanical sense
and $(1.0,0.4)$ for the factory. The `yes` probabilities are
about $0.832$ and $0.354$, so the botanical sense wins. Those two
numbers need not sum to 1. The softmax is over the two labels
within each pair. The context and gloss share the same attention
layers, so a different gloss requires another joint forward pass
even when the context stays the same.

### BEM: encode the occurrence and the glosses separately

In [BEM](https://aclanthology.org/2020.acl-main.95.pdf#page=4), the sentence
and definition go to different encoders. From the first we take the target
vector $h_i$, averaging its subword vectors if there is more than one.
From the second we take the `[CLS]` vector $v_s$ for the definition of
sense $s$. Both encoders start from BERT, then train their separate
weights on the same loss. The figure shows where the two branches meet:
the score for each candidate is $a_s=h_i^\top v_s$.

Once training is done, we can cache the gloss embeddings. For $k$
candidates, GlossBERT encodes $k$ pairs. BEM with the cache encodes
the sentence once and computes $k$ dot products. Changing the
gloss encoder weights invalidates the cache.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/word-senses-2026-11-22/blevins-zettlemoyer-bi-encoder-fig1.png|In the BEM diagram, the left encoder reads the sentence and returns the vector at plant. The right encoder reads the definitions; dot products in the center produce one score per candidate.]]

*Blevins and Zettlemoyer, [Figure 1](https://aclanthology.org/2020.acl-main.95.pdf#page=3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original diagram with its labels intact.*

Take $v_{\mathrm{bot}}=(1,0)$ and $v_{\mathrm{ind}}=(0,1)$
for our two candidates. If the first sentence gives
$h_i=(0.8,0.6)$, the scores are $0.8$ and $0.6$, so we
choose the botanical sense. For $h_i=(0.28,0.96)$ in the
second sentence, the factory score is higher. These vectors
are chosen for the calculation. BEM trains on labeled examples
with cross-entropy over the candidate scores:

$$
L_i=-\log\frac{\exp a_{s^\star}}{\sum_{s\in S(w_i)}\exp a_s}.
$$

For the first sentence, the correct candidate gets probability
about $0.550$ and loss about $0.598$. If the scores tie, the
probability is $1/2$. The derivative with respect to the gold score
is $p_s-1$, about $-0.450$. For the other score it is that
candidate's probability, $0.450$. The dot product passes these
gradients to both encoders. Unlike GlossBERT, the two senses
share a normalizer. At inference we can compare the raw scores; softmax preserves their
ordering. If $S(w_i)$ omits the gold sense, neither procedure
can recover it.

<a id="wsd-eval"></a>

## Evaluating common and rare senses

SemCor labels individual occurrences. Separate Senseval and
SemEval collections are used for development and testing.
Raganato and colleagues standardized their datasets and
mapped the labels to WordNet 3.0. They applied high-confidence
mappings first, then checked the remaining cases by hand,
relabeling or removing them as needed. They also checked that
the sense annotation agreed with the lemma and part of speech.

If a system returns one answer for every labeled target,
micro-averaged precision, recall, and F1 all equal accuracy.
If it can abstain, report coverage as well. Ten correct
answers for ten selected positions out of a hundred give
100% precision and 10% recall. The skipped positions still
belong in the recall denominator.

Suppose 90 of 100 occurrences of one lemma take its most
frequent sense and 10 take other senses. A frequency baseline
gets $90+0$ right. A second system gets $85+7$ right. Accuracy
rises from 90% to 92%, while accuracy on the rarer group
goes from 0% to 70%. Blevins and Zettlemoyer report the combined score in
[Table 1](https://aclanthology.org/2020.acl-main.95.pdf#page=5)
and the breakdown in [Table 2](https://aclanthology.org/2020.acl-main.95.pdf#page=6)
for the English ALL set. It includes SE07,
which the authors used for development, so ALL is not a wholly
held-out test. The scores below are $F_1$ percentages.

| Group | BERT-base | BEM |
| --- | ---: | ---: |
| ALL | 73.7 | 79.0 |
| Most frequent sense (MFS) | 94.9 | 94.1 |
| Other senses (LFS) | 37.0 | 52.6 |
| Words unseen in training | 84.9 | 91.2 |
| Senses unseen in training | 53.6 | 68.9 |

The LFS score rises by $15.6$ points, while the MFS score drops
slightly. The last two rows ask different questions. Training might
include the word *plant*, but only for the botanical sense. The
word is then familiar and the factory sense is unseen. BEM can
encode the factory definition as long as it is in WordNet. It cannot
choose a sense that is absent from the dictionary altogether.

<a id="wsd-wic"></a>

### Does the word have the same sense in both sentences?

[Word-in-Context (WiC)](https://aclanthology.org/N19-1128/)
asks whether two marked occurrences have the same sense, without
requiring a dictionary key. *The plant grew new roots* and *The plant grew by
the window* use the same sense. Replace the second sentence with
*The plant, a steel mill, shut down* and the answer changes.
The WiC authors pruned negative pairs with fine distinctions, including
pairs whose senses share a WordNet supersense
([Section 2.1.2](https://aclanthology.org/N19-1128.pdf#page=3)).

[A simple WiC classifier](https://web.stanford.edu/~jurafsky/slp3/I.pdf#page=14)
compares the cosine of two contextual vectors with a threshold.
If the botanical occurrences have vectors $(0.8,0.6)$ and
$(0.6,0.8)$ and the factory has $(0.28,0.96)$, the first pair
scores $0.96$ and the second $0.80$. A threshold of $0.90$ separates
these two examples. To apply the method to a corpus, tune the
threshold on development data. If we used one static vector for
`plant`, both pairs would give cosine 1.

<details>
<summary>Check overlaps, probabilities, and errors</summary>

~~~python
from math import exp, hypot, isclose, log

def overlap(context, gloss):
    return len(set(context.split()) & set(gloss.split()))

glosses = ("living organism grow leaf root", "industrial site steel mill")
contexts = ("grow new root", "steel mill shut", "grow beside steel mill")
assert [[overlap(c, g) for g in glosses] for c in contexts] == [
    [2, 0], [0, 2], [1, 2],
]

vectors = ((1., 0.), (0., 1.))
def scores(h):
    return [sum(a * b for a, b in zip(h, v)) for v in vectors]

plant_h = (.8, .6)
factory_h = (.28, .96)
plant = scores(plant_h)
factory = scores(factory_h)
assert plant == [.8, .6] and factory == [.28, .96]
loss = log(sum(exp(s) for s in plant)) - plant[0]
assert isclose(loss, .5981388693815918)
assert (90 + 0) / 100 == .90 and (85 + 7) / 100 == .92

def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (hypot(*a) * hypot(*b))

proto = tuple((a + b) / 2 for a, b in zip((1, 0), (.6, .8)))
assert proto == (.8, .4)
assert round(cosine(plant_h, proto), 3) == .984
assert isclose(cosine(plant_h, vectors[1]), .6)
assert isclose(cosine(plant_h, (.6, .8)), .96)
assert isclose(cosine(plant_h, factory_h), .80)

def yes_prob(no, yes):
    return 1 / (1 + exp(no - yes))

yes = (yes_prob(.2, 1.8), yes_prob(1.0, .4))
assert tuple(round(p, 3) for p in yes) == (.832, .354)
assert sum(yes) > 1
p_gold = exp(-loss)
assert (round(p_gold - 1, 3), round(1 - p_gold, 3)) == (-.450, .450)
print("gloss overlap: 2/0, 0/2, 1/2; plant loss: 0.598; accuracy: 90% vs 92%")
~~~

</details>

A translator can choose the intended sense without printing a
WordNet identifier. The output is a sentence in another language,
and we check the choice by looking at the translation. A parser
can instead put a sense in a graph with its roles and relations.
For some predicates, AMR uses the PropBank entries from the
[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей|semantic roles chapter]],
rather than WordNet keys.

## Sources

- [Princeton WordNet](https://wordnet.princeton.edu/) and [`index.sense`](https://wordnet.princeton.edu/documentation/senseidx5wn): synsets, glosses, sense keys, and lexical relations.
- Daniel Jurafsky and James H. Martin, [Word Senses and WordNet](https://web.stanford.edu/~jurafsky/slp3/I.pdf), §§ I.3–I.5: WordNet, contextual embeddings, and simplified Lesk.
- [Raganato, Camacho-Collados, and Navigli](https://aclanthology.org/E17-1010/), §§ 3–4: standard format, dictionary versions, and the datasets.
- [Huang et al., GlossBERT](https://aclanthology.org/D19-1355/), § 2 and Table 1: context–gloss pairs, target marking, and binary scores.
- [Blevins and Zettlemoyer, BEM](https://aclanthology.org/2020.acl-main.95/), §§ 3, 5, and 6.3: two encoders, results by sense group, and the projections for *plant*.
- [Pilehvar and Camacho-Collados, WiC](https://aclanthology.org/N19-1128/): comparing two occurrences without predicting a sense key.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей|Semantic role labeling]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR|Semantic parsing and AMR]].
