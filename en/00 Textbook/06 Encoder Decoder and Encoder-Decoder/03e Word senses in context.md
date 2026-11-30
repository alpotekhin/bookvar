---
title: Word senses in context
description: "Use WordNet, simplified Lesk, and contextual models to select a word's intended sense."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03e Значения слов в контексте.md"
translation_status: current
canonical_revision: "34200e113d01c27b9ecffe1499013c48df7c6b09ce5b559dfcef710a8efe9300"
translation_reviewed: "2026-11-22"
last_updated: 2026-11-22
last_verified: 2026-11-22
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
  - https://web.stanford.edu/~jurafsky/slp3/I.pdf
  - https://aclanthology.org/E17-1010/
  - https://aclanthology.org/D19-1355/
  - https://aclanthology.org/2020.acl-main.95/
previous: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей]]"
next: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer]]"
---

In *The plant grew new roots*, `plant` means a living thing.
In *The plant, a steel mill, shut down*, it means a factory.
Both sentences use the same noun. A translator may need a
different word for each use: in Russian, for example, the
first calls for *растение* and the second for *завод*. Word
sense disambiguation (WSD) isolates that decision. Given a
sentence, a target occurrence, and a list of permitted
senses, choose the entry that fits.

<a id="wsd-inventory"></a>

## How a dictionary records senses

The noun forms *plant* and *plants* belong to one **lemma**.
WordNet records several senses for that lemma. Each has a
short definition, or *gloss*, often with usage examples.
Words that share a concept form a **synset**. For instance,
*plant* and *works* belong to a synset for an industrial
facility. The botanical sense of *plant* belongs to a
different synset. To compare words in sentences, it helps
to know which senses are in use.

WordNet names relations between senses. *Organism* is a
more general concept than *plant* in the botanical sense:
every plant is an organism, but the reverse does not hold.
This is hypernymy. A root, on the other hand, is part of a
plant, not a kind of plant. Vector proximity on its own
cannot tell us which relation applies.

Build the candidate set $S(w)$ from the lemma and, when
known reliably, its part of speech. For our noun *plant*,
keep two teaching labels, *living plant* and *factory*.
These do not exhaust the WordNet entry. If a tagger assigns
the verb tag, neither label makes it to scoring. When the
system is wrong, check first whether the gold sense was
among the candidates.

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
WordNet's first sense is another baseline. The ordering of
the dictionary entries need not match counts in your training
corpus.

Simplified Lesk chooses the gloss that shares the most words
with the context. Here we compare sets of lemmas, remove
function words, and leave out the target itself. After
normalization, our two short teaching glosses are
`living organism grow leaf root` and `industrial site steel mill`.

| Normalized context | Living plant | Factory |
| --- | ---: | ---: |
| `grow new root` | 2 | 0 |
| `steel mill shut` | 0 | 2 |
| `grow beside steel mill` | 1 | 2 |

The third row comes from *The plant grew beside the steel
mill*. The plant is alive, but the sentence names a factory
near it, and two overlapping words beat one. The algorithm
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
The two noun groups separate on the right, while the rarer
verb groups remain close. These are t-SNE projections.
Distances in the picture are not distances in the original
space, and the plot does not measure accuracy on held-out
examples.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/word-senses-2026-11-22/blevins-zettlemoyer-plant-tsne-fig2.png|Two projections of embeddings for plant. The left uses BERT-base and the right uses the trained BEM encoder. The original legend identifies two noun senses and three verb senses.]]

*Terra Blevins and Luke Zettlemoyer, [Moving Down the Long Tail of Word Sense Disambiguation with Gloss Informed Bi-encoders](https://aclanthology.org/2020.acl-main.95/), [Figure 2](https://aclanthology.org/2020.acl-main.95.pdf#page=7), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both panels and the legend are unchanged. The authors took the definitions in the legend from [WordNet](https://wordnet.princeton.edu/).*

One approach is to average the training embeddings for each
sense. To label a new occurrence, compare its embedding with
the prototypes of the permitted senses, using cosine similarity
for example. This gives no prototype for a sense that does not
occur in the labeled data. If the dictionary has a gloss, we
have a different way to construct its vector.

<a id="wsd-gloss"></a>

## Scoring an occurrence against a gloss

GlossBERT makes one input per candidate:
`[CLS] context [SEP] gloss [SEP]`. Huang and colleagues train
the model to answer *yes* for a matching definition and *no*
otherwise. One variant marks the target occurrence with
quotation marks, which identifies it when the word appears
more than once. At test time, the candidate with the strongest
*yes* score wins. The context and definition can attend to
each other, but a new definition requires another joint
forward pass.

BEM separates the two inputs. The context encoder returns
$h_i$ from the target's position; the gloss encoder returns
$v_s$ from its `[CLS]` position. Both start from BERT. The
two encoders have separate weights, updated together by the
same loss. The score for candidate $s$ is $a_s=h_i^\top v_s$. In the
figure, the purple side supplies one vector for the target
occurrence, and the yellow side supplies one per definition.
The two branches meet at the dot products. With fixed
weights, the definitions can be encoded once and reused.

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
probability is $1/2$. The gradient encourages the encoders to
score the matching pair above its competitors. At inference
we can compare the raw scores; softmax preserves their
ordering. If $S(w_i)$ omits the gold sense, neither procedure
can recover it.

<a id="wsd-eval"></a>

## Evaluating common and rare senses

SemCor labels individual occurrences. Separate Senseval and
SemEval collections are used for development and testing.
Raganato and colleagues standardized their datasets and
mapped the labels to WordNet 3.0. An identifier from an older
version has to be mapped before it can be compared with a
new one. After lemmatizing and tagging parts of speech, they
checked that both kinds of annotation agreed with the sense
labels.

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
goes from 0% to 70%. Blevins and Zettlemoyer report a similar
breakdown on actual data. On the combined ALL set, their
BERT-base baseline scores 73.7 F1 and BEM scores 79.0.
On the less-frequent-sense subset in Table 2, the figures
are 37.0 and 52.6. A less frequent sense need not be absent
from training. The authors report separate results for
unseen senses, whose definitions remain available.

<details>
<summary>Check the overlap counts, loss, and accuracy in the example</summary>

~~~python
from math import exp, isclose, log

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

plant = scores((.8, .6))
factory = scores((.28, .96))
assert plant == [.8, .6] and factory == [.28, .96]
loss = log(sum(exp(s) for s in plant)) - plant[0]
assert isclose(loss, .5981388693815918)
assert (90 + 0) / 100 == .90 and (85 + 7) / 100 == .92
print("gloss overlap: 2/0, 0/2, 1/2; plant loss: 0.598; accuracy: 90% vs 92%")
~~~

</details>

A translator can choose the intended sense without printing a
WordNet identifier. The output is a sentence in another language,
and we check the choice by looking at the translation. In the
next chapter, T5 uses the same output format for both translations
and classification labels: a string produced by the decoder.

## Sources

- [Princeton WordNet](https://wordnet.princeton.edu/): synsets, glosses, and lexical relations.
- Daniel Jurafsky and James H. Martin, [Word Senses and WordNet](https://web.stanford.edu/~jurafsky/slp3/I.pdf), §§ I.3–I.5: WordNet, contextual embeddings, and simplified Lesk.
- [Raganato, Camacho-Collados, and Navigli](https://aclanthology.org/E17-1010/), §§ 3–4: standard format, dictionary versions, and the datasets.
- [Huang et al., GlossBERT](https://aclanthology.org/D19-1355/), § 2 and Table 1: context–gloss pairs, target marking, and binary scores.
- [Blevins and Zettlemoyer, BEM](https://aclanthology.org/2020.acl-main.95/), §§ 3, 5, and 6.3: two encoders, results by sense group, and the projections for *plant*.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03d Разметка семантических ролей|Semantic role labeling]].
**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer|T5 and text-to-text tasks]].
