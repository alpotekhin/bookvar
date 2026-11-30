---
title: Named entity recognition
description: "BIO tags, BERT's classification head, and exact matching of entity boundaries."
type: textbook-chapter
status: canonical
locale: en
translation_status: current
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03a Распознавание именованных сущностей.md"
canonical_revision: "adb3eb8f84a475e55101eff379b231f7194b657879e49c92039cccbb68a9853c"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
reference_terms:
  - label: "BIO (IOB2): named entity boundaries and types"
    anchor: ner-bio
  - label: "NER with BERT: word-to-subword alignment"
    anchor: ner-wordpiece-alignment
  - label: "NER: constrained sequence decoding"
    anchor: ner-constrained-decoding
  - label: "Exact-span precision and recall"
    anchor: ner-span-metrics
  - label: "Nested entities and span classification"
    anchor: ner-nested
primary_sources:
  - https://aclanthology.org/W03-0419/
  - https://aclanthology.org/N19-1423/
  - https://aclanthology.org/N16-1030/
  - https://huggingface.co/learn/llm-course/chapter7/2
  - https://doi.org/10.1186/s12859-021-04248-8
  - https://doi.org/10.3390/app14209302
previous: "[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03 BERT, RoBERTa и DeBERTa]]"
next: "[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03b Классификация документов]]"
---

“Maya Chen joined Hugging Face in New York last spring.” contains
three named entities: `Maya Chen` (person), `Hugging Face`
(organization), and `New York` (location). If a model returns
`New` alone as `LOC`, it gets the type right but the end
boundary wrong. Named entity recognition (NER) finds both ends
of each mention and assigns it a type. Choosing the knowledge
base entry for `New York` is a separate task, entity linking.
For flat annotations, BERT tags individual words and the
decoder joins those tags into whole mentions.

<a id="ner-bio"></a>

## Beginning, inside, and outside tags

With non-overlapping mentions, one label per word is enough.
Use the types `PER`, `ORG`, and `LOC` for this example. In the
BIO scheme used here, also called IOB2, `B-ORG` starts an organization
mention, `I-ORG` continues it, and `O` marks a word outside any entity
in the label set.

| Words | Tags | Mention |
| --- | --- | --- |
| Maya Chen | `B-PER I-PER` | person |
| joined | `O` | — |
| Hugging Face | `B-ORG I-ORG` | organization |
| in | `O` | — |
| New York | `B-LOC I-LOC` | location |
| last spring . | `O O O` | — |

A one-word entity also starts with `B`, as in `Berlin/B-LOC`.
This distinguishes two consecutive names, `Paris/B-LOC London/B-LOC`,
from one name, `New/B-LOC York/I-LOC`. The corpus defines the types:
our example leaves `last spring` outside because dates are not in
the inventory. CoNLL-2003 used `PER`, `ORG`, `LOC`, and `MISC`.
Other tasks may choose a different inventory.

Here an initial `I` is invalid. Other datasets can use different rules. In
[the original CoNLL-2003, §2.3](https://aclanthology.org/W03-0419.pdf#page=2),
a location could start with `I-LOC`; `B-LOC` separated adjacent
mentions of the same type. That is IOB1. The
[Hugging Face course](https://huggingface.co/learn/llm-course/chapter7/2)
shows CoNLL data with `B` at the beginning of every mention.
Do not decode an IOB2 dataset as though an `I` at the beginning
were a valid start.

<a id="ner-wordpiece-alignment"></a>

## Aligning words with BERT's subwords

The corpus assigns one tag to `Hugging`. The pinned
[`bert-base-cased` tokenizer](https://huggingface.co/google-bert/bert-base-cased/blob/cd5ef92a9fb2f889e972770a36d4ed042daf221e/tokenizer.json)
splits it into `Hu` and `##gging`. Both pieces belong to
word 3, counting from zero, and `Face` is word 4.
The special tokens `[CLS]` and `[SEP]` have no word number.
A fast tokenizer exposes this correspondence through `word_ids()`
when given the annotated words as pretokenized input.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/ner-2026-11-22/kim-biobert-bio.png|The first piece mit has tag I, while its continuation ##otic has x. The pieces spin and ##dle show the same pattern.]]

*Kwangmin Kim and Doheon Lee, [Context-aware multi-token concept recognition, Figure 3](https://link.springer.com/article/10.1186/s12859-021-04248-8/figures/3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original figure, unmodified.*

The encoder reads both `mit` and `##otic`. The diagram places `I` over
`mit` and a separate `x` over its continuation `##otic`. The diagram
does not specify the loss. [BERT, §5.3](https://aclanthology.org/N19-1423.pdf#page=9)
takes the first subword's representation as input to the classifier.
Here we compare that choice with labeling every piece.

| Subwords and word IDs | Target tags |
| --- | --- |
| `[CLS]` and `[SEP]`: positions 0 and 13, no word | `-100` in both schemes |
| `Maya Chen joined`: positions 1–3, words 0–2 | `B-PER I-PER O` |
| `Hu`: position 4, word 3 | `B-ORG` |
| `##gging`: position 5, same word 3 | `-100` with first-piece labeling; `I-ORG` with all pieces labeled |
| `Face`: position 6, word 4 | `I-ORG` |
| `in New York last spring .`: positions 7–12, words 5–10 | `O B-LOC I-LOC O O O` |

In the all-pieces variant, `##gging` gets `I-ORG` because it
continues the entity. A word that already has `I-ORG` gets
`I-ORG` on all its pieces; an outside word gets `O` on all of them.
With first-piece labels, `Hugging` and `Face` contribute one loss
term each. Labeling all pieces gives `Hugging` two of the 12 terms;
`Face` still contributes one. To compare models on the same words,
reduce piece predictions to word predictions by a fixed rule. With first-piece
training, read the first piece. With all-pieces training, the same rule
is an option, or you can evaluate a different aggregation separately.

### Training the classification head

BERT returns a vector $h_i$ per subword. A shared linear head maps
each vector to tag logits, $z_i=Wh_i+b$. Three entity types give
seven scores, two per type and one for `O`. Our example has 14 input
positions including the special tokens, so the head returns a
$14\times7$ array before the mask is applied. First-piece cross
entropy uses 11 of those rows.

Suppose the model gives probability $0.7$ to `B-ORG` at `Hu`
and $0.6$ to `I-ORG` at `Face`. Their loss terms are
$-\log0.7$ and $-\log0.6$. Sum those with the other labeled
words' contributions and divide by 11, not 14. The `-100` in
the table is a cross-entropy `ignore_index` for class-index
targets, not an eighth class. Ignoring the loss at `##gging`
does not remove that piece from attention. Its representation
can help the model predict the label at `Hu`. Padding can be
masked in both places; the second piece is part of the input
even though it has no target.

<a id="ner-constrained-decoding"></a>

## Decoding a valid sequence

In IOB2, `I-ORG` cannot follow `O` because there is no organization
mention to continue. Suppose the classifier gives `Hugging Face`
these scores:

| Word | `O` | `B-ORG` | `I-ORG` |
| --- | ---: | ---: | ---: |
| Hugging | 3 | 2 | — |
| Face | 1 | 0.9 | 4 |

The tag before `Hugging` is `O`. Taking each word's largest
logit yields `O I-ORG` with a score of $3+4=7$, but the
transition is illegal. Changing `I-ORG` to `B-ORG` would return
only `Face`. To find the best legal path, keep the best score
that can reach each possible final tag.

<a id="ner-viterbi-scores"></a>

Let $D_i(t)$ be the highest sum of logits on the first $i$ words
among paths ending in tag $t$, and $z_i(t)$ the logit for that tag
at word $i$. Consider only legal predecessors $s$:

$$
D_i(t)=z_i(t)+\max_{s\to t}D_{i-1}(s).
$$

Before the two words, $D_0(O)=0$ and all other scores are $-\infty$.
At `Hugging`, $D_1(O)=3$ and $D_1(B\text{-ORG})=2$. No legal path
ends in `I-ORG` there. Now score all three possible endings at `Face`:

| Final tag | Best predecessor and total |
| --- | --- |
| `O` | `O`: $1+3=4$ |
| `B-ORG` | `O`: $0.9+3=3.9$ |
| `I-ORG` | `B-ORG`: $4+2=6$ |

`I-ORG` wins at `Face`. Its stored predecessor is `B-ORG` at
`Hugging`. The
[[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/03 Морфология и разметка последовательностей#hmm-viterbi|Viterbi algorithm]]
recovers the rest of the path in the same way. For $T$ words and
$K$ tags, it checks at most $K^2$ pairs per word, for a running
time of $O(TK^2)$.

So far, transitions have been either allowed or forbidden.
The conditional random field (CRF) of
[Lample et al., §§2.2–2.3](https://aclanthology.org/N16-1030.pdf#page=3)
adds a learned score for each pair of tags. The gold path's
probability is the exponential of its score divided by the sum of
exponentials over all paths. The original model includes paths that
violate IOB in this sum. If we keep our fixed IOB2 mask and give
legal edges zero weight, our two words have five legal paths.
Their scores are $6$, $4$,
$3.9$, $3$, and $2.9$. The path `B-ORG I-ORG` accounts for about
$74\%$ of the sum of exponentials. A fixed mask at decoding time
does not require CRF training.

Convert a legal sequence to spans by opening a span on `B`,
continuing it on `I`, and closing it on `O`, the next `B`, or the
end of the sentence. The half-open interval `[17, 29)` contains
`Hugging Face` in the original string: 17 is the position of `H`,
and 29 is the space after `Face`. Take boundaries from the first
and last **words** in the mention. If the mention were just one
word, `Hugging`, it would still end after `gging`, even if its
tag came from the representation of `Hu`.

Count offsets from the original string. With pretokenized input,
the tokenizer may return offsets within each individual word;
add the word's position in the original string. Specify the units
as well. In `🙂 New York`, `New York` occupies `[2, 10)` in Unicode
code points, `[5, 13)` in UTF-8 bytes, and `[3, 11)` in UTF-16 code
units. The same emoji and space precede `New` each time, but the
emoji takes one code point, four bytes, or two code units.

<a id="ner-window-merge"></a>

### A mention across two windows

A window over a long document can cut a mention in two. Use
zero-based word windows `words[0:4]` and `words[3:7]`. The first
ends at `Hugging`. The second begins with that word and contains
`Face`. The first window cannot see the organization's end.

Suppose the first window scores `Hugging` as `(O, B-ORG) = (4, 1)`
and the second gives `(2, 3)`. Match the shared word by its document
position and average the scores: the result is `(3, 2)`, as above.
Use the second window's scores for `Face`. If the preceding tag
is `O`, decoding this part of the document once yields `B-ORG I-ORG`
and `[17, 29)`. Decoding the first window on its own could return
only `Hugging`. Deduplicating equal spans does not join incomplete
ones. Averaging is one way to combine scores; evaluate the choice on
mentions near window boundaries.

<a id="ner-span-metrics"></a>

## Scoring exact spans

[CoNLL-2003, §2.4](https://aclanthology.org/W03-0419.pdf#page=3)
credits exact matches. Compare triples of start, end, and type.
If a prediction gives just the first word of a longer mention,
it adds one extra predicted span and misses the gold span.

| Gold | Prediction of the same type |
| --- | --- |
| Maya Chen `[0, 9)` (PER) | Maya `[0, 4)` |
| Hugging Face `[17, 29)` (ORG) | Hugging `[17, 24)` |
| New York `[33, 41)` (LOC) | New `[33, 36)` |

Only `Chen`, `Face`, and `York` switched from `I` to `O`. Word
accuracy is $8/11$. Add 89 correctly classified `O` positions
and accuracy rises to $97/100$. Exact-span scores do not change:
$\mathrm{TP}=0$, $\mathrm{FP}=3$, and $\mathrm{FN}=3$.
Correcting only the tag for `Chen` matches one of the three spans
and raises $F_1$ to $1/3$.

$$
\begin{aligned}
P&=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\\
R&=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},\\
F_1&=\frac{2\mathrm{TP}}{2\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}.
\end{aligned}
$$

For micro-F1, sum true positives, false positives, and false
negatives over documents and types before taking the ratio.
An `O` tag on its own adds nothing to those counts. For macro-F1,
calculate $F_1$ for each type first, then average the scores.

Suppose a model finds all nine person mentions, adds one false person
mention, and misses the only location. Across the two types, micro-F1
is $18/20=0.9$. But $F_1$ is $18/19$ for `PER` and zero for `LOC`,
so macro-F1 is $9/19\approx0.474$. Report the score and the number of
gold mentions for each type when scores differ like this. A breakdown
by span length can reveal a different problem. If one-word names
score well but two-word names do not, inspect their end boundaries.

With [`seqeval`](https://github.com/chakki-works/seqeval#usage), state
the scheme and mode. In strict IOB2, the last tag in `O I-ORG`
does not start an entity. A mode that repairs `I` to `B` will
score a separate mention there. Use the same rule for invalid
sequences on validation and test.

<details>
<summary>Check the BIO tags, spans, and counts in Python</summary>

~~~python
import re
from itertools import product
from math import exp

text = "Maya Chen joined Hugging Face in New York last spring."
words = list(re.finditer(r"[A-Za-z]+|\.", text))
gold = "B-PER I-PER O B-ORG I-ORG O B-LOC I-LOC O O O".split()
pred = "B-PER O O B-ORG O O B-LOC O O O O".split()
word_ids = (None, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, None)

first_labels, all_labels = [], []
for i, w in enumerate(word_ids):
    label = gold[w] if w is not None else -100
    first = w is not None and (i == 0 or w != word_ids[i - 1])
    first_labels.append(label if first else -100)
    if w is not None and not first and label.startswith("B-"):
        label = "I-" + label[2:]
    all_labels.append(label)
assert first_labels[4:7] == ["B-ORG", -100, "I-ORG"]
assert all_labels[4:7] == ["B-ORG", "I-ORG", "I-ORG"]
assert sum(label != -100 for label in first_labels) == 11
assert sum(label != -100 for label in all_labels) == 12

def spans(tags):
    active, result = None, set()
    for i, tag in enumerate([*tags, "O"]):
        prefix, _, kind = tag.partition("-")
        if prefix == "I":
            if active is None or active[1] != kind:
                raise ValueError(f"Invalid IOB2 tag at word {i}: {tag}")
            continue
        if active is not None:
            start, old_kind = active
            result.add((words[start].start(), words[i - 1].end(), old_kind))
        active = (i, kind) if prefix == "B" else None
    return result

g, p = spans(gold), spans(pred)
assert g == {(0, 9, "PER"), (17, 29, "ORG"), (33, 41, "LOC")}
assert p == {(0, 4, "PER"), (17, 24, "ORG"), (33, 36, "LOC")}
tp, fp, fn = len(g & p), len(p - g), len(g - p)
assert (tp, fp, fn) == (0, 3, 3)
assert sum(a == b for a, b in zip(gold, pred)) == 8

def allowed(previous, tag):
    return not tag.startswith("I-") or previous in ("B-" + tag[2:], tag)

def valid(tags):
    previous = "O"
    for tag in tags:
        if not allowed(previous, tag):
            return False
        previous = tag
    return True

def viterbi(rows):
    prev, back = {"O": 0.0}, []
    for row in rows:
        cur, parent = {}, {}
        for tag, logit in row.items():
            prior = [p for p in prev if allowed(p, tag)]
            if prior:
                p = max(prior, key=prev.get)
                cur[tag] = prev[p] + logit
                parent[tag] = p
        if not cur:
            raise ValueError("No legal tag path")
        prev = cur
        back.append(parent)
    tag = max(prev, key=prev.get)
    score, path = prev[tag], []
    for parent in reversed(back):
        path.append(tag)
        tag = parent[tag]
    return tuple(reversed(path)), score

scores = ({"O": 3, "B-ORG": 2}, {"I-ORG": 4, "B-ORG": 0.9, "O": 1})
free = tuple(max(row, key=row.get) for row in scores)
assert free == ("O", "I-ORG") and not valid(free)
path, best_score = viterbi(scores)
assert (path, best_score) == (("B-ORG", "I-ORG"), 6)

legal = [tags for tags in product(*scores) if valid(tags)]
legal_scores = sorted(sum(row[tag] for row, tag in zip(scores, tags)) for tags in legal)
assert legal_scores == [2.9, 3, 3.9, 4, 6]
probability = exp(best_score) / sum(exp(score) for score in legal_scores)
assert round(probability, 2) == 0.74

window1, window2 = (4, 1), (2, 3)
merged = dict(zip(("O", "B-ORG"), ((a + b) / 2 for a, b in zip(window1, window2))))
assert viterbi((merged, scores[1])) == (path, best_score)
assert spans(("O", "O", "O", *path, *("O",) * 6)) == {(17, 29, "ORG")}

s = "🙂 New York"
i, j = s.index("New"), len(s)
assert (i, j) == (2, 10)
assert tuple(len(s[:k].encode("utf-8")) for k in (i, j)) == (5, 13)
assert tuple(len(s[:k].encode("utf-16-le")) // 2 for k in (i, j)) == (3, 11)

print(f"{tp=} {fp=} {fn=}; F1={2 * tp / (2 * tp + fp + fn):.1f}")
~~~

</details>

<a id="ner-nested"></a>

## When one entity contains another

A single BIO sequence cannot put two tags on the same word.
Suppose the annotation guidelines mark `New York` as a location
and `New York University` as an organization. Both start at `New`.
The answer in word coordinates is `{(0, 2, LOC), (0, 3, ORG)}`.
One tag at word 0 can encode only one of these spans.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/ner-2026-11-22/park-flat-nested.png|Panel b shows separate boxes for flat entities. Panel c adds boxes inside some of those entities.]]

*Yesol Park, Gyujin Son, and Mina Rho, [Biomedical Flat and Nested Named Entity Recognition, Figure 1](https://www.mdpi.com/2076-3417/14/20/9302#fig_body_display_applsci-14-09302-f001), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original figure, unmodified.*

In panel (b), `Clostridium perfringens` has one box. Panel (c)
adds a second box that ends just after `Clostridium`; the outer
box still covers both words. One `B` tag at the first word cannot
return both endpoints.

In [Figure 3b of Park et al.](https://www.mdpi.com/2076-3417/14/20/9302#fig_body_display_applsci-14-09302-f003),
the classifier reads a separate representation for each span.
`New York University` has six candidates: three one-word spans,
two two-word spans, and one three-word span. The encoder reads the
text once. For each candidate, the classifier can use the vectors
at its two endpoints and choose an entity type or `NONE`. It can
assign `LOC` to `[0, 2)`, `ORG` to `[0, 3)`, and `NONE` to the
four other spans. Decisions for different intervals are independent,
so one mention can contain another.

For $T$ words there are $T(T+1)/2$ contiguous candidates. With a
limit of two words, `New York` is still a candidate, but
`New York University` is gone before classification. Discontinuous
mentions need another representation: one pair of boundaries would
also include the words in the gap.

The next chapter asks for one prediction for a whole document.
There are no word or mention boundaries to recover.

## Sources

- Erik F. Tjong Kim Sang and Fien De Meulder, [CoNLL-2003, §§2.3–2.4](https://aclanthology.org/W03-0419/): original tags and evaluation.
- Jacob Devlin et al., [BERT, §5.3 and Figure 4d](https://aclanthology.org/N19-1423/): classifying the first wordpiece.
- Guillaume Lample et al., [Neural Architectures for Named Entity Recognition, §§2.2–2.3](https://aclanthology.org/N16-1030.pdf#page=3): CRF training and sequence decoding.
- Hugging Face, [Token classification](https://huggingface.co/learn/llm-course/chapter7/2): `word_ids()`, label alignment, and evaluation.
- Kwangmin Kim and Doheon Lee, [Context-aware multi-token concept recognition](https://doi.org/10.1186/s12859-021-04248-8), Figure 3.
- Yesol Park, Gyujin Son, and Mina Rho, [Biomedical Flat and Nested Named Entity Recognition](https://doi.org/10.3390/app14209302), §§2.1–2.3 and 4.2: BIO, nested annotations, and span classification.

**Previous:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03 BERT, RoBERTa и DeBERTa|BERT, RoBERTa, and DeBERTa]] ·
**Next:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03b Классификация документов|Document classification]].
