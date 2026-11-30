---
title: Grammatical error correction
description: "Represent edits as spans, compare sentence generation and edit tagging, and compute a reference-based score."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08a Грамматическая коррекция текста.md"
translation_status: current
canonical_revision: "a4c0decd35d7481ec58ff4d3461f94dde45d82d778a6c8186ef9940300e89cd1"
translation_reviewed: "2026-11-30"
last_updated: 2026-11-30
last_verified: 2026-11-30
reference_terms:
  - label: "Minimal correction and edit spans"
    anchor: gec-spans
  - label: "Sentence generation and edit tagging"
    anchor: gec-models
  - label: "GECToR and iterative correction"
    anchor: gec-iteration
  - label: "Morphological edits for Russian"
    anchor: gec-russian
  - label: "F0.5 and reference edit scoring"
    anchor: gec-evaluation
primary_sources:
  - https://aclanthology.org/2020.bea-1.16/
  - https://aclanthology.org/2023.findings-emnlp.400/
  - https://aclanthology.org/2025.acl-srw.82/
  - https://aclanthology.org/P17-1074/
  - https://aclanthology.org/E17-2037/
  - https://aclanthology.org/2024.eacl-long.76/
previous: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод]]"
next: "[[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста]]"
---

*A boy go schol every Monday* needs a different verb form, an
inserted `to`, and a spelling correction. The result, *A boy
goes to school every Monday*, keeps the original day. *A boy
goes to school every Tuesday* is grammatical but says something
different.

The [[00 Учебник/03 Языковое моделирование/01a Исправление опечаток по контексту|spelling chapter]]
treated correction as replacing one word. **Grammatical error
correction** (GEC) can also insert, delete, or reorder words.
The annotation instructions determine which changes belong in
the task. The original sentence can be fixed without moving
*every Monday* to the start. A fluency edit may move it anyway.
[JFLEG](https://aclanthology.org/E17-2037/) uses the broader instruction and supplies four
independently corrected versions of each sentence.

<a id="gec-spans"></a>

## Representing edits

Treat each word and the period as a separate token, and start
numbering at zero. An edit gives a start offset, an exclusive
end offset, and a replacement string.

~~~text
0:A  1:boy  2:go  3:schol  4:every  5:Monday  6:.
~~~

| Span | Replacement |
|---|---|
| [2, 3) | `goes` |
| [3, 3) | `to` |
| [3, 4) | `school` |

The first row replaces a single token. The second has equal
start and end offsets, so it inserts `to` before `schol` without
consuming a token. Deletion is the opposite: the span contains
one or more tokens and the replacement is empty. The offsets
refer to the untouched source. We can read it left to right
while building a separate output. If we insert `to` into the
original array and then replace index 3, we overwrite the
insertion instead of `schol`.

A corrected sentence does not determine a unique set of edits.
Replacing `go` with `goes to` produces the same text as the
first two rows, but records different boundaries. When a corpus
stores only sentence pairs, the edits must be recovered by
aligning the tokens. In [ERRANT](https://aclanthology.org/P17-1074/), lemmas and parts of
speech help determine the alignment. Rules then decide which
adjacent changes to merge.

<a id="gec-models"></a>

## Generating the sentence or tagging edits

As in [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод|machine translation]],
an encoder can read the source sentence and a decoder can learn
to generate the target. Here the two sentences are in the same
language and share most tokens. In the pair *A boy go schol →
A boy goes to school*, the next target token after `A boy goes`
is `to`. The decoder also predicts the words that did not change.
A decoder can rearrange words or replace a long phrase, but it
can also rewrite text that was already correct.

A tagger instead predicts an operation for each input position.
On the left of Li et al.'s figure, the decoder generates the
entire correction. On the right, unchanged words get `$KEEP`.
The `$A_to` tag on `goes` appends `to` after that word;
`$R_school` replaces `schol`. Applying the operations to the
original sentence produces the output without decoding it one
token at a time.

![[00 Учебник/Assets/Figures/curated/gec-2026-11-30/maingec-seq2seq-seq2edit-fig1.png|On the left the decoder produces every target token. On the right the encoder predicts an insertion after goes and a replacement for schol.]]

*Jiahao Li, Quan Wang, Chiwei Zhu, Zhendong Mao, and Yongdong Zhang,
[Grammatical Error Correction via Mixed-Grained Weighted Training](https://aclanthology.org/2023.findings-emnlp.400/) ·
[Figure 1](https://aclanthology.org/2023.findings-emnlp.400.pdf#page=3) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Both panels and their labels are retained in the crop.*

<a id="gec-iteration"></a>

## How GECToR applies several edits

[GECToR](https://aclanthology.org/2020.bea-1.16/) turns each training pair into an input
sentence with edit tags. When a word is split into subwords, the
classifier reads its first subword's representation. The target
for `boy` is `KEEP`; for `schol` it is replacement with `school`.
In our example the alignment maps
`go` to `goes to`: change the verb form, then append another
word. The original tagger predicts one label per token per pass.
If `go` receives the verb-form tag, the insertion will take
another pass. It can fix `schol` at the same time as `go`,
since they are separate positions.

~~~text
Input:   A boy go schol every Monday .
Pass 1:  A boy goes school every Monday .
Pass 2:  A boy goes to school every Monday .
~~~

On the second pass, the encoder reads `goes school` and the
insertion tag belongs to the new `goes`. An all-`KEEP` pass
would leave the text unchanged. A fixed pass limit stops the
tagger from repeatedly editing its own revisions. The paper
traces another example in [Table 3](https://aclanthology.org/2020.bea-1.16.pdf#page=3).

Appending `to` and replacing a word with `school` require tags
that name the new word. A verb-form tag can instead represent
changes to several lemmas, including `go → goes` and
`read → reads`. A separate rule or dictionary realizes the
form. This covers more words without adding a separate label for
each. The fixed tag set still imposes a limit: the classifier
cannot request a rare insertion absent from its label vocabulary,
while a subword decoder can assemble the word from pieces.

GECToR was pretrained on clean sentences with artificial errors
and fine-tuned on corrections from learner corpora. The final
stage also used examples with no errors, where every target tag
is `KEEP`. Such pairs teach the model to copy an already valid
`A boy goes to school` rather than make an edit in every sentence.
At inference the authors also increased the score of `KEEP` to
make the system more conservative.

<a id="gec-russian"></a>

## Deriving edits for Russian

In Nasyrova and Sorokin's example, one annotation fixes
`прецтавления`; another replaces `черных дыр` with
`о черных дырах`. The alignment decomposes the second
annotation: insert `о`, keep `черных`, and change the case
of the noun `дыр`. The lemma `дыра` and the plural number stay
the same. The adjective has the same spelling in the genitive
and prepositional plural, so it does not need a replacement.

![[00 Учебник/Assets/Figures/curated/gec-2026-11-30/russian-gec-preprocessing-fig1.png|Two annotated spans are aligned to corrected tokens. The resulting labels identify a spelling fix, an insertion of о, and a case change from дыр to дырах.]]

*Regina Nasyrova and Alexey Sorokin,
[Grammatical Error Correction via Sequence Tagging for Russian](https://aclanthology.org/2025.acl-srw.82/) ·
[Figure 1](https://aclanthology.org/2025.acl-srw.82.pdf#page=4) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The crop contains the full preprocessing diagram; `OK` denotes `KEEP`.*

The model labels both words and the gaps between them. The gap
after `прецтавления` receives the insertion of `о`, while the
word itself receives the spelling tag. Both can be predicted in
one pass. The case-change tag does not store the string `дырах`.
The postprocessor produces that form using morphological
analysis and an inflection dictionary. Likewise, a spelling
tag identifies a position; a separate model proposes the new
spelling. This is one way to turn
[[00 Учебник/02 Представление текста и токенизация/03 Морфология и разметка последовательностей|morphological features]]
into text edits.

<a id="gec-evaluation"></a>

## Scoring edits against a reference

Take the three reference edits in the table and treat their
boundaries as fixed. An edit counts as correct if both the span
and the replacement match. System A fixes only the verb.
System B fixes the verb and adds `to`, but misses `schol`
and changes `Monday` to `Tuesday`.

| System | TP | FP | FN |
|---|---:|---:|---:|
| A | 1 | 0 | 2 |
| B | 2 | 1 | 1 |

A has precision $1/1$ and recall $1/3$. Both are $2/3$ for B.
Minimal-edit evaluation often uses $F_{0.5}$, which penalizes
unmatched proposed edits more than missed ones. Substituting
precision and recall gives a formula in the three counts:

$$
F_{0.5}=\frac{1.25\,\mathrm{TP}}
{1.25\,\mathrm{TP}+\mathrm{FP}+0.25\,\mathrm{FN}}.
$$

A scores $5/7\approx0.714$; B scores $2/3\approx0.667$.
At fixed TP, one false positive adds four times as much to
the denominator as one false negative. A wins despite fixing
fewer of the marked errors. These are hand-calculated scores
with prescribed edit spans, not a run of a scoring toolkit.

[MaxMatch (M²)](https://aclanthology.org/N12-1067/) searches for
an edit segmentation of the prediction that fits the reference.
ERRANT extracts and labels edits before comparing them, so we
can score spelling, prepositions, or agreement separately.
For detection, an edit may earn credit for locating the faulty
span even if the new text is wrong. Correction requires the
replacement as well.

Scores still depend on the annotations. One editor might write
*A boy goes to school every Monday*, while another might front
*every Monday*. If both are acceptable under the task's policy,
a single reference leaves some valid answers unlisted.
[Palma Gomez and Rozovskaya](https://aclanthology.org/2024.eacl-long.76/) added independent
references to Russian sentences from RULEC and RU-Lang8 so
evaluation can account for more of that variation.

## Sources

- Li et al., [MainGEC](https://aclanthology.org/2023.findings-emnlp.400/), §§ 2.2–2.3 and Figure 1: sentence generation and edit tagging.
- Omelianchuk et al., [GECToR](https://aclanthology.org/2020.bea-1.16/), §§ 2–6: alignment, the tag set, iterative correction, and training.
- Nasyrova and Sorokin, [Grammatical Error Correction via Sequence Tagging for Russian](https://aclanthology.org/2025.acl-srw.82/), § 3 and Figures 1–2: morphological alignment and insertion labels.
- Bryant, Felice, and Briscoe, [ERRANT](https://aclanthology.org/P17-1074/), §§ 2–4: deriving and typing edits; Dahlmeier and Ng, [Better Evaluation for Grammatical Error Correction](https://aclanthology.org/N12-1067/), MaxMatch.
- Napoles, Sakaguchi, and Tetreault, [JFLEG](https://aclanthology.org/E17-2037/), §§ 2–3; Palma Gomez and Rozovskaya, [Multi-Reference Benchmarks](https://aclanthology.org/2024.eacl-long.76/), §§ 2–3: annotation policy and multiple references.

**Previous:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод|Machine translation]].

**Next:** [[00 Учебник/06 Encoder, Decoder и Encoder-Decoder/09 Суммаризация текста|Text summarization]].
