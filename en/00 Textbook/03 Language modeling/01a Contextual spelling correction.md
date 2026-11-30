---
title: Contextual spelling correction
description: "Generate spelling candidates, score them using neighboring words, and decide whether the original text should change."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/03 Языковое моделирование/01a Исправление опечаток по контексту.md"
translation_status: current
canonical_revision: "5c1ae82d6935dea37ce57e8a8ceab7c9817ae7cfde9ccb0e8651d28a3219bb34"
translation_reviewed: "2026-11-30"
last_updated: 2026-11-30
last_verified: 2026-11-30
reference_terms:
  - label: "Spelling candidates and Damerau–Levenshtein distance"
    anchor: spelling-candidates
  - label: "Noisy-channel spelling correction"
    anchor: spelling-noisy-channel
  - label: "Scoring a correction with left and right context"
    anchor: spelling-context
  - label: "Real-word errors and the correction threshold"
    anchor: spelling-real-word
  - label: "Evaluating spelling corrections and false edits"
    anchor: spelling-evaluation
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/D.pdf
  - https://aclanthology.org/C90-2036/
  - https://aclanthology.org/2023.findings-acl.770/
  - https://aclanthology.org/2020.emnlp-demos.21/
previous: "[[00 Учебник/03 Языковое моделирование/01 Вероятность текста и next-token prediction]]"
next: "[[00 Учебник/02 Представление текста и токенизация/01 От слов к embeddings]]"
---

In *the actuall name*, one letter has been repeated: the intended word
is *actual*. In *was actuall happy*, a letter is missing: the intended
word is *actually*. Both corrections take one edit. A spellchecker that
sees only `actuall` has no evidence for choosing differently in the two
phrases.

![[00 Учебник/Assets/Figures/curated/spelling-correction-2026-11-30/huang-contextual-spelling-fig1-task5.png|The same typo appears in two lines. Before name, the correction is actual. Before happy, it is actually.]]

*Jing Huang, Zhengxuan Wu, Kyle Mahowald, and Christopher Potts,
[Inducing Character-level Structure in Subword-based Language Models with Type-level Interchange Intervention Training](https://aclanthology.org/2023.findings-acl.770/).
[Task 5 in Figure 1](https://aclanthology.org/2023.findings-acl.770.pdf#page=1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The crop retains
the task heading and both examples.*

<a id="spelling-candidates"></a>

## Generating candidates

Start with single-word replacements. Look for dictionary entries
one insertion, deletion, or substitution away from `actuall`.
Deleting either of the two adjacent `l` characters gives `actual`;
adding `y` gives `actually`. The two deletions produce the same
string, so `actual` enters the candidate list once.

The [[00 Учебник/02 Представление текста и токенизация/01 Представление текста числами#text-edit-distance|chapter on text representation]]
introduced Levenshtein distance. For spellchecking we can also count
an adjacent swap as a single operation. Now `form` and `from` are one
transposition apart rather than two substitutions apart. This is the
extra operation in Damerau–Levenshtein distance. For a radius of one,
we can enumerate edits of all four types and retain the resulting
strings that are in the dictionary.

A small radius saves work but rules out some answers. If the
dictionary lacks the intended surname or the surname is two edits
away, the ranker cannot retrieve it. A dictionary lookup will not flag
`form` typed in place of `from`, either: both are valid words.

<a id="spelling-noisy-channel"></a>

## The noisy channel

We proposed candidates by editing the observed form. To score the typo,
consider the reverse direction. Someone intending `actual` might hit
`l` twice. Someone intending `actually` might omit `y`. Those two
errors need not be equally frequent, although both cost one edit.

Write $x$ for the observed word, $w$ for a candidate intended word,
and $c$ for the rest of the sentence. In a **noisy-channel model**, a
word is first chosen in context and can then be corrupted as it is
typed. Suppose the corruption depends on that word but not on its
neighbors. Bayes' rule gives

$$
P(w\mid x,c)=
\frac{P(x\mid w)\,P(w\mid c)}{P(x\mid c)}.
$$

$P(x\mid w)$ asks how often someone types $x$ when they intend $w$.
The probability that they meant $w$ given the observed typo is on
the left. When we compare candidates, $x$ and $c$ stay fixed, so the
denominator is the same for every candidate. We can rank them by
the product in the numerator.

If 20 out of 1,000 attempts to type `actual` produced `actuall`, the
channel estimate for this pair would be $20/1000=0.02$. The denominator
includes correctly typed instances. If we kept only the misspellings,
we could estimate which error occurs *given that there was an error*,
but not the chance that the word was typed correctly.

Rare words yield too few examples for whole-word counts.
[Kernighan, Church, and Gale](https://aclanthology.org/C90-2036.pdf)
count character edits instead. To estimate the chance of dropping `y`
after `l`, for example, count occasions where intended `ly` was typed
as `l` and divide by the number of original occurrences of `ly`. The
result can score a typo in a word that never appeared in the labeled
pairs. The counts depend on the kind of error: a channel estimated
from keyboard input may rank OCR errors poorly.

<a id="spelling-context"></a>

## Scoring changes on both sides

Compare *That was actuall proof* and *She was actuall happy*. The word
immediately before the typo is the same. A choice based only on
$P(\text{actual}\mid\text{was})$ and
$P(\text{actually}\mid\text{was})$ therefore cannot give different
answers. Substitute each candidate $w$ between its neighbors $u$ and
$v$ and score the resulting sentence. Under a
[[00 Учебник/03 Языковое моделирование/00 N-граммная языковая модель|bigram language model]],
only two factors change when we replace one word:

$$
S(w)=P(x\mid w)\,P(w\mid u)\,P(v\mid w).
$$

The first factor comes from the error model. The other two come from
the probability of the full sentence: $P(w\mid c)=P(w,c)/P(c)$, where
$P(w,c)$ is the probability of the sentence with the candidate in place.
Every candidate has the same denominator $P(c)$. In the bigram product,
the transition from $u$ to $w$ and the transition from $w$ to $v$ are
the only factors that change. In a trigram model, $w$ also affects
the probability of the second word to its right, when there is one.

Use the following illustrative probabilities, not corpus estimates:

| Quantity | `actual` | `actually` |
|---|---:|---:|
| $P(x\mid w)$ | 0.02 | 0.005 |
| $P(w\mid \text{was})$ | 0.02 | 0.04 |
| $P(\text{proof}\mid w)$ | 0.05 | 0.002 |
| $P(\text{happy}\mid w)$ | 0.001 | 0.03 |

Before using the next word, `actual` scores twice as high:
$0.02\cdot0.02$ against $0.005\cdot0.04$. Before `happy`, the score
for `actually` becomes $0.005\cdot0.04\cdot0.03=0.000006$. The table
scales all scores by $10^6$.

| Right neighbor | `actual` | `actually` |
|---|---:|---:|
| `proof` | 20 | 0.4 |
| `happy` | 0.4 | 6 |

`actual` wins before `proof`; `actually` wins before `happy`.
Each row compares two candidates for the same phrase. The scores
are unnormalized, so they do not give the probability of a correct edit.

For longer sequences it is convenient to add log probabilities.
With a [[00 Учебник/03 Языковое моделирование/01 Вероятность текста и next-token prediction#nlm-sequence-nll|long-context autoregressive model]],
compare the log probabilities of the complete versions of the sentence.
The model scores the words to the right after each candidate has been
inserted. Scoring only the candidate after the prefix would discard
the right context. The two bigrams were enough because each candidate
occupied one word position. With a subword tokenizer, candidates may
take different numbers of tokens. Use the same tokenizer for both
versions and include the rest of the sentence and the end of the
sequence in each probability.

<a id="spelling-real-word"></a>

## When the observed word is valid

In *I came form Kazan*, we want `from`. In *Fill in this form*,
`form` is correct. In both sentences, consider leaving `form`
unchanged as well as replacing it with `from`. Keeping the input
is also an option for a string outside the dictionary, for example
when the spellchecker finds no suitable replacement.

Say the channel probabilities $P(\text{form}\mid\text{form})$ and
$P(\text{form}\mid\text{from})$ are 0.99 and 0.001, respectively.
The language-model score of the sentence with `from` must be
more than 990 times the score of the original just to make the edit
the winning candidate.

Suppose the language model assigns *I came from Kazan* 1,500 times
the probability of the original sentence. After including the chance of
the typo, the score ratio is $S(\text{from})/S(\text{form})
=1500\cdot0.001/0.99\approx1.52$. The replacement wins, but its
score is less than twice the original score.

For automatic replacement, require that the log-score difference
$\log S(w)-\log S(x)$ exceed a threshold $\theta$. At $\theta=0$,
`from` passes. At $\theta=\log 2$, the text stays as it was: the
corrected sentence would need a language-model score more than
1,980 times the original. If the language model already prefers
`form` in *Fill in this form*, the channel reinforces that choice.

Choose the threshold on held-out text with both errors and correctly
spelled words. For fixed scores, raising the threshold never increases
the number of edits. Some of the rejected edits may have been correct.

A rare surname or product code can be valid even if the language
model gives a common word a higher score. In those fields, suggest
a correction without overwriting the input.

<a id="spelling-evaluation"></a>

## Measuring corrections and false edits

Suppose a test contains 1,000 words, including 20 typos. The correct
answer is on the candidate list for 18 of the 20, so this list puts a
90% ceiling on correction recall. Say the system changes 16 of the
misspelled words and gets 14 of those replacements right. It also
changes five words that were correct in the input.

It attempted 21 edits. An edit at a genuinely misspelled position
counts toward **detection** even if the replacement is wrong:
precision is $16/21\approx76.2\%$ and recall is $16/20=80\%$.
For **correction**, both the position and the replacement have to
be right: precision is $14/21\approx66.7\%$ and recall is $14/20=70\%$.
Of the words that were correct, $5/980\approx0.51\%$ were corrupted.
Scoring only the misspelled positions would hide that rate.

Context can also enter a model without an explicit channel score.
In [NeuSpell, § 2](https://aclanthology.org/2020.emnlp-demos.21.pdf#page=2),
a neural model reads the sentence and predicts the intended word
at each position from a fixed vocabulary. The target equals the
input at unchanged positions. For `She was actuall happy`, the
target would be `She was actually happy`: one output label asks
for a correction and the other three ask the model to keep the
input words. A single output label per input word cannot express
edits that change the number of words.

[NeuSpell, §§ 3–4](https://aclanthology.org/2020.emnlp-demos.21.pdf#page=3)
creates training data by introducing errors into clean sentences.
The authors evaluate separately on natural misspellings and on
ambiguous strings with more than one plausible correction. Recovery
from randomly dropped letters does not tell us how often the model
fixes a naturally occurring word confusion or preserves an unusual
but correctly spelled name.

A bigram table keeps separate counts for `actual proof` and `actual evidence`.
Seeing the first pair does not increment the count of the second.
The [[00 Учебник/02 Представление текста и токенизация/01 От слов к embeddings|chapter on Word2Vec and GloVe]]
uses similar contexts to learn similar word vectors.

## Sources

- Jurafsky and Martin, [Speech and Language Processing, Appendix D](https://web.stanford.edu/~jurafsky/slp3/D.pdf):
  § D.1 on candidate edits and the two bigram factors;
  § D.2 on scoring sentences and keeping the original among the candidates (Figure D.6).
- Kernighan, Church, and Gale (1990), [A Spelling Correction Program Based on a Noisy Channel Model](https://aclanthology.org/C90-2036/):
  estimating probabilities for character edits.
- Huang et al. (2023), [Inducing Character-level Structure in Subword-based Language Models](https://aclanthology.org/2023.findings-acl.770/):
  Figure 1 and § 3.5 on errors with different corrections in different contexts.
- Jayanthi, Pruthi, and Neubig (2020), [NeuSpell](https://aclanthology.org/2020.emnlp-demos.21/):
  §§ 2–4 on word prediction, synthetic errors, and evaluation in context.

**Previous:** [[00 Учебник/03 Языковое моделирование/01 Вероятность текста и next-token prediction|Text probability and next-token prediction]].

**Next:** [[00 Учебник/02 Представление текста и токенизация/01 От слов к embeddings|Word2Vec, GloVe, and distributional representations]].
