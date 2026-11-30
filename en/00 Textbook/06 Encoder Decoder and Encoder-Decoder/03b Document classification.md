---
title: Document classification
description: "Sentiment and text classification, from TF-IDF and fastText to BERT, textual entailment, and error analysis."
type: textbook-chapter
status: canonical
locale: en
translation_status: current
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03b Классификация документов.md"
canonical_revision: "ef61c222c6683c1054de2b4bfd4393eed58f864438ddec6e8d596bef57696224"
translation_reviewed: "2026-12-01"
last_updated: 2026-12-01
last_verified: 2026-12-01
reference_terms:
  - label: "TF-IDF and bigrams for text classification"
    anchor: doccls-tfidf
  - label: "Sentiment lexicons, VADER modifiers, and emotion"
    anchor: doccls-sentiment-lexicons
  - label: "Logistic regression and multinomial naive Bayes"
    anchor: doccls-linear
  - label: "fastText: averaging feature vectors"
    anchor: doccls-fasttext
  - label: "BERT: document classification with CLS"
    anchor: doccls-bert
  - label: "Evaluating a text classifier and choosing a threshold"
    anchor: doccls-evaluation
  - label: "Textual entailment: premise, hypothesis, and three labels"
    anchor: doccls-nli
  - label: "Annotation artifacts in NLI and the HANS test"
    anchor: doccls-nli-diagnostics
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/4.pdf
  - https://web.stanford.edu/~jurafsky/slp3/B.pdf
  - https://web.stanford.edu/~jurafsky/slp3/23.pdf
  - https://ojs.aaai.org/index.php/ICWSM/article/view/14550
  - https://github.com/cjhutto/vaderSentiment
  - https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm
  - https://scikit-learn.org/1.9/modules/feature_extraction.html#tfidf-term-weighting
  - https://aclanthology.org/E17-2068/
  - https://aclanthology.org/N19-1423/
  - https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-applications/finetuning-bert.md#L46-L68
  - https://scikit-learn.org/1.9/modules/classification_threshold.html
  - https://scikit-learn.org/1.9/modules/calibration.html
  - https://aclanthology.org/D15-1075/
  - https://aclanthology.org/N18-1101/
  - https://aclanthology.org/N18-2017/
  - https://aclanthology.org/P19-1334/
previous: "[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03a Распознавание именованных сущностей]]"
next: "[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов]]"
---

“Great screen, awful battery” and “Awful screen, great battery” contain
the same words. But if we want sentiment about the screen, the first
review is positive and the second negative. A bag-of-words classifier
sees identical features and will give the same answer for any choice
of weights. Unlike entity tagging, this task gives the whole text
one label. The annotation instructions specify what it means: sentiment
about the screen, even if the writer also discusses the battery.

<a id="doccls-tfidf"></a>

## What a bag of words loses

Start with four toy reviews. Lowercasing and removing punctuation
gives the following tokens:

| Review | Tokens | Screen sentiment |
| --- | --- | --- |
| 1 | `great screen awful battery` | positive |
| 2 | `awful screen great battery` | negative |
| 3 | `bright screen weak speakers` | positive |
| 4 | `dim screen loud speakers` | negative |

A unigram bag has one coordinate for each of the nine known words.
Its value counts occurrences of that word in a review. TF-IDF
reweights those counts. A term that appears in fewer documents
gets a larger multiplier, but that multiplier does not encode
which class the term predicts.

In [scikit-learn's smoothed convention](https://scikit-learn.org/1.9/modules/feature_extraction.html#tfidf-term-weighting),
$N$ is the number of documents, $\operatorname{df}(t)$ is the
number of documents that contain term $t$, and $c_t$ is the
term's count in the current document:

$$
\begin{aligned}
\operatorname{idf}(t)&=1+\log\frac{1+N}{1+\operatorname{df}(t)},\\
v_t&=c_t\,\operatorname{idf}(t),\\
x_t&=\frac{v_t}{\|v\|_2}.
\end{aligned}
$$

`screen` appears in all four reviews, so its IDF is 1. The terms
`great`, `awful`, and `battery` each appear in two, giving
$q=1+\log(5/3)\approx1.511$. Before normalization, the first
review has four nonzero weights $q,1,q,q$ in word order.
The norm is $\sqrt{1+3q^2}\approx2.801$. After division, the weight
for `screen` is about $0.357$; the other three weights are $0.539$
each. The second review has the same coordinates and values.
IDF and normalization cannot recover order after counting has
discarded it.

Bigrams retain the order of adjacent words. The first review
has `great screen`, while the second has `awful screen`. Using
only bigrams, each of these reviews has three active features.
Each feature appears in one document, giving
$1+\log(5/2)\approx1.916$ before normalization and $1/\sqrt{3}$
afterward. Now the vectors differ. A classifier can keep both
unigrams and bigrams: the former carry information to new combinations;
the latter distinguish known phrases. Bigrams do not connect distant
words. `the screen was far from great` has neither `great screen`
nor `awful screen`.

Fit the vocabulary and IDF on training documents. Keep them fixed
when evaluating the model. An unseen bigram does not add a coordinate at prediction time.
If no features survive, the vector is zero and a linear model scores
the input using only its intercept. In cross-validation, fit the
vectorizer inside each training fold so that the held-out documents
do not contribute to the statistics.

<a id="doccls-sentiment-lexicons"></a>

## Scoring sentiment with a lexicon

Before collecting labeled reviews, you can start with a lexicon:
look up each word's score and add the scores in the review.
The English [VADER lexicon](https://github.com/cjhutto/vaderSentiment)
assigns $+3.1$ to `great` and $-2.0$ to `awful`. It has no entries
for `screen` or `battery`. With punctuation removed, both reviews
sum to $1.1$. Swapping the words changes the sentiment about the
screen without changing the sum.

VADER adjusts the weights before adding them. In a simple case,
`very` adds $0.293$ to a positive weight, while `not` just before
a scored word multiplies its weight by $-0.74$. After applying its
rules, VADER converts the sum $s$ to its `compound` score:

$$
\operatorname{compound}(s)=\frac{s}{\sqrt{s^2+15}}.
$$

| Text | Sum after rules | `compound` |
| --- | ---: | ---: |
| `great screen` | 3.100 | 0.6249 |
| `very great screen` | 3.393 | 0.6590 |
| `not great screen` | −2.294 | −0.5096 |
| `great screen awful battery` | 1.100 | 0.2732 |
| `awful screen great battery` | 1.100 | 0.2732 |

These are outputs from VADER 3.3.2. Its other rules account for
capitalization, punctuation, and the conjunction `but`.
`compound` ranges from $-1$ to $1$; it is not a probability.
For `quasar` the score is zero because the word is missing from
the lexicon. A zero score alone does not establish neutral sentiment.

To score the screen, first find the phrase about it, then apply
the lexicon and handle negation within that phrase. The first review
gives `great screen`; the second gives `awful screen`.
In `The screen looks fine, until you take it outside`, the second
clause qualifies the praise, which a word lookup can miss.
For a new domain or language, check which words the lexicon covers
and how their meanings shift in those texts.

Polarity and emotion type are distinct labels. `Angry` and `afraid`
can both express negative sentiment but name different emotions.
In [NRC EmoLex](https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm),
a word can be associated with multiple categories, such as fear
and sadness. Count matches separately for each category. These
counts describe the words in the text, not the writer's mental state.

<a id="doccls-linear"></a>

## From features to a probability

For $y=1$, “the writer liked the screen,” logistic regression
uses $z=w^\top x+b$ and $p=\sigma(z)$. Suppose the only nonzero
weights are $+1.2$ for `great screen` and $-1.2$ for
`awful screen`, with $b=0.1$. Use the bigram-only vectors above.

| Review | Logit | $p(y=1\mid x)$ |
| --- | --- | ---: |
| 1 | $0.1+1.2/\sqrt{3}\approx0.793$ | 0.688 |
| 2 | $0.1-1.2/\sqrt{3}\approx-0.593$ | 0.356 |

The weights are illustrative. To see how a model could learn
their signs, start with weights and intercept at zero. At $p=0.5$,
the derivative of binary cross entropy with respect to a weight
is $(p-y)x_t$. The positive review contributes
$-0.5/\sqrt{3}\approx-0.289$ to the gradient for `great screen`,
so gradient descent raises that weight. The negative review
contributes $+0.289$ for `awful screen`, so the weight falls.
A penalty on large weights limits the effect of rare bigrams
that happen to occur with just one label.

With unigrams alone, $x_1=x_2$ forces the model to assign the same
probability to opposite labels. The pair's average cross entropy
is minimized at $p=0.5$. Any deterministic decision from that
vector alone gets at least one of the two reviews wrong. The
representation sets that limit before optimization begins.

### Naive Bayes on the same reviews

Multinomial naive Bayes counts words within each class instead of
adjusting weights to reduce classification loss. With add-one
smoothing, the probability of `bright` in the positive class is
$(1+1)/(8+9)=2/17$. It is $1/17$ in the negative class: `bright`
never appears there, but smoothing keeps its probability above zero.
There are eight tokens per class, nine words in the vocabulary,
and two reviews per class, so the class priors are equal.

Compare class scores for the third review (`bright screen weak speakers`).
The class priors are equal. `screen` and `speakers` give the same
factors in each class. `bright` and `weak` are each twice as likely
in the positive class. The likelihood ratio is $2\cdot2=4$, and
the difference of the log scores is $\log 4$. Normalizing the ratio
$4:1$ gives $4/5=0.8$ for the positive class. The model was trained
on this review, so assess accuracy and calibration on other reviews.

The model multiplies word probabilities as if the occurrences
were independent given the class. A repeated word contributes
another factor, but changing the order changes nothing. The first
two reviews therefore get identical scores, as they do under
unigram logistic regression. [Jurafsky and Martin, §B.2](https://web.stanford.edu/~jurafsky/slp3/B.pdf)
derive smoothing and show how it lets other words contribute
when one word never appeared in a class.

<details>
<summary>Check the feature vectors, probabilities, and gradients in Python</summary>

~~~python
from collections import Counter
from math import exp, isclose, log, sqrt

docs = [
    "great screen awful battery", "awful screen great battery",
    "bright screen weak speakers", "dim screen loud speakers",
]
labels = [1, 0, 1, 0]

def terms(text, n):
    words = text.lower().split()
    return [" ".join(words[i:i+n]) for i in range(len(words) - n + 1)]

def fit_idf(texts, n):
    df = Counter(t for text in texts for t in set(terms(text, n)))
    return {t: 1 + log((1 + len(texts)) / (1 + d)) for t, d in df.items()}

def transform(text, n, idf):
    weights = {t: count * idf[t] for t, count in Counter(terms(text, n)).items()
               if t in idf}
    norm = sqrt(sum(v*v for v in weights.values()))
    return {t: v/norm for t, v in weights.items()} if norm else {}

idf1, idf2 = (fit_idf(docs, n) for n in [1, 2])
x1, x2 = (transform(d, 1, idf1) for d in docs[:2])
assert len(idf1) == 9 and idf1["screen"] == 1
assert all(isclose(x1[t], x2[t]) for t in x1)
assert isclose(x1["screen"], 0.35696573415957816)
assert transform("unseen vocabulary", 1, idf1) == {}

v1, v2 = (transform(d, 2, idf2) for d in docs[:2])
assert isclose(v1["great screen"], 1/sqrt(3))
assert "great screen" not in v2 and "awful screen" not in v1

sigmoid = lambda z: 1/(1 + exp(-z))
w = {"great screen": 1.2, "awful screen": -1.2}
score = lambda row: 0.1 + sum(w.get(t, 0) * value for t, value in row.items())
assert [f"{sigmoid(score(v)):.3f}" for v in (v1, v2)] == ["0.688", "0.356"]
grad = [-0.5 * v1["great screen"], 0.5 * v2["awful screen"]]
assert [f"{g:.3f}" for g in grad] == ["-0.289", "0.289"]

counts = [Counter(t for text, y in zip(docs, labels) if y == k
                  for t in terms(text, 1)) for k in (0, 1)]
def nb_prob(term, k):
    return (counts[k][term] + 1) / (sum(counts[k].values()) + len(idf1))
assert isclose(log(nb_prob("bright", 1) / nb_prob("bright", 0)), log(2))
assert nb_prob("screen", 1) == nb_prob("screen", 0)

def log_odds(text):
    return sum(log(nb_prob(term, 1) / nb_prob(term, 0))
               for term in terms(text, 1) if term in idf1)

assert isclose(log_odds(docs[0]), log_odds(docs[1]))
assert isclose(log_odds(docs[2]), log(4))
assert isclose(sigmoid(log_odds(docs[2])), 0.8)

print("Bigrams: p(positive) = " + ", ".join(f"{sigmoid(score(v)):.3f}" for v in (v1, v2)))
~~~

</details>

<a id="doccls-fasttext"></a>

## fastText: averaging learned features

The fastText classifier learns a vector for each word or n-gram
feature. It looks up vectors for the features that occur in a
review and feeds their average to the output layer.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/document-classification-2026-11-22/joulin-fasttext-figure1.png|The n-gram features x1, x2, and the remaining inputs feed one common hidden representation, which feeds the output.]]

*Armand Joulin, Edouard Grave, Piotr Bojanowski, and Tomas Mikolov, [Bag of Tricks for Efficient Text Classification, Figure 1](https://aclanthology.org/E17-2068.pdf#page=2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The complete diagram is cropped from the PDF; the labels are unchanged.*

If the first review's three bigram vectors are $(1,0)$,
$(0,0.5)$, and $(0.5,-0.5)$, their average is $(0.5,0)$. An
output weight $(1,-1)$ without bias gives a logit of $0.5$.
In the actual model, matrix $A$ stores the vectors and $B$
maps the pooled representation to class logits. With a normalized
bag of features $x$, the computation is $B(Ax)$. The product
has rank at most the hidden dimension. Token vectors do not
depend on their neighbors; local order comes in through inputs
such as `great screen`. In the [original model, §2.2](https://aclanthology.org/E17-2068.pdf#page=2),
hashing n-grams limits the size of the table.
Two bigrams that land in the same bucket share a vector. Other
features can still distinguish the reviews.

<a id="doccls-bert"></a>

## BERT: one output for the sequence

BERT receives ordered subwords with position information,
including `[CLS]` at the beginning and `[SEP]` at the end. In NER
we read several token states to get a tag per word. Review
classification reads a single vector associated with `[CLS]` and
trains a head on the document label. The two reviews have the
same bag of words but different token sequences, so their
`[CLS]` states can differ. Preserving order does not guarantee
that a classifier learns to focus on the screen.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/document-classification-2026-11-22/d2l-bert-one-seq.svg|Six tokens plus CLS and SEP enter BERT. Only the CLS representation feeds the Dense layer, which outputs a label.]]

*Aston Zhang, Zachary C. Lipton, Mu Li, and Alexander J. Smola, [Dive into Deep Learning, Figure 16.6.1](https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-applications/finetuning-bert.md#L46-L68), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original SVG, unmodified.*

The diagram has an output at every position, but the arrow to
the classifier comes from `[CLS]`. With two classes, use two logits
and a softmax, or one difference logit and a sigmoid. The binary
cross entropy agrees with the two-class cross entropy for
$z=z_+-z_-$. Some implementations transform the sequence state
before classification; D2L draws a small fully connected network.
If a review can receive both a `screen` label and a `battery`
label, those targets are not exclusive. One option is a separate
logit and sigmoid per label instead of a shared softmax.

Suppose the two sequence vectors after reading `[CLS]` are
$(0.6,-0.2)$ and $(-0.2,0.6)$. A head with weight $(1,-1)$
and bias $0.2$ produces logits $1$ and $-0.6$, or probabilities
about $0.731$ and $0.354$. This checks the head's arithmetic
with toy inputs; it is not a measurement of BERT. Full fine-tuning
updates the encoder and head. A frozen-encoder experiment trains
only the head. Compare the two on the same split. See
[BERT, §3 and Figure 4b](https://aclanthology.org/N19-1423/) for
the sequence classification setup.

<a id="doccls-window-pooling"></a>

### Classifying a long review

Suppose the praise for the screen appears in the final window and
the first window discusses only the battery. Copying the review's
label onto every window teaches the model to predict positive
screen sentiment from `awful battery`, which says nothing about
the screen. Instead, encode each window, combine their
representations, and calculate one loss for the whole review.

Use the two illustrative vectors above. The screen window's logit
is $1$ and the battery window's is $-0.6$. Averaging the vectors
and applying the same linear head also averages the logits:
$(1-0.6)/2=0.2$. Since $\sigma(0.2)\approx0.550$, a threshold
of $0.5$ gives a positive label.

Now keep the same screen window and add two more battery-only
windows with the same vector. The mean logit is
$(1-3\cdot0.6)/4=-0.2$, so the decision flips. Check reviews where
the relevant sentence accounts for little of the text. If other
windows should not change the answer, one option is to teach
the model to select passages about the screen. Adding more
windows by itself does not teach that selection.

<a id="doccls-evaluation"></a>

## Testing on new reviews

Compare the lexicon, unigram TF-IDF, TF-IDF with bigrams, and BERT
on the same documents, with the same screen-sentiment target.
Changing both the split and the model hides
the reason for any difference. If a review appears in training
and is copied or quoted in test data, even a simple model can
carry over a rare labeled phrase. Group duplicates before splitting.
If the goal is future reviews of unseen devices, test a split by
time or device. Vocabulary, model settings, and thresholds must
be selected without the test set.

For a linear model, inspect contributions $w_tx_t$ from
active features. In the [20 Newsgroups example](https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html),
the scikit-learn authors find `caltech` predictive of
`alt.atheism` because it appears in email addresses in quoted
threads. A review template or product ID could play the same
role here. Inspect where a feature comes from before dropping it.
A large coefficient is not proof of causation.

The validation set contains 1,000 reviews, 50 of which are negative
about the screen. Flagging none for manual review gives 95% accuracy
but zero recall on negatives.

Earlier, $y=1$ meant a positive review. To find negatives, compute
$p_-=1-p(y=1\mid x)$ for this binary classifier and compare it with
the threshold. A review with $p(y=1\mid x)=0.354$ gets $p_-=0.646$.
A threshold of $0.5$ flags it; a threshold of $0.8$ does not.

| Result | Threshold 0.5 | Threshold 0.8 |
| --- | ---: | ---: |
| Negative reviews found | 40 | 30 |
| Other reviews flagged | 60 | 10 |
| Negative reviews missed | 10 | 20 |
| Total for manual review | 100 | 40 |
| Precision | 0.40 | 0.75 |
| Recall | 0.80 | 0.60 |

Precision is the fraction of flagged reviews that are actually
negative. At $0.8$, it is $30/40$. Recall is the fraction of all
negative reviews that we found: $30/50$. If the team can inspect
at most 50 reviews, $0.8$ is the only one of these two thresholds
that fits. An intermediate threshold might stay within budget
and find more negatives. The
[scikit-learn guide](https://scikit-learn.org/1.9/modules/classification_threshold.html)
shows how to tune the threshold separately from fitting the model.

<a id="doccls-calibration"></a>

### What a score of 0.8 means

On a separate labeled set, take 100 reviews whose negative-class
scores are near $0.8$. If 60 are negative, the observed frequency
of $0.60$ falls below the scores. For a well-calibrated classifier,
the frequency would be closer to $0.8$ on a large sample. A
[calibration curve](https://scikit-learn.org/1.9/modules/calibration.html#calibration-curves)
plots each group's observed fraction against its mean score.
Report the group size too; a fraction estimated from very few
reviews is noisy.

The ranking can stay fixed while the scores change. Replacing
each score $p_-$ with $p_-^2$ preserves the order and moves the
old threshold of $0.8$ to $0.64$. This flags exactly the same
reviews but changes their scores. Squaring the scores alone
does not establish that the probabilities have improved.

To adjust the probabilities, fit a calibrator on pairs of scores
and gold labels from data that the classifier did not train on.
Choose the threshold for the adjusted scores. Keep the test reviews
out of both decisions. On the test set, report errors separately for reviews with
conflicting screen and battery sentiment, long reviews, and
devices absent from training.

<a id="doccls-nli"></a>

## Textual entailment

Suppose a report says: *The blue laptop was plugged in throughout
the test.* Take that sentence as the premise. Given another
sentence, the hypothesis, classify how it relates to the premise.
This task is called *natural language inference* (NLI), or
recognizing textual entailment.

| Hypothesis | Label and reason |
| --- | --- |
| *A laptop was plugged in during the test.* | Entailment: at least one laptop was plugged in. |
| *The blue laptop was never plugged in during that test.* | Contradiction: “never” is incompatible with “throughout the test.” |
| *The blue laptop’s screen was cracked.* | Neutral: the premise says nothing about cracks. |

Reverse the first pair and the more general statement no longer
specifies the color or how long the laptop was plugged in. The
label belongs to an ordered pair. We take the premise as given:
entailment does not verify the report.

BERT can read both texts as one sequence:
`[CLS] premise [SEP] hypothesis [SEP]`. The original model
uses distinct segment embeddings for the two sentences.
With bidirectional attention, tokens from both can interact
before the classifier reads the state at `[CLS]`. The head
returns three logits and the label supplies the cross-entropy
target. In the [[en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/04 GPT-1 — generative pre-training#Textual entailment|GPT-1 example]],
the classifier instead reads the final state. That position
sees both sentences under a causal mask.

<a id="doccls-nli-diagnostics"></a>

### Does the model use both sentences?

In [SNLI](https://aclanthology.org/D15-1075/), annotators saw
a photo caption but not the photo. Given one caption, they
wrote a hypothesis for each label. [MultiNLI](https://aclanthology.org/N18-1101/)
draws premises from ten genres, five of which occur in training.
The `matched` test uses new examples from familiar genres;
`mismatched` uses genres held out of training.

An annotator might add a purpose clause for a plausible neutral
hypothesis or insert a negation for a contradiction. The
collection procedure leaves clues in the hypotheses. In
Gururangan et al.'s plot, the horizontal axis counts hypothesis
tokens; the vertical axis gives the proportion with that length
within each class. The entailment curve peaks at seven tokens,
while the neutral distribution extends toward longer sentences.
Length alone cannot establish whether a particular hypothesis
follows from its premise.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/nli-2026-11-30/gururangan-snli-length-fig1.png|Hypothesis lengths in SNLI. The solid entailment line peaks at seven tokens. The dotted neutral line has more mass at longer lengths.]]

*Suchin Gururangan et al., [Annotation Artifacts in Natural Language Inference Data](https://aclanthology.org/N18-2017/), [Figure 1](https://aclanthology.org/N18-2017.pdf#page=3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Complete plot extracted from the paper.*

To measure how much these clues help, the authors trained
fastText to predict the label **from the hypothesis alone**.
In [Table 2](https://aclanthology.org/N18-2017.pdf#page=2)
it scored 67.0% on SNLI, 53.9% on MultiNLI matched, and 52.3%
on mismatched. The SNLI majority-class baseline was 34.3%.
Now keep the hypothesis that the laptop was never plugged in
fixed. If the second premise says the laptop was unplugged
throughout the test, the label changes from contradiction to
entailment. A hypothesis-only model receives the same input
both times. Neither *never* nor sentence length helps on
this pair of examples.

A model can read both sentences and still rely on word overlap.
Take *The electrician was thanked by the mechanic*. It entails
*The mechanic thanked the electrician*. The hypothesis
*The electrician thanked the mechanic* uses the same words but
reverses the roles. They could both have thanked each other;
the premise does not establish that they did.

In [HANS](https://aclanthology.org/P19-1334/), McCoy et al.
include such pairs alongside cases in which overlap does point
to the correct label. Two other groups test whether models
assume that any contiguous subsequence is entailed, or make
the narrower assumption for syntactic constituents. In *The
mechanic next to the electrician fell*, the words *the
electrician fell* are adjacent, but it was the mechanic who fell.
And in *If the mechanic called, the electrician answered*,
the call is a complete clause, but it is only the condition;
we do not know whether the mechanic called. HANS has two labels.
The authors first took the highest-scoring label among the three
model outputs, then mapped `neutral` and `contradiction` to
`non-entailment`. For entailment, neutral, and contradiction
scores of 0.40, 0.30, and 0.30, this rule picks `entailment`.
If those scores are probabilities and we add the latter two first,
we get 0.60 for `non-entailment`. The figure uses the first rule.
The authors also tried the second. It made little difference on their
examples because one class almost always got more than 50% probability.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/nli-2026-11-30/mccoy-hans-accuracy-fig1.png|MultiNLI accuracy on the left. On the right, HANS results for three heuristics, split by gold label. Every bar in the bottom row is below the 50% chance line.]]

*R. Thomas McCoy, Ellie Pavlick, and Tal Linzen, [Right for the Wrong Reasons](https://aclanthology.org/P19-1334/), [Figure 1](https://aclanthology.org/P19-1334.pdf#page=5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both panels are preserved.*

On the left all four models score well above chance on MultiNLI.
On the right the same models score high on entailments and far
lower on non-entailments. That is what we would see if they
almost always predicted entailment. On a balanced binary test,
always choosing that label gives 50% overall, 100% on entailments
and 0% otherwise. Breaking the score down by label exposes that
pattern. It shows where the system failed; it does not prove
that BERT implements a literal word-overlap rule.

In the next chapter, one label for the whole text will not be
sufficient. From a message that a shop accepted a laptop for
repair, we will extract its participants and link them to the event.

## Sources

- Samuel R. Bowman et al., [SNLI](https://aclanthology.org/D15-1075/), Section 2; Adina Williams, Nikita Nangia, and Samuel R. Bowman, [MultiNLI](https://aclanthology.org/N18-1101/), Sections 1–2: collecting pairs and splitting by genre.
- Suchin Gururangan et al., [Annotation Artifacts in Natural Language Inference Data](https://aclanthology.org/N18-2017/), Sections 2–4: hypothesis-only classification and collection artifacts.
- R. Thomas McCoy, Ellie Pavlick, and Tal Linzen, [Right for the Wrong Reasons](https://aclanthology.org/P19-1334/), Sections 2–5: testing syntactic heuristics in HANS.

- Dan Jurafsky and James H. Martin, [Speech and Language Processing, Chapter 4](https://web.stanford.edu/~jurafsky/slp3/4.pdf): logistic regression and classification metrics; [Appendix B](https://web.stanford.edu/~jurafsky/slp3/B.pdf): multinomial naive Bayes.
- Dan Jurafsky and James H. Martin, [Speech and Language Processing, Chapter 23](https://web.stanford.edu/~jurafsky/slp3/23.pdf): lexicons for sentiment, emotion, and connotation; C. J. Hutto and Eric Gilbert, [VADER](https://ojs.aaai.org/index.php/ICWSM/article/view/14550): word weights and composition rules.
- scikit-learn, [TF-IDF weighting](https://scikit-learn.org/1.9/modules/feature_extraction.html#tfidf-term-weighting) and [diagnosing a sparse text classifier](https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html).
- scikit-learn, [decision thresholds](https://scikit-learn.org/1.9/modules/classification_threshold.html) and [calibration curves](https://scikit-learn.org/1.9/modules/calibration.html#calibration-curves).
- Armand Joulin et al., [Bag of Tricks for Efficient Text Classification](https://aclanthology.org/E17-2068/), §§2–2.2: averaged vectors, n-grams, and the output matrix.
- Jacob Devlin et al., [BERT](https://aclanthology.org/N19-1423/), §3 and Figure 4b; [D2L, §16.6.1](https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-applications/finetuning-bert.md#L46-L68): one label per input sequence.
- In this textbook: [[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/01 Представление текста числами|word counts and TF-IDF]] and the [[02 Areas/ML & DL/00 Учебник/01 Классическое машинное обучение/02 Линейная регрессия и классификация|derivation of logistic regression]].

**Previous:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03a Распознавание именованных сущностей|Named entity recognition]] ·
**Next:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03c Извлечение информации из документов|Information extraction from documents]].
