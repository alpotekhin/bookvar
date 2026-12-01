---
title: T5 — text-to-text Transformer
type: textbook-chapter
status: canonical
locale: en
translation_status: current
canonical_revision: "8bfe79a80fc89a320888995f30f6f42ea62e5f0cc87f1c1d76d9c9990a66a06b"
translation_reviewed: "2026-12-01"
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer.md"
last_updated: 2026-12-01
primary_sources:
  - https://jmlr.org/papers/v21/20-074.html
  - https://github.com/google-research/text-to-text-transfer-transformer/tree/42909aa15d1fbd16c69333aa474a00ae8ed9fde4
  - https://github.com/huggingface/transformers/tree/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/t5
previous: "[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR]]"
next: "[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод]]"
---

# T5: the text-to-text Transformer

For grammatical acceptability, T5 takes
`cola sentence: The course is jumping well.` and trains on the answer
`not acceptable`. The translation example in the same paper takes
`translate English to German: That is good.` and targets `Das ist gut.`
The decoder draws tokens from the same vocabulary in both cases.
One target spells a class label; the other is a translation.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/architecture-patterns-2026-10-21/t5-figure1.png|Four text input–output pairs: translation, a CoLA label, a similarity score, and a summary]]

*Raffel et al., [Exploring the Limits of Transfer Learning, Figure 1, page 3](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=3).
Original translation, CoLA, STS-B, and summarization examples. English
strings and caption are preserved,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

A [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03 BERT, RoBERTa и DeBERTa|BERT]]
classifier for CoLA can map a sentence representation to two class
scores. T5 spells out those classes as `acceptable` and `not acceptable`.
Changing the task changes how inputs and targets are prepared, not the
size of the vocabulary projection or the loss. As with a
[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR#amr-linearization|linearized AMR graph]],
the output still has a contract: a label must match an allowed string,
and a graph must be recoverable from its serialization.

The data pipeline adds `translate English to German:` before
tokenization. During training, German targets accompany inputs with
that prefix. At inference, the prefix conditions the translation;
it does not switch the model to a different stack. In the
[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/06 GPT-3 — in-context learning|GPT-3]]
experiments, examples in the request could specify a task without
weight updates. Putting a new instruction in the same format as a
T5 training prefix does not establish that the model can follow it.

<a id="architecture-source-and-answer-have-different-roles"></a>

## What the encoder and decoder read

When T5 translates `That is good.`, it already has the complete
English sentence. The encoder reads it and the task prefix together,
so the state for `That` can depend on `good` to its right. Once
the decoder has produced `Das ist`, self-attention reads those two
tokens and cross-attention reads the English states. The output
projection assigns scores to possible next tokens, including `gut`,
without seeing the rest of the German translation.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/architecture-patterns-2026-10-21/t5-figure4.png|The paper compares an encoder–decoder, a causal language model, and a prefix language model]]

*Raffel et al., [Figure 4, page 16](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=16).
Encoder–decoder on the left, ordinary language model in the center,
prefix LM on the right. Lines represent available attention connections,
not weight-update operations. Original figure and caption, CC BY 4.0.*

Let input $x$ contain $S$ tokens. A shared token table maps them to
width-$d$ vectors, and the encoder returns memory
$H^{enc}\in\mathbb R^{B\times S\times d}$. While generating
$y_1,\ldots,y_T$, the decoder uses this memory at each layer:

$$
P_\theta(y\mid x)=\prod_{t=1}^{T}
P_\theta(y_t\mid y_{<t},H^{enc}(x)).
$$

A training pass processes all $T$ answer positions for each of $B$
examples. Decoder self-attention takes queries, keys, and values from
decoder states, giving $T$ rows and $T$ columns per head. In
cross-attention, queries still come from those $T$ positions, but keys
and values come from the $S$ encoder states. With $h$ heads the score
tensors are $[B,h,T,T]$ and $[B,h,T,S]$. Final normalization and the
vocabulary projection produce logits $[B,T,V]$, where $V$ is the
number of rows in the vocabulary matrix.

<a id="input-and-answer-visibility"></a>

### Which tokens each attention operation can read

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/architecture-patterns-2026-10-21/t5-figure3.png|The allowed connections under fully visible, causal, and prefix-visible attention]]

*Raffel et al., [Figure 3, page 15](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=15).
Dark cells allow attention. Rows are numbered bottom to top, which
must be accounted for when reading the causal triangle. Original
figure and caption, CC BY 4.0.*

The encoder uses the left pattern. All connections between real input
tokens are permitted; added padding is excluded separately.
Decoder row $i$ reads positions $0,\ldots,i$ under a causal mask.
In cross-attention, every decoder position may read all nonpadding
encoder positions. Its rectangular mask does not impose $j\le i$:
source and target lengths and positions are independent.

With three source tokens and two answer positions, cross-attention
has two rows and three columns, both rows able to read all three
source tokens. Decoder self-attention's first row reads only the
first decoder input; the second reads the first two. The source may
contain words to the right of a blank. That is permitted reconstruction
context, not future-target leakage.

The prefix LM on Figure 3's right gives a prefix bidirectional
attention within one stack. T5 has a separate encoder stack and
separate cross-attention projections. Their information access is
similar, but changing one mask does not make them the same implementation.

<a id="pre-training-reconstruct-deleted-spans"></a>

## Pre-training on missing spans

The text supplies its own labels in pre-training. From
`Thank you for inviting me to your party last week.` the paper
selects `for`, `inviting`, and `last`. The first two are adjacent.
T5 replaces both with one special token, a *sentinel*, and uses
another sentinel in place of `last`. The decoder must emit the
missing spans in their original order.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/t5-2026-10-22/t5-figure2-spans.png|Sentinels X and Y replace two spans; the target contains the missing spans between X, Y, and Z]]

*Raffel et al., [Figure 2, page 13](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=13).
The encoder sees two gaps; the decoder reconstructs the removed spans.
CC BY 4.0.*

<details>
<summary>Original Figure 2 caption</summary>

> Schematic of the objective we use in our baseline model. In this example, we
> process the sentence “Thank you for inviting me to your party last week.” The
> words “for”, “inviting” and “last” (marked with an ×) are randomly chosen for
> corruption. Each consecutive span of corrupted tokens is replaced by a sentinel
> token (shown as `<X>` and `<Y>`) that is unique over the example. Since “for” and
> “inviting” occur consecutively, they are replaced by a single sentinel `<X>`. The
> output sequence then consists of the dropped-out spans, delimited by the sentinel
> tokens used to replace them in the input plus a final sentinel token `<Z>`.

</details>

The example removes `for inviting` and `last`. Using the released
tokenizer's notation, encoder input is:

~~~text
Thank you <extra_id_0> me to your party <extra_id_1> week.
~~~

The decoder target is:

~~~text
<extra_id_0> for inviting <extra_id_1> last <extra_id_2>
~~~

EOS is appended to both tokenized sequences. With the archived
SentencePiece model and T5Tokenizer's `legacy=True`, exact IDs are:

~~~text
encoder: [1562, 25, 32099, 140, 12, 39, 1088, 32098, 471, 5, 1]
target:  [32099, 21, 14256, 32098, 336, 32097, 1]
~~~

`<extra_id_0>` has ID 32099, `<extra_id_1>` has 32098, and
`<extra_id_99>` has 32000: IDs descend. A sentinel is one special
token despite its long textual spelling. The final `<extra_id_2>`
does not identify a third deleted word here; it closes the target
list before EOS.

<a id="shift-decoder-input-not-the-original-targets"></a>

<a id="t5-shifted-span"></a>

### The decoder input and the first four targets

The encoder input has eleven tokens. The decoder must emit seven:
the table shows the first four, followed by `last`, `<extra_id_2>`,
and EOS. For training, the correct output is fed to the decoder
one position to the right. The first position receives ID 0. This
is the PAD ID, but at decoder position zero it is the start token
and remains available to self-attention.

| Position | Decoder input | Target |
| ---: | --- | --- |
| 0 | PAD | `<extra_id_0>` |
| 1 | `<extra_id_0>` | `for` |
| 2 | `for` | `inviting` |
| 3 | `inviting` | `<extra_id_1>` |

When the model predicts `for` it sees PAD and the first sentinel.
At the next position it reads the true `for` even if its own
prediction would have been wrong. This is *teacher forcing*.
During generation the decoder receives the token it actually chose.

One training pass computes all seven logit rows. The cross-attention
scores have shape `[1,h,7,11]`: each row can read all eleven encoder
positions. The causal mask belongs to a different operation, decoder
self-attention. It hides future answer tokens without hiding `week`,
which is still part of the input.

<a id="independent-baseline-deletions-versus-final-t5s-sampled-spans"></a>

### How the training pipeline selects spans

In the paper's baseline (§3.1.4), each token is independently deleted
with probability 15%, then neighboring deleted tokens are merged.
The resulting number and average length of spans are not fixed in advance.

Final models (§3.3.4, §3.7) specify noisy-token count $m$ and noisy-span
count $s$. For $N\ge2$, noise rate 0.15, and mean length 3,
the standard helper uses

$$
\begin{aligned}
m&=\operatorname{clip}(\operatorname{round}(0.15N),1,N-1),\\
s&=\max(1,\operatorname{round}(m/3)).
\end{aligned}
$$

It partitions $m$ into $s$ positive lengths, independently partitions
$N-m$ clean tokens into $s$ positive lengths, and alternates the parts.
At $N=40$, $m=6$ and $s=2$. Noise lengths $(2,4)$ and clean lengths
$(17,17)$ are possible: 17 clean, 2 noisy, 17 clean, 4 noisy.
Mean noise length is 3 although neither span has length 3.

[Official `random_spans_noise_mask`](https://github.com/google-research/text-to-text-transfer-transformer/blob/42909aa15d1fbd16c69333aa474a00ae8ed9fde4/t5/data/preprocessors.py)
with `random_roll=False` starts clean and ends noisy.
Paired `nonnoise_span_to_unique_sentinel` then yields a target
ending with the last reconstructed span and EOS; there may be no
separate closing sentinel afterward. Figure 2 ends with clean text
and therefore includes an extra sentinel. Reproducing preprocessing
requires checking the mask, transformation, and EOS addition together,
not insisting that every example literally end in `<extra_id_2>`.

<a id="why-the-decoder-gets-a-short-target"></a>

#### Input and target lengths after corruption

For $N$ original tokens, $m$ deletions, and $s$ noisy spans,
source length before EOS is usually $N-m+s$. If the mask starts clean
and ends noisy, target length is $m+s$. At $N=40$, lengths are 36
and 8 before EOS rather than regenerating all 40. This reduces
decoder positions, FFN work, and attention matrices.

The standard length helper selects 568 original tokens to obtain
encoder input length 512 including EOS. It deletes 85 tokens in
28 spans; target length including EOS is 114. Thus “source length
512” and “512 original tokens before corruption” may refer to
different pipeline stages.

<a id="a-teaching-training-step-from-batch-to-weight-update"></a>

### The loss for a batch of two examples

The first toy pair has seven target tokens. For the second, remove
`9` from `[3,9,4]`: the encoder input is `[3,14,4,1]` and the
targets are `[14,9,13,1]`. Pad the second input to seven positions
with zeroes. Mark the three extra target positions `-100`. That
value is outside the vocabulary and is ignored by cross-entropy.

The shift gives decoder inputs `[0,14,9,13,1,0,0]`. The first
four positions contribute a loss, including the EOS target at
position 3. That same EOS appears at input position 4, but it lies
beyond the causal mask of every supervised position. In this batch
`labels.ne(-100)` keeps the starting zero and masks the tail after
the last target. The mask `decoder_input_ids != 0` would incorrectly
hide the start token.

There are eleven targets in the batch, so the loss is averaged
over eleven tokens, not `2 × 7`. With sixteen vocabulary entries
in the toy model, the logits have shape `[2,7,16]`. One SGD update
on this batch moves the loss from $3.228539$ to $2.934116$.
This checks the calculation from random weights, without loading
or evaluating a released T5 model.

<details id="t5-preprocessing-code">
<summary>Code that prepares the encoder input and targets</summary>

<a id="converting-a-mask-into-two-sequences"></a>

First check the transformation on short toy IDs. Let original tokens
be `[2,3,4,5,6,7,8]`, deleting `3,4` and `7`.
Reserve 14, 13, and 12 for sentinels, and 1 for EOS.

~~~python
def replace_runs(tokens, replace_mask, first_sentinel=14):
    result = []
    sentinel = first_sentinel
    for i, (token, replace) in enumerate(zip(tokens, replace_mask)):
        if replace:
            if i == 0 or not replace_mask[i - 1]:
                result.append(sentinel)
                sentinel -= 1
        else:
            result.append(token)
    return result

tokens = [2, 3, 4, 5, 6, 7, 8]
noise = [False, True, True, False, False, True, False]
source = replace_runs(tokens, noise) + [1]
target = replace_runs(tokens, [not x for x in noise]) + [1]
print(source)  # [2, 14, 5, 6, 13, 8, 1]
print(target)  # [14, 3, 4, 13, 7, 12, 1]
~~~

Source replaces deleted runs; target replaces retained runs.
The target therefore contains the missing text, while the clean
suffix becomes a closing sentinel. Reconstruction is straightforward:
between 14 and 13 lies the first gap's text; between 13 and 12 lies
the second's. Replacing source sentinels with those spans recovers
the original sequence.

This is a teaching transformation for a specified mask. It neither
samples the mask nor reproduces the official TensorFlow processor's
random seeds. The manually chosen example also does not demonstrate
15% noise or a mean span length of 3.

</details>

<details id="t5-training-code">
<summary>Code for one training update</summary>

The toy model has two layers per stack. The configuration sets the vocabulary and start ID; the masks keep exactly eleven target positions in the loss.

~~~python
import torch
import torch.nn.functional as F
from transformers import T5Config, T5ForConditionalGeneration

torch.manual_seed(7)
config = T5Config(
    vocab_size=16, d_model=8, d_kv=4, d_ff=16,
    num_layers=2, num_decoder_layers=2, num_heads=2,
    dropout_rate=0., pad_token_id=0, eos_token_id=1,
    decoder_start_token_id=0, feed_forward_proj="relu",
)
model = T5ForConditionalGeneration(config)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
inputs = torch.tensor([[2, 14, 5, 6, 13, 8, 1],
                       [3, 14, 4, 1, 0, 0, 0]])
labels = torch.tensor([[14, 3, 4, 13, 7, 12, 1],
                       [14, 9, 13, 1, -100, -100, -100]])
source_mask = inputs.ne(0).long()
decoder_mask = labels.ne(-100).long()
decoder_ids = model._shift_right(labels)
print(decoder_ids.tolist())
# [[0, 14, 3, 4, 13, 7, 12], [0, 14, 9, 13, 1, 0, 0]]

def forward():
    return model(
        input_ids=inputs, attention_mask=source_mask,
        decoder_input_ids=decoder_ids, decoder_attention_mask=decoder_mask,
        labels=labels, use_cache=False,
    )

out = forward()
manual_loss = F.cross_entropy(
    out.logits.reshape(-1, 16), labels.reshape(-1), ignore_index=-100)
torch.testing.assert_close(out.loss, manual_loss)
assert model.shared.weight.data_ptr() == model.lm_head.weight.data_ptr()
before = model.shared.weight.detach().clone()
optimizer.zero_grad()
out.loss.backward()
optimizer.step()
with torch.no_grad():
    after_loss = forward().loss
print(tuple(out.logits.shape), int(labels.ne(-100).sum()))
print(float(out.loss.detach()), float(after_loss))
assert not torch.equal(before, model.shared.weight)
~~~

`_shift_right` is shown as a detail of this pinned implementation,
not a universal public API across versions. Supplying only `labels`
would let this implementation prepare the shift itself. It is made
explicit here to check input and mask.

</details>

<a id="how-a-t5-block-differs-from-the-original-transformer"></a>

## Normalization and projections in a T5 block

An encoder block applies self-attention followed by an FFN;
a decoder block inserts cross-attention between them. Each sublayer
receives normalized input, then adds its output to the unnormalized
residual path. Without dropout, an encoder block is

$$
\begin{aligned}
u&=x+\operatorname{SelfAttn}(R(x)),\\
z&=u+\operatorname{FFN}(R(u)).
\end{aligned}
$$

Here $R$ normalizes without mean subtraction or an added bias:

$$
R(x)_i=\gamma_i\frac{x_i}
{\sqrt{\frac1d\sum_{j=1}^{d}x_j^2+\epsilon}}.
$$

For $x=(1,2)$, unit $\gamma$, and negligible $\epsilon$, the output
is approximately $(0.6325,1.2649)$. Its mean is not zero.
Ordinary LayerNorm first subtracts 1.5 and gives approximately
$(-1,1)$. Substituting it would change T5's function even if layer
placement stayed the same.

Original T5's FFN is $\operatorname{ReLU}(xW_i)W_o$.
In the pinned implementation, attention and FFN projections have no
bias. Each stack also ends with normalization. Encoder token embeddings,
decoder token embeddings, and vocabulary output weights are tied.
This shares one table; ordinary T5's encoder and decoder blocks have
separate parameters. Sharing whole-stack parameters is a separate ablation.

Before tied vocabulary output, states are multiplied by $d^{-1/2}$.
The pinned attention implementation computes $QK^\top$, then adds
bias and mask; it has no extra division by $\sqrt{d_{kv}}$.
Projection scaling is accounted for in initialization. Mechanically
importing another implementation's scale factor would change logits
([`modeling_t5.py`](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/t5/modeling_t5.py);
general architecture: paper §2.1).

<a id="relative-positions-change-scores-not-token-vectors"></a>

### Relative-position bias in attention

T5 does not add absolute position vectors to embeddings. For each
query/key pair, it computes offset $r=j-i$ and bucket $b(r)$.
Each head learns a table of scalar biases:

$$
s_{ij}^{(a)}=q_i^{(a)}k_j^{(a)\top}+
\beta_{a,b(j-i)}+M_{ij}.
$$

$M$ forbids unavailable connections; $\beta$ changes preferences
among allowed ones. If two content scores are zero and biases are
0 and $\ln3$, softmax gives weights $0.25$ and $0.75$.
Positions can affect attention before content scores differ.

The encoder uses 32 buckets split by direction. Within a direction,
distances 0–7 are exact; farther distances enter logarithmically
widening intervals. Positive $j-i$ gives:

| Offset $j-i$ | Encoder bucket |
|---:|---:|
| 0 | 0 |
| 1 | 17 |
| 2 | 18 |
| 8 | 24 |
| 16 | 26 |
| 64 | 30 |
| 128 | 31 |

For $j-i=-2$ the bucket is 2, and for $j-i=2$ it is 18.
These two keys can receive different weights even when their content
scores match. The decoder has only the
past-facing direction, so its 32 buckets are not halved and exact
distances cover 0–15. A causal mask blocks future positions;
bucket assignment itself does not replace that mask.

All distances of 128 or more use the boundary bucket for their
direction; rounding may place some shorter distances there too.
This is not a 128-token attention window. An encoder position can
still read the whole source; several distant positions simply get
the same relative bias. A stack shares its bias table across its
layers, but encoder and decoder have separate tables. Cross-attention
in the pinned implementation adds no such learned bias.

<details id="t5-configuration">
<summary>Head dimensions and parameter counts</summary>

<a id="head-width-need-not-be-model-width-divided-by-head-count"></a>

For T5-Base, $d=768$, $h=12$, and $d_{kv}=64$, so combined head width
$a=h d_{kv}=768$. But T5-3B uses $d=1024$, $h=32$, and $d_{kv}=128$,
giving $a=4096$. At 11B, 128 heads give $a=16384$.
$W_Q,W_K,W_V$ project width $d$ into $a$; output projection returns
$a$ to $d$. Block counts below are for each of the two stacks.

| Model | Blocks | $d$ | FFN |
|---|---:|---:|---:|
| Small | 6 | 512 | 2048 |
| Base | 12 | 768 | 3072 |
| Large | 24 | 1024 | 4096 |
| 3B | 24 | 1024 | 16384 |
| 11B | 24 | 1024 | 65536 |

These configurations are described in
[§3.7](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=36)
and fixed in official gin files. A Base encoder block contains
$4da+2df+2d$ parameters; a decoder block contains $8da+2df+3d$.
Here $f$ is FFN width and the last term counts normalization scales.
The shared token table adds $Vd$, final normalizations $2d$, and
two bias tables $64h$. With $V=32128$, total parameters are
222,903,552. “220M” is a rounded name.

SentencePiece has 32,000 entries; with 100 sentinels, the tokenizer
exposes 32,100 IDs. The configuration pads table rows to 32,128.
This distinguishes tokenizer size from matrix size; the extra 28
are not ordinary subwords. The tokenizer is trained on English,
German, French, and Romanian at ratio 10:1:1:1, while the model's
main C4 pre-training corpus remains English.

</details>


<span id="перенос-задача-становится-данными-а-не-новой-головой"></span>

<a id="fine-tuning-task-mixtures-and-answer-evaluation"></a>

## Fine-tuning on labels and answers

Return to `cola sentence:`. During pre-training the decoder restored
missing spans; now its target comes from a labeled example. For
`The course is jumping well.` it is `not`, `acceptable`, EOS.
For SQuAD it reads a question and paragraph through the encoder and
generates the answer. BERT scored candidate start and end positions
in the same passage; T5 trains on the shifted answer tokens instead.

The released tokenizer encodes `not acceptable` as `[59, 9961, 1]`,
where 1 is `</s>`. Training feeds the decoder `[0, 59, 9961]`.
ID 0, ordinarily PAD, serves as a start token here.

| Position | Input | Target |
|---|---|---|
| 0 | PAD, 0 | not, 59 |
| 1 | not, 59 | acceptable, 9961 |
| 2 | acceptable, 9961 | EOS, 1 |

At position 1, the model knows `not` but has not seen `acceptable`.
All three positions are computed in parallel; causal masking preserves
the same conditioning as sequential generation. Decoder input is
shifted, while cross-entropy compares logits at $t$ with the original
target at the same $t$.

If conditional probabilities of the three correct tokens are $0.4$,
$0.5$, and $0.8$, the full-string probability is $0.16$.
Total negative log-likelihood is $-\ln0.16\approx1.8326$, or $0.6109$
averaged over three tokens. These are illustrative values, not T5
measurements. The EOS target teaches stopping after the label.

<a id="t5-label-sequence"></a>

### Comparing two allowed labels

Suppose the first token probabilities are 0.55 for `acceptable`
and 0.4 for `not`, as above. Greedy decoding starts with
`acceptable`. But that is only a prefix. If the probability of EOS
after `acceptable` is 0.25, the probability of that complete answer
is $0.55\cdot0.25=0.1375$. The complete answer `not acceptable`
has probability $0.16$, even though its first token was less likely.
We include EOS in the product; otherwise we would score a prefix,
not an answer that ends there.

When only two answers are allowed, we can score each directly
under $P_\theta(y\mid x)$ instead of generating freely. The two
target sequences are `[9961, 1]` and `[59, 9961, 1]`. The starting
PAD is still an input, not a factor in either probability. This is
a different way to choose a class, not the paper's CoLA protocol.
The authors decode text first, then check whether it matches an
allowed label. For open-ended translation, we cannot enumerate
all possible outputs.

### Numeric and textual answers

Figure 1 also shows an STS-B score written as text. The preprocessor
rounds scores to increments of 0.2, so 2.57 becomes `2.6` and
nearby numeric scores can share a target string.

At evaluation, a CoLA prediction must map to an allowed label.
`unacceptable` in place of `not acceptable` does not count even
though the meaning is similar. SQuAD uses exact match and token F1,
summarization uses ROUGE, and translation uses BLEU.

One encoder–decoder can train on mixed records. But sampling all
datasets proportional to size would nearly displace small supervised
tasks with enormous C4. Section 3.5.2 introduces an artificial
dataset-size cap $K$:

$$
\begin{aligned}
p_i&=\frac{\min(n_i,K)}{\sum_j\min(n_j,K)},\\
p_i^{(T)}&=\frac{p_i^{1/T}}{\sum_jp_j^{1/T}}.
\end{aligned}
$$

For toy datasets of 100 million, 1 million, and 10,000 examples,
ordinary mixing gives approximately 99.00%, 0.99%, and 0.01%.
Capping at $K=1$ million gives 49.75%, 49.75%, and 0.50%.
Applying $T=2$ afterward gives 47.62%, 47.62%, and 4.76%.
The small dataset appears more often, but its examples repeat more.
This illustrates the formula, not final T5 mixture weights.
The temperature-mixing experiment uses $K=2^{21}$.

Training on a mixture throughout differs from using it only for
pre-training. In Table 12, mixture-only training scores 67.30 on
SuperGLUE. Starting with the same mixture and then fine-tuning each
task separately gives 71.03. Unsupervised pre-training followed by
fine-tuning gives 71.36. All three keep the text-to-text interface;
what changes is when the model sees each dataset.

Final models choose the unlabeled task's effective size separately:
710,000 for Small through 133 million for 11B, with 2.62 million
for Base. En–Fr and En–De effective pre-training sizes are capped at
one million examples. These choices and separate fine-tuning are part
of Section 3.7's result. “Multi-task” does not mean that every table
entry comes from one checkpoint without additional training.

<details id="t5-finetuning-variants">
<summary>Adapters and gradual unfreezing</summary>

<a id="full-updates-adapters-and-gradual-unfreezing"></a>

Section 3.5.1 compares fine-tuning strategies. The ordinary approach
updates every parameter. Adapters insert extra dense–ReLU–dense blocks
after existing FFNs; adapters and normalization parameters change,
while main weights stay fixed. A narrow intermediate representation
reduces trainable parameter count.

At model width 768 and adapter width 32, its two matrices contain
$2\cdot768\cdot32=49152$ weights excluding biases. Width 512 raises
this to 786,432. Small adapters perform worse on high-resource tasks
in the experiment; fewer trainable parameters do not automatically
preserve quality.

Gradual unfreezing starts with upper blocks of both stacks, adding
another encoder and decoder layer approximately every $2^{18}/12$
steps. Shared embeddings update throughout. In this comparison,
gradual unfreezing slightly trails full fine-tuning while reducing
some computation. That concerns a particular schedule and datasets,
not a prohibition on frozen layers in other regimes.

</details>

## Objectives, data, and scale

<span id="почему-авторы-выбрали-именно-эту-цель"></span>

<a id="how-pre-training-objectives-were-compared"></a>

### Choosing an objective for missing text

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/t5-2026-10-22/t5-figure5-objectives.png|The experiments compare objectives, span deletion, noise rates, and span lengths in that order]]

*Raffel et al., [Figure 5, page 24](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=24).
Objective experiments proceed through general formulation, corruption
method, noise rate, and span length. CC BY 4.0.*

<details>
<summary>Original Figure 5 caption</summary>

> A flow chart of our exploration of unsupervised objectives. We first consider a
> few disparate approaches in Section 3.3.1 and find that a BERT-style denoising
> objective performs best. Then, we consider various methods for simplifying the
> BERT objective so that it produces shorter target sequences in Section 3.3.2.
> Given that replacing dropped-out spans with sentinel tokens performs well and
> results in short target sequences, in Section 3.3.3 we experiment with different
> corruption rates. Finally, we evaluate an objective that intentionally corrupts
> contiguous spans of tokens in Section 3.3.4.

</details>

The paper first compares suffix prediction, BERT-style corruption,
and reconstruction of shuffled text. In the encoder–decoder
BERT-style task, the decoder reconstructs the whole original text.
This is not original BERT's loss at selected encoder positions.
Deshuffling performs substantially worse in this comparison.

Next, the authors drop from the target any words left in the input.
The party example no longer asks the decoder to repeat `Thank you`
and `week.` With no sentinels, the target could be shorter still:
`for inviting last`. It would no longer say which tokens belong to
each of the two gaps. In Table 5, span replacement scores 71.36 on
SuperGLUE and deletion without markers scores 68.67; on GLUE their
order is reversed. The table compares whole input–target recipes,
not just whether the target contains markers.

Mean span length 3 gives SuperGLUE 72.53 and SQuAD EM 81.84, versus
71.36 and 80.88 for independent-deletion baseline (Table 7).
Translation does not improve in every direction. Choosing spans
around length 3 therefore balances transfer and short sequences,
rather than proving optimality across every dataset and scale.

The architectural comparison has a separate limitation (§3.2.2):
the $L$ encoder layers process the input and the $L$ decoder layers
process the answer. An $L$-layer causal LM applies its one stack to
both, concatenated. That gives comparable compute per pair but
different parameter counts under the paper's rough estimate, which
sets aside extra cross-attention and quadratic terms. Tying the
two stacks reduces parameters without reducing executed layers.
In [Table 2](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=20),
the tied encoder–decoder and prefix LM have matching parameter and
compute estimates. With the same denoising objective they score
70.73 and 68.11 on SuperGLUE. This compares those configurations,
not single-stack and two-stack models in general.

<span id="c4-масштаб-начинается-с-отбора-данных"></span>

<a id="c4-and-the-training-regime"></a>

### Filtering and repeating C4 data

C4 starts from the April 2019 Common Crawl snapshot. Filters retain
English with langdetect confidence at least 0.99, lines of at least
three words with terminal punctuation, and pages with at least five
sentences. Pages containing `lorem ipsum`, a curly bracket, or a
word from a selected prohibited-word list are removed; lines containing
`Javascript` are also removed. Duplicate three-sentence spans are
kept once ([§2.2](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=6)).

These mechanical rules do not verify truth. A curly bracket, for
example, can eliminate a useful explanation containing a short code
sample. Word-list filtering ignores the context of word use.
“Clean” means the result of chosen heuristics, not error-free or
neutral documents.

In Table 8, ordinary C4 occupies 745 GB; a version without these
heuristics occupies 6.1 TB while retaining language filtering.
Switching the baseline to this larger uncleaned dataset reduces
SuperGLUE from 71.36 to 68.04. Wikipedia plus Toronto Books Corpus gives 73.24.
Almost all of its gain over 71.36 comes from MultiRC, where exact
match rises from 25.78 to 50.93. The authors point to the fiction in
MultiRC and in Toronto Books Corpus as a plausible reason. The
result does not establish that book data transfers better to tasks
in other genres.

<a id="the-controlled-baseline-and-final-series"></a>

#### Training budgets for the baseline and final models

The baseline trains for $2^{19}=524288$ steps with 128 length-512
sequences per batch: roughly $2^{35}=34.36$ billion token positions.
It uses AdaFactor and dropout 0.1. Its learning-rate schedule is
$1/\sqrt{\max(n,10000)}$: constant 0.01 initially, followed by
inverse-square-root decay after 10,000 steps. This is not linear
warmup to 0.01.

Baseline fine-tuning runs $2^{18}=262144$ steps at constant rate 0.001.
Checkpoints are saved every 5000 steps and selected by validation.
At this stage, GLUE and SuperGLUE are each treated as mixtures of
their constituent tasks.

Final models pretrain for one million steps with batches of $2^{11}$
length-512 sequences, approximately 1.05 trillion token positions.
The final variant replaces independent deletions with span corruption,
mixes labeled and unlabeled tasks, then undergoes separate fine-tuning.
For individual GLUE/SuperGLUE tasks, the batch falls to eight sequences
and checkpoints are saved every 1000 steps to better capture the
state before overfitting.

A large C4 supports this data stream without hundreds of repeats
of a small corpus. In Table 9, keeping total training at $2^{35}$
tokens while using only the first $2^{23}$ token positions in the
corpus means 4096 passes over that subset. Training loss falls,
but SuperGLUE drops to 59.29 from the full corpus's 71.36.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/t5-2026-10-22/t5-figure6-repeated-data.png|Training loss on full C4 and on smaller corpora containing 2^29 to 2^23 tokens]]

*Raffel et al., [Figure 6, page 29](https://jmlr.org/papers/volume21/20-074/20-074.pdf#page=29).
Pre-training losses on full and artificially reduced C4 corpora.
Legend sizes are in tokens; the horizontal axis is thousands of steps.
Original plot and full English caption, CC BY 4.0.*

Every curve has the same total training budget, but smaller corpora
repeat more often. The $2^{23}$ curve falls lowest: the model predicts
hidden spans better in texts seen repeatedly. The plot shows training
loss only; Table 9 reports scores on the downstream tasks. Low loss
on the repeated subset and poorer transfer are consistent with
corpus memorization. After 64 repeats, however, SuperGLUE edges up to
72.03 while GLUE falls from 83.28 to 82.87. The runs with thousands
of repeats do not establish that every repeat is harmful.

<span id="как-читать-ключевые-эксперименты"></span>

<a id="scaling-and-results"></a>

### What changes with more training compute

Section 3.6 compares ways to spend about four times the baseline
compute. Where the number of steps increases, both pre-training
and fine-tuning run longer. The scores below are on validation sets:

| Method | GLUE | SuperGLUE |
|---|---:|---:|
| baseline | 83.28 | 71.36 |
| same model, four times as many steps | 85.33 | 74.72 |
| same model, four times the batch size | 84.60 | 74.64 |
| twice as large, twice as many steps | 86.18 | 77.18 |
| four times as large, original step count | 85.91 | 78.04 |
| ensemble of four complete runs | 84.77 | 71.74 |

Increasing batch size alone also helps but is not equivalent to more
updates. Ensembling improves some generative tasks more than other
uses of compute, but yields little SuperGLUE gain here. Larger models
also raise later fine-tuning and inference cost; extra pre-training
of a smaller model does not enlarge it in deployment.

Final Table 14 gives T5-11B GLUE 90.3 and SuperGLUE 88.9 on test
servers, SQuAD EM 91.26 on validation, and CNN/Daily Mail ROUGE-2
21.55 on test. Translation uses separate WMT test sets and does not
exceed the listed best specialized systems. Their training data
differ, including use of back-translation, so this is not a clean
architecture ablation.

Table 15 separately compares baseline, baseline trained on a trillion
tokens, and T5-Base on validation. SuperGLUE scores are 71.36, 73.90,
and 75.64. Longer baseline training alone therefore does not reproduce
all T5-Base changes. Nor do these differences isolate each setting's
individual contribution: several changes enter the final recipe.

SuperGLUE 88.9 beside human baseline 89.8 does not mean an 88.9%
probability of understanding arbitrary text. It aggregates particular
tasks. For example, T5-11B has COPA 94.8 and WSC 93.8 versus the
reported human 100%. ROUGE likewise checks reference overlap,
not factual support for every summary sentence.

<a id="inference-cost-and-practical-trade-offs"></a>

## Generation and cache reuse

At inference, the encoder processes the source once. Each decoder
layer separately projects encoder memory into cross-attention keys
and values and retains them. Each new token then uses those cross-KV
and extends its own self-KV cache.

### What can be reused across requests?

For unchanged source, encoder memory and each decoder layer's cross-KV
may be reused. A new answer to the same document starts a fresh self-KV
cache because that cache records the previous answer's history.
Weights do not change. Model, positions, and source masks must match;
equal length or a few matching initial tokens is insufficient.

Suppose source changes from `[a,b,c]` to `[a,b,d]`. In a causal GPT,
the first two states do not depend on the third, so their KV may
be retained under otherwise equal conditions. In T5's bidirectional
encoder, early positions also read the last token. Replacing `c`
with `d` can change all completed encoder memory, including states
of `a` and `b`. A shared text prefix therefore does not authorize
reuse of its completed encoder states or cross-KV.

Changing the source also requires clearing decoder self-KV.
Upper-layer decoder states were already computed using cross-attention
to the old source. Replacing only cross-KV does not remove that dependency.

Transformers 4.57.6 does not automatically enforce this requirement
on every call. Once cross-cache is filled,
`EncoderDecoderCache.is_updated` permits retained keys and values
without reprojecting `encoder_hidden_states`. Supplying new encoder
memory with an old cache can therefore make the decoder continue
answering from the old source. New source requires a fresh decoder
cache, not merely new `encoder_outputs`
([pinned T5Attention.forward branch](https://github.com/huggingface/transformers/blob/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/t5/modeling_t5.py#L496)).

<a id="memory-and-computation"></a>

### Memory for keys and values

For Base, $S=512$, $T=128$ already processed decoder positions, and
FP16, self-KV requires
$2\cdot12\cdot128\cdot768\cdot2=4718592$ bytes, or 4.5 MiB.
Cross-KV requires
$2\cdot12\cdot512\cdot768\cdot2=18874368$ bytes, or 18 MiB.
Encoder memory adds 0.75 MiB. These exclude weights and temporary
tensors and are not measured peak serving memory.

Training includes quadratic terms in $S$ for encoder self-attention
and in $T$ for decoder self-attention, plus an $ST$ cross-attention
term. A short target reduces the last two, not the cost of encoding
a long document. For 3B and 11B, KV calculations use $h d_{kv}$,
not automatically $d_{model}$.

The final WMT translation and CNN/Daily Mail summarization experiments
use beam width 4 and length penalty 0.6. The earlier experiments use
greedy decoding. Beams retain
different continuations and add decoder work. Shared source permits
reuse of encoder computation and cross-KV; actual memory duplication
depends on implementation.

For closed classification, an encoder-only linear head may be cheaper
than sequential label generation. For translation and summaries,
encoder–decoder separates known input from generated text. Selection
requires source and answer lengths, latency constraints, and quality
on relevant data; parameter count alone does not settle it.

<a id="limitations-and-legacy"></a>

## T5.1.1 and related models

[Official T5.1.1 documentation](https://github.com/google-research/text-to-text-transfer-transformer/blob/42909aa15d1fbd16c69333aa474a00ae8ed9fde4/released_checkpoints.md)
lists GEGLU instead of ReLU, disabled pre-training dropout, C4-only
training without a downstream mixture, and untied embedding/output
matrices. Dropout is recommended again for fine-tuning. XL/XXL also
have different shapes from original 3B/11B. Such a checkpoint cannot
silently substitute for the original recipe in a reproduction.

mT5, ByT5, and FLAN-T5 are covered separately in the
[[02 Areas/ML & DL/02 Атлас моделей/Семейства/T5|T5 atlas]]:
they change language data, input representation, or post-training.
Task prefixes, supervised-task mixture training, and generalization
to unseen instructions must be evaluated as distinct properties.

In `That is good.` → `Das ist gut.`, the encoder reads the whole
English sentence first. That sets the condition for generation but
does not determine how to search for a German answer: several tokens
can plausibly follow `Das`. The next chapter on
[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод|machine translation]]
examines how to choose among continuations and evaluate the result.

## Sources and further reading

- [Raffel et al., Exploring the Limits of Transfer Learning](https://jmlr.org/papers/v21/20-074.html): §2 architecture, C4, formats; §§3.1–3.7 baseline, objectives, data, transfer, final experiments. Figures 1–6 are reused under CC BY 4.0.
- [Official T5 repository, pinned revision](https://github.com/google-research/text-to-text-transfer-transformer/tree/42909aa15d1fbd16c69333aa474a00ae8ed9fde4): preprocessors, postprocessors, model configurations, and checkpoint descriptions.
- [Transformers T5, pinned implementation](https://github.com/huggingface/transformers/tree/753d61104116eefc8ffc977327b441ee0c8d599f/src/transformers/models/t5): norms, relative buckets, decoder shift, weight tying, and loss. The CPU example uses this implementation.
- [Stanford CS224N 2023, Lecture 9, slides 36–38](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1234/slides/cs224n-2023-lecture9-pretraining.pdf#page=36): from continuation to encoder–decoder infilling.
- [[02 Areas/ML & DL/01 Справочник/Attention/Self-Attention|Self-attention reference]].
- [[02 Areas/ML & DL/02 Атлас моделей/Семейства/T5|T5 family]].
- [[02 Areas/ML & DL/Papers/T5|Detailed paper and comparison-protocol note]].

**Previous:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/03f Семантический разбор и AMR|Semantic parsing and AMR]].
**Next:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/08 Машинный перевод|Machine translation]].
