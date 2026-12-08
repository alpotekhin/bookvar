"""Execute all SFT chapter examples with a tiny real HF Llama, CPU only.

uv run --offline --with torch==2.14.1 --with numpy==2.3.5 \
  --with transformers==4.57.1 python publishing/tools/check_sft_examples.py
No pretrained weights or network requests are required.
"""
from __future__ import annotations

from collections import Counter
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import re

import torch
import transformers
from tokenizers import Tokenizer, models, pre_tokenizers

ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT / "00 Учебник/12 Post-training и Alignment/01 SFT и instruction data.md"


def check_template_masks(ids, assistant_mask):
    # The chapter's artificial vocabulary: no checkpoint or network request.
    names = [f"unused_{i}" for i in range(128)]
    for token, index in {"<unk>": 0, "точный": 25, "TCP": 41, "порядок": 51,
                         "надёжен": 72, "сохранён": 88, "<system>": 101,
                         "<user>": 102, "<assistant>": 103, "<end>": 104}.items():
        names[index] = token
    backend = Tokenizer(models.WordLevel(dict(zip(names, range(128))), unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", eos_token="<end>", pad_token="<end>"
    )
    messages = [
        {"role": "system", "content": "точный"},
        {"role": "user", "content": "TCP"},
        {"role": "assistant", "content": "TCP надёжен порядок сохранён"},
    ]
    start = (
        '{% for m in messages %}{{ "<" + m["role"] + "> " }}'
        '{% if m["role"] == "assistant" %}'
    )
    end = '{% else %}{{ m["content"] }}{% endif %}{{ " " }}{% endfor %}'
    reply = '{% generation %}{{ m["content"] + " <end>" }}{% endgeneration %}'
    kwargs = dict(tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                  add_generation_prompt=False)
    full = tok.apply_chat_template(messages, chat_template=start + reply + end, **kwargs)
    assert full["input_ids"] == ids[0].tolist()
    assert full["assistant_masks"] == assistant_mask[0].tolist()
    without_target = '{% generation %}{{ m["content"] }}{% endgeneration %}{{ " <end>" }}'
    negative = tok.apply_chat_template(messages, chat_template=start + without_target + end, **kwargs)
    assert negative["input_ids"] == full["input_ids"]
    assert negative["assistant_masks"] == full["assistant_masks"][:-1] + [0]
    assert sum(negative["assistant_masks"][1:]) == 4
    tok.truncation_side = "right"
    for limit, count in [(9, 4), (5, 0)]:
        shortened = tok.apply_chat_template(
            messages, chat_template=start + reply + end,
            truncation=True, max_length=limit, **kwargs,
        )
        assert shortened["input_ids"] == full["input_ids"][:limit]
        assert shortened["assistant_masks"] == full["assistant_masks"][:limit]
        assert 104 not in shortened["input_ids"]
        assert sum(shortened["assistant_masks"][1:]) == count


def main():
    text = CHAPTER.read_text()
    blocks = re.findall(r"^\x60{3}python\n(.*?)^\x60{3}\s*$", text, re.M | re.S)
    assert len(blocks) == 3, "execute every published Python fence"
    ns = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for index, code in enumerate(blocks):
            exec(compile(code, f"{CHAPTER}:python-{index+1}", "exec"), ns)
    assert output.getvalue().strip() == "loss=4.840772, padded=4.840772", output.getvalue()

    model, ids, am, attn = [ns[k] for k in ("model", "input_ids", "assistant_mask", "attention_mask")]
    check_template_masks(ids, am)
    loss_fn = ns["assistant_only_loss"]
    assert sum(p.numel() for p in model.parameters()) == 6704
    assert ns["optimizer"].state, "the published optimizer step must have executed"
    assert all(state["step"].item() == 1 for state in ns["optimizer"].state.values())
    target_ids = ids[:, 1:][am[:, 1:].bool() & attn[:, 1:].bool()]
    assert target_ids.tolist() == [41, 72, 51, 88, 104]
    assert torch.where(am[:, 1:].bool() & attn[:, 1:].bool())[1].tolist() == [4, 5, 6, 7, 8]
    built_in_targets = ns["labels"]
    wrong_labels = torch.nn.functional.pad(built_in_targets[:, 1:], (0, 1), value=-100)
    with torch.no_grad():
        logits = model(ids, attention_mask=attn).logits
        double_shift = model(ids, attention_mask=attn, labels=wrong_labels).loss
        manual_wrong = torch.nn.functional.cross_entropy(
            logits[0, 3:8].float(), target_ids
        )
    assert wrong_labels[0, 5].item() == 72  # logit 4 predicts this target after the internal shift
    torch.testing.assert_close(double_shift, manual_wrong)
    assert (ns["padded_assistant"][:, 1:].bool() &
            ns["padded_attention"][:, 1:].bool()).sum().item() == 5

    try:
        loss_fn(model, ids, torch.zeros_like(am), attn)
    except ValueError as error:
        assert "нет целевых токенов" in str(error)
    else:
        raise AssertionError("empty response must fail before backward")

    # Capture per-position embedding ACTIVATIONS, not tied vocabulary weights.
    saved = {}
    def embeddings_hook(module, args, out):
        out.retain_grad()
        saved["embeddings"] = out

    def logits_hook(module, args, out):
        out.logits.retain_grad()
        saved["logits"] = out.logits

    first = model.get_input_embeddings().register_forward_hook(embeddings_hook)
    second = model.register_forward_hook(logits_hook)
    model.zero_grad(set_to_none=True)
    loss_fn(model, ids, am, attn).backward()
    first.remove()
    second.remove()
    gradient = saved["logits"].grad
    assert gradient[:, :4].abs().max().item() == 0
    assert gradient[:, 4:9].abs().sum().item() > 0
    assert gradient[:, 9:].abs().max().item() == 0
    prompt_gradient = saved["embeddings"].grad[:, :5].norm().item()
    assert prompt_gradient > 0

    with torch.no_grad():
        current = loss_fn(model, ids, am, attn)
        without_eos = am.clone()
        without_eos[ids == 104] = 0
        assert without_eos.sum().item() == 4
        assert not torch.isclose(current, loss_fn(model, ids, without_eos, attn), atol=1e-7)
        all_tokens = loss_fn(model, ids, torch.ones_like(am), attn)
        assert not torch.isclose(current, all_tokens, atol=1e-7)

    # The chapter has positive isolation/standalone checks and a leaking control.
    assert ns["allowed"].sum().item() == 8 * 9 // 2 + 5 * 6 // 2
    assert not ns["allowed"][8:, :8].any()
    assert not ns["allowed"][:8, 8:].any()
    assert torch.where(ns["allowed"][8])[0].tolist() == [8]
    assert torch.where(ns["allowed"][9])[0].tolist() == [8, 9]
    packing_error = (ns["isolated"] - ns["standalone"]).abs().max().item()
    leak = (ns["ordinary"] - ns["ordinary_changed"]).abs().max().item()
    assert packing_error < 1e-6 and leak > 1e-5
    assert torch.equal(ns["isolated"], ns["after_change"])

    manual = -sum(math.log(v) for v in (0.5, 0.2, 0.8)) / 3
    assert math.isclose(manual, 0.8419095481, abs_tol=1e-10)
    assert math.isclose(math.exp(manual), 2.3207944168, abs_tol=1e-10)
    assert math.isclose((2 * 0.5 + 8 * 1.5) / 10, 1.3)
    assert math.isclose((0.5 + 1.5) / 2, 1.0)

    # The same targets and weights, with the five answer tokens split 2 + 3.
    # Compare gradients before any optimizer step, including the failure control.
    short_mask, long_mask = am.clone(), am.clone()
    short_mask[:, 7:] = 0
    long_mask[:, :7] = 0
    assert (short_mask.sum().item(), long_mask.sum().item()) == (2, 3)
    param = model.get_output_embeddings().weight
    full_grad, = torch.autograd.grad(loss_fn(model, ids, am, attn), param)
    micro_grad = [
        torch.autograd.grad(loss_fn(model, ids, mask, attn), param)[0]
        for mask in (short_mask, long_mask)
    ]
    correct = (2 * micro_grad[0] + 3 * micro_grad[1]) / 5
    naive = (micro_grad[0] + micro_grad[1]) / 2
    torch.testing.assert_close(full_grad, correct, rtol=1e-5, atol=1e-7)
    assert (full_grad - naive).abs().max().item() > 1e-4
    assert 9000 * 100 == 1000 * 900 == 900000
    def token_share(q):
        total = q[0] * 100 + q[1] * 900
        return q[1] * 900 / total
    assert math.isclose(token_share([0.5, 0.5]), 0.9)
    assert math.isclose(token_share([0.9, 0.1]), 0.5)
    assert 10000 * 0.5 / 1000 == 5
    assert 8 * 1 * 16 == 128 and 4096 - 4000 == 96

    def majority(attempts):
        counts = Counter(v for v in attempts if v is not None)
        value, count = counts.most_common(1)[0]
        return value if 2 * count > len(attempts) else None
    assert majority([42, 42, 42, 37, None]) == 42
    assert majority([42, 42, 37, 37, 11]) is None

    print(json.dumps({
        "chapter_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "published_python_fences": len(blocks), "parameters": 6704,
        "prompt_embedding_gradient_norm": prompt_gradient,
        "packing_max_error": packing_error, "ordinary_attention_change": leak,
        "nll": manual, "perplexity": math.exp(manual),
        "accumulation_max_error": (full_grad - correct).abs().max().item(),
        "mean_of_means_max_error": (full_grad - naive).abs().max().item(),
        "template_end_marker_negative_control": True,
        "right_truncation_target_counts": {"limit_9": 4, "limit_5": 0},
    }, indent=2))
    print("PASS published SFT loss/update/packing; EOS, padding, empty targets, prompt gradients, mixture arithmetic")


if __name__ == "__main__":
    main()
