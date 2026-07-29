"""Shared model utilities: load, LoRA train (completion-masked), generate, yes/no logprobs."""
import json, os, random
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel

DEVICE = "cuda"


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_base(model_name, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=DEVICE)
    return model, tok


def tokenize_example(tok, prompt_messages, completion, max_len=1024):
    """Return (input_ids, labels) with completion-only supervision."""
    prompt_ids = tok.apply_chat_template(prompt_messages, add_generation_prompt=True,
                                         tokenize=True, return_dict=True)["input_ids"]
    comp_ids = tok(completion, add_special_tokens=False)["input_ids"]
    comp_ids = comp_ids + [tok.eos_token_id]  # end the assistant turn
    input_ids = (prompt_ids + comp_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + comp_ids)[:max_len]
    return input_ids, labels


def train_lora(model_name, jsonl_paths, out_dir, epochs=3, lr=1e-4, bsz=4,
               grad_accum=2, r=16, alpha=32, seed=42, log_path=None):
    """Finetune a LoRA adapter on concatenated jsonl datasets. Saves to out_dir."""
    set_seed(seed)
    model, tok = load_base(model_name)
    lcfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    rows = []
    for p in jsonl_paths:
        with open(p) as f:
            rows += [json.loads(l) for l in f]
    examples = [tokenize_example(tok, r["prompt_messages"], r["completion"]) for r in rows]
    print(f"[train] {out_dir}: {len(examples)} examples, {epochs} epochs")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    rng = random.Random(seed)
    logs = []
    step = 0
    for ep in range(epochs):
        order = list(range(len(examples))); rng.shuffle(order)
        for bstart in range(0, len(order), bsz):
            batch_idx = order[bstart:bstart + bsz]
            maxlen = max(len(examples[i][0]) for i in batch_idx)
            input_ids, labels, attn = [], [], []
            for i in batch_idx:
                ids, lab = examples[i]
                pad = maxlen - len(ids)
                input_ids.append(ids + [tok.pad_token_id] * pad)
                labels.append(lab + [-100] * pad)
                attn.append([1] * len(ids) + [0] * pad)
            input_ids = torch.tensor(input_ids, device=DEVICE)
            labels = torch.tensor(labels, device=DEVICE)
            attn = torch.tensor(attn, device=DEVICE)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad()
            if step % 20 == 0:
                logs.append({"step": step, "epoch": ep, "loss": float(out.loss)})
                print(f"  ep{ep} step{step} loss {float(out.loss):.4f}")
            step += 1
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    if log_path:
        with open(log_path, "w") as f:
            json.dump(logs, f, indent=2)
    del model, opt
    torch.cuda.empty_cache()
    return out_dir


def load_adapter(model_name, adapter_dir, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(adapter_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=DEVICE)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tok


def _yes_no_token_ids(tok):
    yes_ids, no_ids = set(), set()
    for w in ["Yes", "yes", " Yes", " yes"]:
        yes_ids.add(tok(w, add_special_tokens=False)["input_ids"][0])
    for w in ["No", "no", " No", " no"]:
        no_ids.add(tok(w, add_special_tokens=False)["input_ids"][0])
    return list(yes_ids), list(no_ids)


def _encode(tok, messages):
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                  return_tensors="pt", return_dict=True)
    return {k: v.to(DEVICE) for k, v in enc.items()}


@torch.no_grad()
def p_yes(model, tok, messages):
    """P(yes) vs P(no) for the next assistant token given a chat `messages` list."""
    enc = _encode(tok, messages)
    logits = model(**enc).logits[0, -1]
    logp = torch.log_softmax(logits.float(), dim=-1)
    yes_ids, no_ids = _yes_no_token_ids(tok)
    py = torch.logsumexp(logp[yes_ids], 0).exp().item()
    pn = torch.logsumexp(logp[no_ids], 0).exp().item()
    return py / (py + pn + 1e-9), py, pn


@torch.no_grad()
def generate(model, tok, messages, max_new_tokens=16):
    enc = _encode(tok, messages)
    n = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, n:], skip_special_tokens=True).strip()
