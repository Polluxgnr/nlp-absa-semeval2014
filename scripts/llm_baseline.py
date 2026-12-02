"""Zero-shot and few-shot LLM baseline for aspect polarity (no fine-tuning).

Question it answers: does a fine-tuned small encoder still beat a general instruction-tuned
LLM that is only *prompted*? The LLM sees the sentence and the aspect and must answer one word.

Two back-ends, same prompt:
  * local Hugging Face model (default ``Qwen/Qwen2.5-1.5B-Instruct``), batched greedy decoding;
    use a GPU (Colab) for the full test set;
  * any OpenAI-compatible server with ``--endpoint`` (Ollama: http://localhost:11434/v1,
    LM Studio: http://localhost:1234/v1), e.g. ``--endpoint http://localhost:11434/v1 --model qwen2.5:1.5b``.

Outputs results/runs/llm/<model>_<k>shot_<domain>/ with metrics.json and test_predictions.jsonl,
in the same format as the other runs, so make_tables and error_analysis read them unchanged.

Run:  python -m scripts.llm_baseline --domain laptops --shots 0
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from models.utils import POLARITIES, write_jsonl
from src.evaluation import atsc_metrics, bootstrap_ci, macro_f1_stat, n_units
from src.preprocessing import atsc_data, load_split

SYSTEM = ("You annotate aspect-based sentiment in product and restaurant reviews. Given a review "
          "sentence and one aspect term from it, say which sentiment the sentence expresses about "
          "that aspect only. Answer with exactly one word: positive, negative or neutral.")
LABEL_RE = re.compile(r"\b(positive|negative|neutral)\b", re.I)


def build_messages(text: str, aspect: str, shots: list[tuple[str, str, str]]) -> list[dict]:
    """Chat messages: system instruction, optional solved examples, then the question."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for t, a, label in shots:
        msgs += [{"role": "user", "content": f"Sentence: {t}\nAspect: {a}"},
                 {"role": "assistant", "content": label}]
    msgs.append({"role": "user", "content": f"Sentence: {text}\nAspect: {aspect}"})
    return msgs


def parse_label(answer: str) -> tuple[str, bool]:
    """First polarity word in the answer; 'neutral' (and parsed=False) when there is none."""
    m = LABEL_RE.search(answer or "")
    return (m.group(1).lower(), True) if m else ("neutral", False)


def pick_shots(domain: str, k: int, seed: int = 42) -> list[tuple[str, str, str]]:
    """k training examples, cycling through the classes so every label is shown."""
    if k == 0:
        return []
    rng = random.Random(seed)
    X, y, _ = atsc_data(load_split(domain, "train"))
    by_label = {p: [i for i, label in enumerate(y) if label == p] for p in POLARITIES}
    shots = []
    for j in range(k):
        i = rng.choice(by_label[POLARITIES[j % 3]])
        text, (s, e) = X[i]
        shots.append((text, text[s:e], y[i]))
    return shots


class HFBackend:
    """Batched greedy decoding with a local instruction-tuned model."""

    def __init__(self, model: str, batch_size: int = 16) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")  # left pad for generation
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.batch_size = batch_size

    def answer(self, conversations: list[list[dict]]) -> list[str]:
        """Greedy-decode a short answer for each conversation, in batches."""
        out = []
        for i in range(0, len(conversations), self.batch_size):
            prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                       for c in conversations[i:i + self.batch_size]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=4, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            print(f"  {min(i + self.batch_size, len(conversations))}/{len(conversations)}", flush=True)
        return out


class HTTPBackend:
    """OpenAI-compatible chat completions (Ollama, LM Studio, vLLM...)."""

    def __init__(self, endpoint: str, model: str) -> None:
        self.url, self.model = endpoint.rstrip("/") + "/chat/completions", model

    def answer(self, conversations: list[list[dict]]) -> list[str]:
        """Send each conversation to the /chat/completions endpoint."""
        out = []
        for i, msgs in enumerate(conversations):
            body = json.dumps({"model": self.model, "messages": msgs, "temperature": 0, "max_tokens": 4}).encode()
            req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                out.append(json.loads(r.read())["choices"][0]["message"]["content"])
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(conversations)}", flush=True)
        return out


def run(domain: str, model: str, shots: int, endpoint: str | None = None, limit: int | None = None) -> dict:
    """Prompt the LLM on every test aspect and write metrics and predictions."""
    X, y, meta = atsc_data(load_split(domain, "test"))
    if limit:
        X, y, meta = X[:limit], y[:limit], meta[:limit]
    examples = pick_shots(domain, shots)
    convs = [build_messages(t, t[s:e], examples) for t, (s, e) in X]
    backend = HTTPBackend(endpoint, model) if endpoint else HFBackend(model)
    t0 = time.perf_counter()
    answers = backend.answer(convs)
    seconds = time.perf_counter() - t0
    parsed = [parse_label(a) for a in answers]
    pred = [p for p, _ in parsed]
    ids = [m["id"] for m in meta]
    metrics: dict = dict(atsc_metrics(y, pred))
    metrics.update({"macro_f1_ci": bootstrap_ci(macro_f1_stat(y, pred, ids), n_units(ids)),
                    "unparsed_answers": sum(1 for _, ok in parsed if not ok),
                    "seconds": round(seconds, 1), "ms_per_example": round(1000 * seconds / max(len(X), 1), 1),
                    "model": model, "shots": shots})
    out = Path("results/runs/llm") / f"{model.split('/')[-1].replace(':', '-')}_{shots}shot_{domain}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "config.yaml").write_text(f"domain: {domain}\nmodel_name: {model}\nshots: {shots}\n", encoding="utf-8")
    write_jsonl([{**m, "text": x[0], "span": x[1], "gold": g, "pred": p, "answer": a}
                 for m, x, g, p, a in zip(meta, X, y, pred, answers)], out / "test_predictions.jsonl")
    return metrics


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", default="laptops", choices=["laptops", "restaurants"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--endpoint", help="OpenAI-compatible base URL, e.g. http://localhost:11434/v1")
    parser.add_argument("--limit", type=int, help="first N test aspects only (quick check)")
    a = parser.parse_args()
    print(json.dumps(run(a.domain, a.model, a.shots, a.endpoint, a.limit), indent=2))
