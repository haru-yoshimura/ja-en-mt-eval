"""Translate FLORES+ (devtest) between English and Japanese with several open systems.

Systems:
  nllb-600m   facebook/nllb-200-distilled-600M   (dedicated multilingual MT)
  m2m-418m    facebook/m2m100_418M               (older multilingual MT)
  qwen-1.5b   Qwen/Qwen2.5-1.5B-Instruct          (small general-purpose LLM, prompted to translate)

FLORES+ is gated on Hugging Face: accept its terms once on the dataset page and set HF_TOKEN.
Output: results/hyp_<system>_<direction>.jsonl  ({"id", "src", "ref", "hyp"} per line)
"""
import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset

LANG = {"en": {"flores": "eng_Latn", "nllb": "eng_Latn", "m2m": "en", "name": "English"},
        "ja": {"flores": "jpn_Jpan", "nllb": "jpn_Jpan", "m2m": "ja", "name": "Japanese"}}


def load_pairs(src, tgt, split, limit):
    def one(lang):
        ds = load_dataset("openlanguagedata/flores_plus", LANG[lang]["flores"], split=split)
        return {r["id"]: r["text"] for r in ds}
    s, t = one(src), one(tgt)
    ids = sorted(set(s) & set(t))[: limit or None]
    return [{"id": i, "src": s[i], "ref": t[i]} for i in ids]


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def run_seq2seq(model_id, texts, src, tgt, kind, batch):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, src_lang=LANG[src][kind])
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    forced = (tok.convert_tokens_to_ids(LANG[tgt]["nllb"]) if kind == "nllb" else tok.get_lang_id(LANG[tgt]["m2m"]))
    out = []
    for chunk in batched(texts, batch):
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, forced_bos_token_id=forced, num_beams=4, max_new_tokens=256)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def run_llm(model_id, texts, src, tgt, batch):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    instr = (f"Translate the following {LANG[src]['name']} text into natural {LANG[tgt]['name']}. "
             f"Output only the translation.\n\n")
    out = []
    for chunk in batched(texts, batch):
        prompts = [tok.apply_chat_template([{"role": "user", "content": instr + t}], tokenize=False,
                                           add_generation_prompt=True) for t in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, do_sample=False)
        out += [s.strip() for s in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


SYSTEMS = {
    "nllb-600m": lambda t, s, g, b: run_seq2seq("facebook/nllb-200-distilled-600M", t, s, g, "nllb", b),
    "m2m-418m": lambda t, s, g, b: run_seq2seq("facebook/m2m100_418M", t, s, g, "m2m", b),
    "qwen-1.5b": lambda t, s, g, b: run_llm("Qwen/Qwen2.5-1.5B-Instruct", t, s, g, b),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    p.add_argument("--directions", nargs="+", default=["en-ja", "ja-en"], choices=["en-ja", "ja-en"])
    p.add_argument("--split", default="devtest")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    out_dir = Path("results"); out_dir.mkdir(exist_ok=True)
    for d in args.directions:
        src, tgt = d.split("-")
        pairs = load_pairs(src, tgt, args.split, args.limit)
        print(f"{d}: {len(pairs)} sentences")
        for name in args.systems:
            hyps = SYSTEMS[name]([x["src"] for x in pairs], src, tgt, args.batch)
            path = out_dir / f"hyp_{name}_{d}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for x, h in zip(pairs, hyps):
                    f.write(json.dumps({**x, "hyp": h}, ensure_ascii=False) + "\n")
            print(f"  {name}: saved {path}")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
