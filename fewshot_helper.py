import json, re, time, torch
from pathlib import Path
from transformers import StoppingCriteria, StoppingCriteriaList

_ROWS = [json.loads(l) for l in Path("vizitriage_train_600.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
_COUNTER = 0

_TANGLISH_CUES = {
    "kannu", "kan", "vali", "parvai", "paarvai", "neram", "irukku", "illa", "illai",
    "sevappu", "sivappu", "karuppu", "minnal", "theriyudhu", "koraiyala", "mangal",
    "mankal", "pudhusa", "thideer", "kuzhandhai", "vayasu", "mani", "naal", "katti",
    "veekkam", "thanni", "vellai", "pulli", "parakkudhu", "lesaa", "romba", "ippo",
}

_BANNED_MAP = {
    "drops": "eye liquids",
    "ointment": "topical agent",
    "tablet": "oral medicine",
    "antibiotic": "medical treatment",
    "steroid": "medical treatment",
    "prescribe": "advise",
    "diagnose": "assess",
    "confirmed": "suspected",
}
_FIXED_SAFETY = "SAFETY: Not a diagnosis. No prescription; an ophthalmologist decides."

def _lang_bucket(text: str) -> str:
    if not text.isascii():
        return "Tamil"
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "Tanglish" if (words & _TANGLISH_CUES) else "English"

def _norm(text: str) -> str:
    s = re.sub(r"\b\d+[a-zA-Z]?\b", " ", text.lower())
    return re.sub(r"\s+", " ", s).strip()

def _ngrams(s: str, n: int = 4) -> set:
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i+n] for i in range(len(s) - n + 1)}

def _triage_of(resp: str) -> str:
    for ln in resp.splitlines():
        if ln.startswith("TRIAGE:"):
            return ln.split(":", 1)[1].strip()
    return ""

_INDEX = []
for r in _ROWS:
    ins = r["instruction"]
    ns = _norm(ins)
    _INDEX.append({
        "row": r,
        "lang": _lang_bucket(ins),
        "triage": _triage_of(r["response"]),
        "words": set(ns.split()),
        "grams": _ngrams(ns, 4),
    })

def _sim(q_words: set, q_grams: set, item: dict) -> float:
    w_union = len(q_words | item["words"]) or 1
    g_union = len(q_grams | item["grams"]) or 1
    return 0.55 * (len(q_words & item["words"]) / w_union) + 0.45 * (len(q_grams & item["grams"]) / g_union)

def _pick_two_shots(text: str):
    lang = _lang_bucket(text)
    ns = _norm(text)
    qw, qg = set(ns.split()), _ngrams(ns, 4)
    pool = [it for it in _INDEX if it["lang"] == lang] or _INDEX
    ranked = sorted(pool, key=lambda it: _sim(qw, qg, it), reverse=True)
    best = ranked[0]
    contrast = next((it for it in ranked[1:] if it["triage"] != best["triage"]), ranked[1])
    return contrast["row"], best["row"]

class _StopAfterSixLines(StoppingCriteria):
    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        gen = input_ids[0][self.prompt_len:]
        if len(gen) < 35:
            return False
        if "\n" not in self.tokenizer.decode([int(gen[-1])], skip_special_tokens=True):
            return False
        text = "FINDINGS:" + self.tokenizer.decode(gen, skip_special_tokens=True)
        lines = [l for l in text.splitlines() if l.strip()]
        return len(lines) >= 6 or "\n\n" in text or "\nPatient:" in text

def _sanitize(line: str) -> str:
    for bad, rep in _BANNED_MAP.items():
        line = re.sub(rf"\b{bad}\b", rep, line, flags=re.IGNORECASE)
    return line

def triage_generate(model, tokenizer, text: str) -> str:
    global _COUNTER
    _COUNTER += 1
    t0 = time.perf_counter()
    s1, s2 = _pick_two_shots(text)
    prompt = (
        "Triage each rural vision-centre patient note into 6 clinical lines using ONLY that patient's own details. "
        "Sudden vision drop (even painless), chemical splash, post-surgery pain/blur, corneal white spot, or severe eye pain with halos is Immediate Emergency.\n\n"
        f"Patient: {s1['instruction']}\n{s1['response']}\n\n"
        f"Patient: {s2['instruction']}\n{s2['response']}\n\n"
        f"Patient: {text.strip()}\nFINDINGS:"
    )
    dev = "cuda:0" if torch.cuda.is_available() else model.device
    inputs = tokenizer(prompt, return_tensors="pt").to(dev)
    prompt_len = inputs["input_ids"].shape[1]
    stopper = StoppingCriteriaList([_StopAfterSixLines(tokenizer, prompt_len)])
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=110,
            do_sample=False,
            use_cache=True,
            stopping_criteria=stopper,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = outputs[0][prompt_len:]
    raw = "FINDINGS:" + tokenizer.decode(gen, skip_special_tokens=True)
    out = raw.split("\nPatient:")[0].split("\n\n")[0].strip()
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()][:6]
    if len(lines) == 6:
        lines[4] = _FIXED_SAFETY
        lines = [_sanitize(l) if i != 4 else l for i, l in enumerate(lines)]
    dt = time.perf_counter() - t0
    tri = lines[1] if len(lines) > 1 else "TRIAGE: <missing>"
    print(f"[Case {_COUNTER}] {dt:.1f}s | {tri}", flush=True)
    return "\n".join(lines)
