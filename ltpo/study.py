"""One run of the long-tail optimiser study (results5/, see results5/PREREGISTRATION.md).

  zeroshot_dspy[_rep1]  dspy.ChainOfThought with the task instruction (GEPA's starting program)
  gepa                  dspy.GEPA, default settings, auto="light"
  zeroshot_ace[_rep1]   ACE's generator with its empty initial playbook (ACE's starting point)
  ace                   official ACE (vendor/ace), offline mode, default configuration

All model roles use gpt-5.6-luna: answering with reasoning "none" at temperature 0, optimiser roles
(GEPA reflection, ACE reflector/curator) with reasoning "medium". A guard thread stops the run at its
own cap or when the whole study passes STUDY_CAP dollars.

usage: python -m ltpo.study --task finer --method gepa [--smoke]
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, subprocess, sys, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODEL = "gpt-5.6-luna"
OPT_EFFORT = "medium"
PRICE = (0.20, 0.02, 1.20)                       # $ per 1M: input, cached input, output (incl. reasoning)
STUDY_CAP = 33.0
RUN_CAP = {"zeroshot_dspy": 1.0, "zeroshot_ace": 1.0, "gepa": 4.0, "ace": 9.0}
OUT = os.path.join(ROOT, "results5")
PREREG = os.path.join(OUT, "PREREGISTRATION.md")

TASKS = {
    "ctibench": dict(instruction="Analyze the following CVE description and map it to the appropriate CWE.",
                     input_name="description", input_desc="A CVE vulnerability description", open_labels=True,
                     answer="Answer with exactly one CWE ID (for example CWE-79), and nothing else."),
    "finer": dict(instruction="Choose the US GAAP XBRL tag that best describes the numeric entity in the sentence.",
                  input_name="text", input_desc="A sentence from a financial filing and one numeric entity in it"),
    "ledgar": dict(instruction="Classify the contract provision into its provision type.",
                   input_name="text", input_desc="A provision from a commercial contract"),
    "goemotions": dict(instruction="Classify the emotion expressed in the Reddit comment.",
                       input_name="text", input_desc="A Reddit comment"),
}
CWE = re.compile(r"CWE-\d+", re.I)

USAGE = {}                                       # role -> tokens (ACE calls; DSPy calls are in llm.USAGE)
CACHE_KEY = "study"                              # prompt_cache_key prefix for ACE calls (set to the run id)
_lock = threading.Lock()


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ----------------------------------------------------------------------------- task and scoring
class Task:
    def __init__(self, name):
        self.name = name
        self.path = os.path.join(ROOT, "data", name, "splits.json")
        d = json.load(open(self.path))
        self.labels, self.train, self.val, self.test = d["labels"], d["train"], d["val"], d["test"]
        c = TASKS[name]
        self.instruction, self.input_name, self.input_desc = c["instruction"], c["input_name"], c["input_desc"]
        self.open_labels = c.get("open_labels", False)
        self.answer = c.get("answer") or ("Answer with exactly one label from this list, and nothing else: "
                                          + ", ".join(self.labels))
        self._by_upper = {l.upper(): l for l in self.labels}
        self._longest = sorted(self.labels, key=len, reverse=True)

    def parse(self, raw):
        """Pre-registered scoring: exact label (case-insensitive) after stripping, else the longest
        label contained in the answer; open space: first CWE-<digits> token. No match -> None."""
        s = (raw or "").strip()
        if self.open_labels:
            m = CWE.search(s)
            return m.group(0).upper() if m else None
        u = s.upper().strip(" .\"'`*")
        if u in self._by_upper:
            return self._by_upper[u]
        for l in self._longest:
            if l.upper() in s.upper():
                return l
        return None


def evaluate(task, rows, predict_one, threads=16, attempts=4):
    """predict_one(row) -> (raw_answer, reasoning). Per-item records; raises if any item keeps failing.
    The first item runs alone so the provider caches the shared prompt prefix."""
    out = [None] * len(rows)

    def one(i):
        last = None
        for _ in range(attempts):
            try:
                raw, why = predict_one(rows[i])
                p = task.parse(raw)
                return i, {"id": rows[i]["id"], "gold": rows[i]["y"], "pred": p, "raw": raw, "reasoning": why,
                           "correct": p == rows[i]["y"]}
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:200]}"
        return i, {"id": rows[i]["id"], "error": last}

    if rows:
        i, r = one(0)
        out[i] = r
    with cf.ThreadPoolExecutor(max_workers=threads) as pool:
        for i, r in pool.map(one, range(1, len(rows))):
            out[i] = r
    bad = [o for o in out if "error" in o]
    if bad:
        raise RuntimeError(f"{len(bad)}/{len(rows)} items failed: {bad[0]['error']}")
    return out


def summary(task, preds):
    from collections import Counter
    train_n = Counter(r["y"] for r in task.train)
    grp = lambda y: "0" if train_n[y] == 0 else "1-2" if train_n[y] <= 2 else "3-9" if train_n[y] <= 9 else "10+"
    acc = lambda P: round(sum(p["correct"] for p in P) / len(P), 4) if P else None
    labels = sorted({p["gold"] for p in preds})
    f1 = []
    for k in labels:
        tp = sum(p["pred"] == k and p["gold"] == k for p in preds)
        fp = sum(p["pred"] == k and p["gold"] != k for p in preds)
        fn = sum(p["pred"] != k and p["gold"] == k for p in preds)
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"n": len(preds), "accuracy": acc(preds), "macro_f1": round(sum(f1) / len(f1), 4),
            "no_match": sum(p["pred"] is None for p in preds),
            "by_group": {g: {"n": len([p for p in preds if grp(p["gold"]) == g]),
                             "accuracy": acc([p for p in preds if grp(p["gold"]) == g])} for g in ("0", "1-2", "3-9", "10+")}}


# ----------------------------------------------------------------------------- cost guard
def dollars(u):
    c = u.get("cached_tokens", 0)
    full = ((u.get("prompt_tokens", 0) - c) * PRICE[0] + c * PRICE[1] + u.get("completion_tokens", 0) * PRICE[2]) / 1e6
    return full * (0.5 if u.get("flex") else 1.0)          # flex tier = Batch prices (deviation 1)


def run_usage():
    from ltpo import llm
    with _lock:
        u = {**{k: dict(v) for k, v in llm.USAGE.items()}, **{f"ace/{k}": dict(v) for k, v in USAGE.items()}}
    return u, sum(dollars(v) for v in u.values())


def start_guard(rdir, cap):
    """Every 15 s: write this run's spend; stop if it passes its cap or all runs pass STUDY_CAP."""
    def loop():
        while True:
            time.sleep(15)
            u, mine = run_usage()
            json.dump({"usage": u, "dollars": mine, "time": time.time()}, open(os.path.join(rdir, "spend.json"), "w"))
            total = 0.0
            for f in glob.glob(os.path.join(OUT, "*", "*", "spend.json")):      # runs/ and smoke/
                try:
                    total += json.load(open(f))["dollars"]
                except Exception:
                    pass
            if mine > cap or total > STUDY_CAP:
                msg = f"BUDGET STOP: run ${mine:.2f} (cap {cap}), study ${total:.2f} (cap {STUDY_CAP})"
                open(os.path.join(rdir, "FATAL"), "w").write(msg + "\n")
                sys.stderr.write("\n" + msg + "\n"); sys.stderr.flush()
                os._exit(4)
    threading.Thread(target=loop, daemon=True).start()


# ----------------------------------------------------------------------------- DSPy side (zero-shot, GEPA)
def dspy_program(task):
    import dspy
    sig = dspy.Signature({task.input_name: dspy.InputField(desc=task.input_desc),
                          "label": dspy.OutputField(desc=task.answer)}, task.instruction)

    class Classify(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predict = dspy.ChainOfThought(sig)

        def forward(self, **kw):
            o = self.predict(**kw)
            return dspy.Prediction(label=o.label or "", reasoning=getattr(o, "reasoning", "") or "")
    return Classify()


def dspy_predictor(task, prog, lm):
    import dspy

    def one(row):
        with dspy.context(lm=lm):
            p = prog(**{task.input_name: row["x"]})
        return p.label, p.reasoning
    return one


def run_gepa(task, a, rdir, lm, info):
    import dspy
    from ltpo import llm
    refl = llm.GuardedLM(f"openai/{MODEL}", temperature=1.0, max_tokens=32000, cache=False, num_retries=8,
                         reasoning_effort=OPT_EFFORT)
    refl.usage_key = f"openai/{MODEL} (reflection)"
    calls, clock = [], threading.Lock()

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        p = task.parse(pred.label)
        ok = p == gold.label
        with clock:
            calls.append({"id": gold.id, "gold": gold.label, "pred": p, "feedback_call": pred_name is not None})
        if pred_name is None and trace is None:
            return 1.0 if ok else 0.0
        if ok:
            fb = "Correct."
        elif p is None:
            fb = f"Incorrect. The output did not contain a valid label; the correct label is {gold.label}."
        else:
            fb = f"Incorrect. The predicted label was {p}; the correct label is {gold.label}."
        return dspy.Prediction(score=1.0 if ok else 0.0, feedback=fb)

    ex = lambda rows: [dspy.Example(**{task.input_name: r["x"]}, label=r["y"], id=r["id"]).with_inputs(task.input_name)
                       for r in rows]
    gepa = dspy.GEPA(metric=metric, auto="light", reflection_lm=refl, num_threads=16, track_stats=True,
                     log_dir=os.path.join(rdir, "gepa"), seed=0)
    with dspy.context(lm=lm):
        opt = gepa.compile(dspy_program(task), trainset=ex(a.train_rows), valset=ex(a.val_rows))
    d = opt.detailed_results
    instr = lambda m: {name: p.signature.instructions for name, p in m.named_predictors()}
    info["gepa"] = {
        "final_instruction": instr(opt),
        "n_candidates": len(d.candidates), "best_idx": d.best_idx,
        "val_aggregate_scores": list(d.val_aggregate_scores), "parents": d.parents,
        "discovery_eval_counts": d.discovery_eval_counts, "total_metric_calls": d.total_metric_calls,
        "num_full_val_evals": d.num_full_val_evals,
        "candidates": [instr(c) for c in d.candidates],
        "val_subscores": [{str(k): v for k, v in sc.items()} for sc in d.val_subscores],
    }
    json.dump(calls, open(os.path.join(rdir, "gepa", "metric_calls.json"), "w"))
    info["gepa"]["feedback_labels"] = sorted({c["gold"] for c in calls if c["feedback_call"]})
    return dspy_predictor(task, opt, lm)


# ----------------------------------------------------------------------------- ACE side
class _Completions:
    def __init__(self, client, role):
        self.client, self.role = client, role

    def create(self, **params):
        from ltpo import llm
        if self.role == "generator":
            params["reasoning_effort"] = "none"                  # temperature 0 is accepted without reasoning
        else:
            params["reasoning_effort"] = OPT_EFFORT
            params.pop("temperature", None)                      # only the default (1) is allowed with reasoning
        params["prompt_cache_key"] = f"{CACHE_KEY}-{self.role}"
        params["service_tier"] = "flex"        # half price; ACE's one-message prompts are barely cached (deviation 1)
        try:
            r = self.client.chat.completions.create(**params)
        except Exception as e:
            if llm.FATAL.search(f"{type(e).__name__}: {e}"):
                sys.stderr.write(f"\nFATAL LM ERROR (ace {self.role}): {str(e)[:300]}\n"); sys.stderr.flush()
                os._exit(3)                                       # ACE would otherwise retry for hours
            raise
        u = r.usage
        with _lock:
            d = USAGE.setdefault(self.role, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
                                             "flex": True})
            d["calls"] += 1
            d["prompt_tokens"] += u.prompt_tokens or 0
            d["completion_tokens"] += u.completion_tokens or 0
            ptd = getattr(u, "prompt_tokens_details", None)
            d["cached_tokens"] += (getattr(ptd, "cached_tokens", 0) or 0) if ptd else 0
        return r


class _Client:
    def __init__(self, role):
        import openai
        self.chat = type("Chat", (), {})()
        self.chat.completions = _Completions(openai.OpenAI(timeout=900), role)   # flex can be slow


def ace_import():
    sys.path.insert(0, os.path.join(ROOT, "vendor", "ace"))
    import ace.ace as ace_mod
    ace_mod.initialize_clients = lambda provider: (_Client("generator"), _Client("reflector"), _Client("curator"))
    from utils import extract_answer
    return ace_mod, extract_answer


class AceProcessor:
    def __init__(self, task):
        self.task = task

    def answer_is_correct(self, predicted, ground_truth):
        return self.task.parse(predicted) == ground_truth

    def evaluate_accuracy(self, out, target):
        return sum(self.answer_is_correct(o, t) for o, t in zip(out, target)) / max(1, len(out))


def ace_samples(task, rows):
    return [{"question": f"{task.instruction} {task.answer}", "context": r["x"], "target": r["y"], "id": r["id"]}
            for r in rows]


def ace_predictor(task, generator, playbook, extract_answer, log_dir):
    def one(row):
        s = ace_samples(task, [row])[0]
        resp, _, _ = generator.generate(question=s["question"], playbook=playbook, context=s["context"],
                                        reflection="(empty)", use_json_mode=False, call_id=f"test_eval_{row['id']}",
                                        log_dir=log_dir)
        try:
            why = json.loads(resp).get("reasoning", "")
        except Exception:
            why = resp
        return extract_answer(resp), why
    return one


def ace_system(ace_mod):
    return ace_mod.ACE(api_provider="openai", generator_model=MODEL, reflector_model=MODEL, curator_model=MODEL,
                       max_tokens=16000)


def run_ace(task, a, rdir, info):
    ace_mod, extract_answer = ace_import()
    system = ace_system(ace_mod)
    log_dir = os.path.join(rdir, "ace", "test_calls")
    os.makedirs(log_dir, exist_ok=True)
    proc = AceProcessor(task)
    start_val = evaluate(task, a.val_rows, ace_predictor(task, system.generator, system.playbook, extract_answer, log_dir))
    config = {"task_name": task.name, "save_dir": os.path.join(rdir, "ace"), "num_epochs": 1, "max_num_rounds": 3,
              "curator_frequency": 1, "eval_steps": 100, "save_steps": 50, "playbook_token_budget": 80000,
              "test_workers": 16, "json_mode": False, "no_ground_truth": False, "use_bulletpoint_analyzer": False}
    res = system.run(mode="offline", train_samples=ace_samples(task, a.train_rows),
                     val_samples=ace_samples(task, a.val_rows), test_samples=None, data_processor=proc, config=config)
    info["ace"] = {"config": config, "training_results": res.get("training_results"),
                   "start_val_accuracy": sum(p["correct"] for p in start_val) / len(start_val),
                   "best_playbook": system.best_playbook, "final_playbook": system.playbook}
    return ace_predictor(task, system.generator, system.best_playbook, extract_answer, log_dir)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--method", choices=["zeroshot_dspy", "zeroshot_dspy_rep1", "gepa", "zeroshot_ace",
                                         "zeroshot_ace_rep1", "ace"], required=True)
    ap.add_argument("--smoke", action="store_true", help="20 train / 10 val / 20 test items, tiny budget; results5/smoke")
    a = ap.parse_args()

    import dspy
    from ltpo import llm
    task = Task(a.task)
    base = a.method.replace("_rep1", "")
    rid = f"{a.task}__{a.method}__s0"
    rdir = os.path.join(OUT, "smoke" if a.smoke else "runs", rid)
    if os.path.exists(rdir):
        sys.exit(f"refusing to overwrite {rdir}")
    os.makedirs(rdir)
    a.train_rows, a.val_rows, test_rows = task.train, task.val, task.test
    if a.smoke:
        a.train_rows, a.val_rows, test_rows = task.train[:20], task.val[:10], task.test[:20]
    try:
        commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = None
    config = {"run_id": rid, "task": a.task, "method": a.method, "model": MODEL,
              "answer_settings": {"reasoning_effort": "none", "temperature": 0.0},
              "optimiser_settings": {"reasoning_effort": OPT_EFFORT, "temperature": 1.0},
              "splits_sha256": sha(task.path), "prereg_sha256": sha(PREREG), "git_commit": commit,
              "ace_commit": subprocess.check_output(["git", "-C", os.path.join(ROOT, "vendor", "ace"), "rev-parse", "HEAD"],
                                                    text=True).strip(),
              "sizes": {"train": len(a.train_rows), "val": len(a.val_rows), "test": len(test_rows)}, "smoke": a.smoke,
              "run_cap": RUN_CAP[base], "study_cap": STUDY_CAP, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(config, open(os.path.join(rdir, "config.json"), "w"), indent=1)
    start_guard(rdir, RUN_CAP[base] if not a.smoke else 0.5)
    llm.FATAL_HOOK.append(lambda msg: open(os.path.join(rdir, "FATAL"), "w").write(msg + "\n"))

    global CACHE_KEY
    CACHE_KEY = rid
    lm = llm.task_lm(MODEL, cache_key=rid)
    dspy.configure(lm=lm)
    t0, info = time.time(), {}
    if base == "zeroshot_dspy":
        predict = dspy_predictor(task, dspy_program(task), lm)
    elif base == "gepa":
        if a.smoke:
            import dspy as _d
            _orig = _d.GEPA.__init__

            def small(self, *args, **kw):
                kw.pop("auto", None)
                _orig(self, *args, max_metric_calls=60, **kw)
            _d.GEPA.__init__ = small
        predict = run_gepa(task, a, rdir, lm, info)
    elif base == "zeroshot_ace":
        ace_mod, extract_answer = ace_import()
        system = ace_system(ace_mod)
        log_dir = os.path.join(rdir, "ace", "test_calls")
        os.makedirs(log_dir, exist_ok=True)
        predict = ace_predictor(task, system.generator, system.playbook, extract_answer, log_dir)
    else:
        predict = run_ace(task, a, rdir, info)
    preds = evaluate(task, test_rows, predict)
    usage, cost = run_usage()
    result = {"run_id": rid, "summary": summary(task, preds), **info, "usage": usage, "dollars": cost,
              "wall_seconds": time.time() - t0, "lm_errors": len(llm.ERRORS), "predictions": preds}
    json.dump(result, open(os.path.join(rdir, "result.json"), "w"), indent=1)
    json.dump({"usage": usage, "dollars": cost}, open(os.path.join(rdir, "usage.json"), "w"), indent=1)
    json.dump({"usage": usage, "dollars": cost, "time": time.time()}, open(os.path.join(rdir, "spend.json"), "w"))
    s = result["summary"]
    print(f"[{rid}] acc={s['accuracy']:.3f} macroF1={s['macro_f1']:.3f} nomatch={s['no_match']} "
          f"groups={ {g: v['accuracy'] for g, v in s['by_group'].items()} } ${cost:.2f} {result['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
