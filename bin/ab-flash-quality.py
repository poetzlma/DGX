#!/usr/bin/env python3
"""A/B quality + speed harness for Qwen3.8-Flash-Next lanes (2026-09-07).

Same request bodies against any OpenAI-compatible lane; outputs are saved so two
lanes can be diffed side by side. Graded coding tasks execute the returned code
against fixed asserts (pass/fail, not vibes). Thinking ON (production shape),
temperature 0, unique nonce per prompt so nothing is a prefix-cache replay
except the explicit cache-hit repeat in the long-context test.

Usage:
  AB_BASE=http://127.0.0.1:8000 AB_MODEL=qwen3.8-flash-next AB_LABEL=mia \
      ab-flash-quality.py
Env: AB_LONGCTX_TOKENS (default 60000), AB_MAX_TOKENS (default 6000),
     AB_SKIP_LONG=1, AB_SKIP_CONC=1, AB_THINK=0 to disable thinking.
"""
import concurrent.futures, glob, json, os, random, re, statistics, subprocess, sys
import tempfile, time, urllib.request
from datetime import datetime, timezone

BASE = os.environ.get("AB_BASE", "http://127.0.0.1:8000").rstrip("/")
MODEL = os.environ.get("AB_MODEL", "qwen3.8-flash-next")
LABEL = os.environ.get("AB_LABEL", "lane")
MAXTOK = int(os.environ.get("AB_MAX_TOKENS", "6000"))
LONG_TOK = int(os.environ.get("AB_LONGCTX_TOKENS", "60000"))
THINK = os.environ.get("AB_THINK", "1") == "1"
# AB_EFFORT=high: send reasoning_effort (AB_EFFORT for thinking calls, AB_EFFORT_OFF for the
# "thinking off" calls) instead of chat_template_kwargs. Same bodies on every lane.
EFFORT = os.environ.get("AB_EFFORT", "")
EFFORT_OFF = os.environ.get("AB_EFFORT_OFF", "low")
TS = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
OUT = f"/home/max/llm-stack/logs/ab-flash-{LABEL}-{TS}.json"
rng = random.Random(TS)


def nonce():
    return "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))


def chat(messages, max_tokens=MAXTOK, tools=None, think=THINK, timeout=1800):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": think}}
    if EFFORT:  # Mistral 5 lanes: vLLM fork 400s on chat_template_kwargs, thinking can't be off
        del body["chat_template_kwargs"]
        body["reasoning_effort"] = EFFORT if think else EFFORT_OFF
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    req = urllib.request.Request(f"{BASE}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); tfirst = None; tlast = t0
    content, reasoning, usage, finish = [], [], None, None
    tool_calls = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                got = False
                if d.get("content"):
                    content.append(d["content"]); got = True
                for k in ("reasoning", "reasoning_content"):
                    if d.get(k):
                        reasoning.append(d[k]); got = True
                for tc in d.get("tool_calls") or []:
                    i = tc.get("index", 0); slot = tool_calls.setdefault(i, {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""; slot["arguments"] += fn.get("arguments") or ""
                    got = True
                if got:
                    now = time.perf_counter()
                    if tfirst is None:
                        tfirst = now
                    tlast = now
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    ctoks = (usage or {}).get("completion_tokens")
    decode_s = (tlast - tfirst) if tfirst else None
    return {
        "content": "".join(content), "reasoning": "".join(reasoning),
        "tool_calls": list(tool_calls.values()), "finish": finish, "usage": usage,
        "ttft_s": round(tfirst - t0, 3) if tfirst else None,
        "wall_s": round(tlast - t0, 3),
        "tok_s": round(ctoks / decode_s, 1) if (ctoks and decode_s and decode_s > 0) else None,
    }


def code_block(text):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return m[-1] if m else text


def run_python(code, test):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "sol.py")
        open(p, "w").write(code + "\n\n# --- harness tests ---\n" + test)
        try:
            r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=30)
            return r.returncode == 0, (r.stdout + r.stderr)[-800:]
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"


ONLY = " Output only the code in a single ```python block, no prose."
CODE_TASKS = [
    ("lru_cache",
     "Write a Python class LRUCache(capacity) with get(key) returning the value or -1, and put(key, value). "
     "Both must be O(1). Use collections.OrderedDict or a doubly linked list." + ONLY,
     "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; "
     "c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4; print('ok')"),
    ("bugfix_bsearch",
     "This binary search has a bug. Fix it and return the corrected function only.\n\n"
     "```python\ndef bsearch(a, x):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        mid = (lo + hi) // 2\n"
     "        if a[mid] < x:\n            lo = mid\n        else:\n            hi = mid\n    return lo if lo < len(a) and a[lo] == x else -1\n```" + ONLY,
     "assert bsearch([1,3,5,7,9],7)==3; assert bsearch([1,3,5,7,9],1)==0; assert bsearch([1,3,5,7,9],9)==4; "
     "assert bsearch([1,3,5,7,9],4)==-1; assert bsearch([],4)==-1; assert bsearch([2],2)==0; print('ok')"),
    ("parse_duration",
     "Write parse_duration(s: str) -> int that converts strings like '1h30m15s', '45m', '2h', '90s', '1h5s' to total seconds. "
     "Raise ValueError on anything else (empty string, unknown unit, missing number)." + ONLY,
     "assert parse_duration('1h30m15s')==5415; assert parse_duration('45m')==2700; assert parse_duration('2h')==7200; "
     "assert parse_duration('90s')==90; assert parse_duration('1h5s')==3605\n"
     "for bad in ['', '5x', 'h', '1h30']:\n    try:\n        parse_duration(bad); raise SystemExit('accepted '+repr(bad))\n"
     "    except ValueError:\n        pass\nprint('ok')"),
    ("topk_refactor",
     "Refactor this O(n*m) function to O(n+m) using a dict, keeping identical behaviour (including order of the result).\n\n"
     "```python\ndef enrich(orders, customers):\n    out = []\n    for o in orders:\n        for c in customers:\n"
     "            if c['id'] == o['customer_id']:\n                out.append({**o, 'customer_name': c['name']})\n"
     "                break\n    return out\n```" + ONLY,
     "cs=[{'id':i,'name':'n%d'%i} for i in range(1000)]\nos_=[{'id':j,'customer_id':(j*7)%1000} for j in range(5000)]+[{'id':-1,'customer_id':99999}]\n"
     "r=enrich(os_,cs)\nassert len(r)==5000 and r[0]['customer_name']=='n0' and r[1]['customer_name']=='n7' and r[-1]['id']==4999\n"
     "import inspect; src=inspect.getsource(enrich); assert src.count('for ')<=2, src\nprint('ok')"),
    ("json_struct",
     "Given these log lines, return ONLY a JSON object (no markdown, no prose) with keys: error_count (int), "
     "unique_users (sorted list of strings), first_error_ts (string), services (object mapping service name to line count).\n\n"
     "2026-09-07T10:00:01Z api user=alice INFO ok\n2026-09-07T10:00:02Z api user=bob ERROR timeout\n"
     "2026-09-07T10:00:03Z db user=alice ERROR deadlock\n2026-09-07T10:00:04Z api user=carol INFO ok\n"
     "2026-09-07T10:00:05Z db user=bob INFO ok\n2026-09-07T10:00:06Z auth user=alice ERROR denied\n",
     None),
    ("sql_top3",
     "Schema: customers(id, name), orders(id, customer_id, created_at, total_cents). Write one PostgreSQL query returning the "
     "top 3 customers by total revenue over the last 30 days with columns name, revenue_cents, order_count. Output only SQL in a ```sql block.",
     None),
]

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                         "required": ["city"]}}}]


def grade(name, res):
    text = res["content"]
    if name == "json_struct":
        try:
            s = text.strip()
            s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S)
            o = json.loads(s)
            ok = (o.get("error_count") == 3 and o.get("unique_users") == ["alice", "bob", "carol"]
                  and o.get("first_error_ts") == "2026-09-07T10:00:02Z"
                  and o.get("services") == {"api": 3, "db": 2, "auth": 1})
            return ok, json.dumps(o)[:300]
        except Exception as e:
            return False, f"json error: {e}: {text[:200]!r}"
    if name == "sql_top3":
        s = text.lower()
        ok = all(k in s for k in ("join", "group by", "order by", "limit 3", "sum(", "count(", "interval"))
        return ok, s[:300]
    # python tasks
    for n, prompt, test in CODE_TASKS:
        if n == name:
            return run_python(code_block(text), test)
    return False, "no grader"


def build_long_prompt(target_tokens):
    files = sorted(glob.glob("/home/max/llm-stack/bin/*.py") + glob.glob("/home/max/qwen38-flash-next-one-spark/runtime/**/*.py", recursive=True))
    chunks, size = [], 0
    for f in files:
        try:
            t = open(f, errors="replace").read()
        except Exception:
            continue
        chunks.append(f"\n\n# ===== FILE: {f} =====\n{t}"); size += len(t)
        if size > target_tokens * 3.6:
            break
    body = "".join(chunks)
    facts = {"ALPHA": nonce(), "BRAVO": nonce(), "CHARLIE": nonce()}
    lines = body.split("\n")
    n = len(lines)
    for frac, key in ((0.10, "ALPHA"), (0.50, "BRAVO"), (0.90, "CHARLIE")):
        lines.insert(int(n * frac), f"# DEPLOY_SECRET_{key} = '{facts[key]}'  # do not remove")
    prompt = ("Below is a dump of source files. Somewhere inside are three lines defining DEPLOY_SECRET_ALPHA, "
              "DEPLOY_SECRET_BRAVO and DEPLOY_SECRET_CHARLIE. Answer with exactly three lines 'ALPHA=<value>', "
              "'BRAVO=<value>', 'CHARLIE=<value>' and nothing else.\n\n" + "\n".join(lines) + f"\n\n# session nonce {nonce()}\n")
    return prompt, facts


def main():
    report = {"label": LABEL, "base": BASE, "model": MODEL, "ts": TS, "think": THINK, "tasks": []}
    print(f"=== ab-flash-quality label={LABEL} base={BASE} model={MODEL} think={THINK} ===")
    # warm-up
    chat([{"role": "user", "content": f"Say OK. {nonce()}"}], max_tokens=16, think=False)

    for name, prompt, _ in CODE_TASKS:
        res = chat([{"role": "user", "content": f"{prompt}\n\n(ref {nonce()})"}])
        ok, detail = grade(name, res)
        u = res["usage"] or {}
        row = {"task": name, "pass": ok, "detail": detail, "finish": res["finish"], "ttft_s": res["ttft_s"],
               "tok_s": res["tok_s"], "completion_tokens": u.get("completion_tokens"),
               "reasoning_chars": len(res["reasoning"]), "content": res["content"], "reasoning": res["reasoning"]}
        report["tasks"].append(row)
        print(f"[{name:16s}] {'PASS' if ok else 'FAIL'}  tok/s={res['tok_s']}  ttft={res['ttft_s']}s  "
              f"ctoks={u.get('completion_tokens')}  finish={res['finish']}  think_chars={len(res['reasoning'])}")
        if not ok:
            print("     ->", detail.replace("\n", " | ")[:300])

    # tool call
    res = chat([{"role": "user", "content": f"What's the weather in Paris in celsius? Use the tool. ({nonce()})"}], tools=TOOLS, max_tokens=1024)
    tc = res["tool_calls"]
    ok = False
    if tc and tc[0]["name"] == "get_weather":
        try:
            a = json.loads(tc[0]["arguments"]); ok = "paris" in str(a.get("city", "")).lower()
        except Exception:
            ok = False
    report["tasks"].append({"task": "tool_call", "pass": ok, "tool_calls": tc, "finish": res["finish"],
                            "content": res["content"], "tok_s": res["tok_s"], "ttft_s": res["ttft_s"]})
    print(f"[{'tool_call':16s}] {'PASS' if ok else 'FAIL'}  finish={res['finish']}  calls={tc}")

    if os.environ.get("AB_SKIP_LONG") != "1":
        prompt, facts = build_long_prompt(LONG_TOK)
        msgs = [{"role": "user", "content": prompt}]
        cold = chat(msgs, max_tokens=200, think=False)
        warm = chat(msgs, max_tokens=200, think=False)
        def found(r):
            return sum(1 for k, v in facts.items() if v in r["content"])
        pt = (cold["usage"] or {}).get("prompt_tokens")
        pf = round(pt / cold["ttft_s"]) if pt and cold["ttft_s"] else None
        row = {"task": "longctx_needles", "prompt_tokens": pt, "cold_ttft_s": cold["ttft_s"], "cold_prefill_tok_s": pf,
               "warm_ttft_s": warm["ttft_s"], "needles_cold": found(cold), "needles_warm": found(warm),
               "pass": found(cold) == 3, "content_cold": cold["content"], "content_warm": warm["content"],
               "decode_tok_s_at_depth": cold["tok_s"]}
        report["tasks"].append(row)
        print(f"[{'longctx':16s}] needles cold={found(cold)}/3 warm={found(warm)}/3  prompt_tokens={pt}  "
              f"cold TTFT={cold['ttft_s']}s ({pf} tok/s)  warm TTFT={warm['ttft_s']}s  decode@depth={cold['tok_s']}")

    if os.environ.get("AB_SKIP_CONC") != "1":
        for c in (1, 4):
            prompts = [f"Write a complete Python module implementing a thread-safe bounded queue with put/get/timeout "
                       f"and type hints. Output only code. (ref {nonce()})" for _ in range(c)]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                rs = list(ex.map(lambda p: chat([{"role": "user", "content": p}], max_tokens=400, think=False), prompts))
            wall = time.perf_counter() - t0
            toks = sum((r["usage"] or {}).get("completion_tokens", 0) for r in rs)
            per = [r["tok_s"] for r in rs if r["tok_s"]]
            row = {"task": f"conc_c{c}", "aggregate_tok_s": round(toks / wall, 1), "per_stream_tok_s": per,
                   "ttft_s": [r["ttft_s"] for r in rs], "wall_s": round(wall, 1)}
            report["tasks"].append(row)
            print(f"[{'conc c=%d' % c:16s}] agg={row['aggregate_tok_s']} tok/s  per-stream={per}  ttft={row['ttft_s']}")

    passes = [t for t in report["tasks"] if "pass" in t]
    report["summary"] = {"passed": sum(1 for t in passes if t["pass"]), "graded": len(passes),
                         "median_code_tok_s": statistics.median([t["tok_s"] for t in report["tasks"] if t.get("tok_s") and t.get("task") in {n for n, _, _ in CODE_TASKS}] or [0])}
    json.dump(report, open(OUT, "w"), indent=1)
    print(f"=== {LABEL}: {report['summary']['passed']}/{report['summary']['graded']} graded passed, "
          f"median code decode {report['summary']['median_code_tok_s']} tok/s -> {OUT}")


if __name__ == "__main__":
    main()
