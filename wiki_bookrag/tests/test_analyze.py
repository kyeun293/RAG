import json, os, subprocess, sys, tempfile
import pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp()
n = 40
gold = [f"({'ABCD'[i % 4]})" for i in range(n)]
pd.DataFrame({"prompts": ["q"] * n, "answers": gold, "source": ["law" if i % 2 else "history" for i in range(n)]}).to_csv(f"{tmp}/in.csv", index=False)
def write(path, fn):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps(fn(i)) + "\n")
def base(i):   # right on all but every 5th
    return {"question_id": f"row-{i+1:04d}", "letter": "ABCD"[i % 4] if i % 5 else "ABCD"[(i + 1) % 4]}
def rag(i):    # breaks questions 0..5 that base had right, low retrieval score there
    right = "ABCD"[i % 4]
    letter = right if (i % 5 == 0 or i > 8) else "ABCD"[(i + 1) % 4]
    best = 0.2 if i <= 8 else 0.6
    return {"question_id": f"row-{i+1:04d}", "letter": letter, "trace": {"plan": {"domains": ["Law"]}, "best_text": best,
            "nodes": [{"id": "1-000", "domain": "Law", "title": "Contract law", "text": best, "graph": 0}]}}
write(f"{tmp}/b.jsonl", base); write(f"{tmp}/r.jsonl", rag)
out = subprocess.run([sys.executable, os.path.join(HERE, "analyze_logs.py"), "--input", f"{tmp}/in.csv",
                      "--base", f"{tmp}/b.jsonl", "--rag", f"{tmp}/r.jsonl"], capture_output=True, text=True, encoding="utf-8")
print(out.stdout[-2500:], out.stderr[-800:])
assert out.returncode == 0 and "McNemar" in out.stdout and "gate simulation" in out.stdout and "Contract law" in out.stdout
print("analyze ok")
