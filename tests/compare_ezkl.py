"""Compare zpoq's fixed-point outputs with ezkl's on every example model in
ezkl's repository.

    pip install ezkl
    cargo build --release -p zpoq-core --example qrun
    python3 tests/compare_ezkl.py PATH/TO/ezkl [input_scale param_scale rebase_multiplier]

Prints one line per model (exact / close / differs / errors) and writes the
details to compare_<scales>.json.
"""
import json, subprocess, glob, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
QRUN = str(ROOT / "target" / "release" / "examples" / "qrun")
ORACLE = str(ROOT / "tests" / "ezkl_oracle.py")
EZKL = sys.argv[1]
s_in, s_p, mult = sys.argv[2:5] if len(sys.argv) > 4 else ("7", "7", "1")
res = {}
for d in sorted(glob.glob(os.path.join(EZKL, "examples/onnx/*/"))):
    name = d.rstrip("/").split("/")[-1]
    m, i = d + "network.onnx", d + "input.json"
    if not (os.path.exists(m) and os.path.exists(i)) or open(m, "rb").read(40).startswith(b"version https://git-lfs"):
        continue
    def run(cmd):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=180).stdout.strip().splitlines()
            return json.loads(out[-1]) if out else {"error": "no output"}
        except subprocess.TimeoutExpired:
            return {"error": "timeout"}
        except Exception as e:
            return {"error": str(e)[:100]}
    ez = run([sys.executable, ORACLE, m, i, s_in, s_p, mult])
    pq = run([QRUN, m, i, s_in, s_p, mult])
    if "error" in ez:
        status = "ezkl-error"
    elif "error" in pq:
        status = "zpoq-error"
    else:
        a = [(o["scale"], o["values"]) for o in ez["outputs"]]
        b = [(o["scale"], o["values"]) for o in pq["outputs"]]
        if a == b:
            status = "exact"
        else:
            # how far off, in units of the last place (after aligning scales)
            diffs = []
            for (sa, va), (sb, vb) in zip(a, b):
                if len(va) != len(vb):
                    diffs.append(float("inf")); continue
                for x, y in zip(va, vb):
                    diffs.append(abs(x / 2**sa - y / 2**sb) * 2**max(sa, sb))
            status = "scale-differs" if [s for s, _ in a] != [s for s, _ in b] else "close" if max(diffs) <= 2 else "differs"
            res[name + ":detail"] = {"max_ulp": max(diffs) if diffs else None, "ez_scales": [s for s, _ in a], "pq_scales": [s for s, _ in b],
                                     "n": sum(len(v) for _, v in a), "n_diff": sum(1 for d_ in diffs if d_ > 0)}
    res[name] = {"status": status, "ez": ez.get("error"), "pq": pq.get("error")}
    print(name, status, (ez.get("error") or pq.get("error") or "")[:120].replace("\n", " "), flush=True)
json.dump(res, open(f"compare_{s_in}_{s_p}_{mult}.json", "w"), indent=1)
