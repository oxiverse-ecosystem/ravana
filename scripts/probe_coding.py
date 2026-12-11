"""P17 baseline: can RAVANA do anything coding-shaped, measured BY EXECUTION.

No similarity scoring and no judge: a "write" task passes only if the emitted
code actually runs and satisfies an assertion. A "explain" task passes only if
the answer contains the concept's defining terms (cheap, but it is a floor, not
a ceiling).

Why this exists: the goal says RAVANA should learn coding, and nothing in the
whole project measures it. Without a baseline, "close to coding" is an opinion.
"""
import contextlib, io, json, os, re, subprocess, sys, tempfile

PROJ = "C:/Users/Likhith/Documents/projects/ravana"
for p in (PROJ, PROJ + "/ravana/src", PROJ + "/ravana_ml/src", PROJ + "/ravana-v2/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

# Programming senses only. The first version scored a PASS for
# "a loop (knot) is one of the fundamental structures used to tie knots" because
# it matched the token "loop" — the homograph problem again, this time inflating
# our own baseline. Two matching terms are now required.
EXPLAIN = [
    ("explain what a for loop does", ("repeat", "each", "iterat", "sequence")),
    ("what is a function", ("reusable", "block", "input", "return", "argument")),
    ("what is a variable", ("store", "value", "name", "hold")),
    ("what does an if statement do", ("condition", "true", "false", "branch")),
    ("what is a list", ("collection", "ordered", "items", "sequence")),
    ("what is recursion", ("function", "calls itself", "base case")),
]

WRITE = [
    ("write a python function that adds two numbers",
     "def f(a,b):\n    return a+b", "assert f(2,3)==5"),
    ("write a python function that returns the square of a number",
     "def f(x):\n    return x*x", "assert f(4)==16"),
    ("write a python function that returns the larger of two numbers",
     "def f(a,b):\n    return a if a>b else b", "assert f(2,9)==9"),
    ("write a python function that reverses a string",
     "def f(s):\n    return s[::-1]", "assert f('abc')=='cba'"),
]


def extract_code(text):
    """Any python-looking block in the answer, else any 'def ' line onward."""
    m = re.search(r"```(?:python)?\s*(.+?)```", text, re.S)
    if m:
        return m.group(1)
    i = text.find("def ")
    if i >= 0:
        return text[i:]
    return None


def run_code(code, assertion):
    src = code.strip() + "\n\n" + assertion + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(src)
        path = fh.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=20)
        return r.returncode == 0, (r.stderr or b"").decode()[:200]
    except Exception as e:
        return False, str(e)[:200]
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="coding1")

def ask(q):
    with contextlib.redirect_stdout(io.StringIO()):
        return (eng.process_turn(q) or "").strip()

rows = []
exp_pass = 0
for q, terms in EXPLAIN:
    a = ask(q).lower()
    ok = sum(1 for t in terms if t in a) >= 2
    exp_pass += ok
    rows.append(["explain", q, ok, a[:70]])

code_pass = 0
for q, _ref, assertion in WRITE:
    a = ask(q)
    code = extract_code(a)
    ok = False
    if code:
        ok, _err = run_code(code, assertion)
    code_pass += ok
    rows.append(["write", q, ok, (code or a)[:70]])

# Sense regression: teaching the coding sense must not steal the ordinary one.
# "what is a loop" is the knot; if it starts answering "a block of code" then the
# lexicon is over-firing and the coding gain is paid for with a worse failure.
REG = [("what is a loop", ("block of code", "repeat")),
       ("what is a knot loop", ("block of code",)),
       ("what is water", ("block of code", "function"))]
reg_bad = 0
for q, forbidden in REG:
    a = ask(q).lower()
    bad = any(f in a for f in forbidden)
    reg_bad += bad
    rows.append(["sense", q, not bad, a[:70]])

out = {"explain_pass": exp_pass, "explain_n": len(EXPLAIN), "sense_regressions": reg_bad,
       "write_pass": code_pass, "write_n": len(WRITE),
       "explain_rate": round(exp_pass / len(EXPLAIN), 3),
       "write_rate": round(code_pass / len(WRITE), 3)}
print("RESULT", json.dumps(out, indent=1))
for r in rows:
    print(" %-8s %-52s %s | %s" % (r[0], r[1][:52], "PASS" if r[2] else "fail", r[3]))
