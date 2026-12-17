"""Brain-inspired natural-language code learning, schema abstraction, and synthesis.

Cognitive Neuroscience & Psycholinguistics Grounding
--------------------------------------------------
1. Language Front-End (Liu, Wilson & Bedny 2024; Prat et al. 2020):
   Parses natural-language coding requests into a structured `NLGoalSpec`
   (kind, arity, inferred parameter types/names, action/object concepts)
   using closed-class grammatical cues (determiners, numerals, prepositions,
   wh/imperative frames) rather than per-task lookup tables.

2. Multiple-Demand (MD) Programming Plans / Schemas (Ivanova et al. 2020;
   Soloway & Ehrlich 1984; Romero 1999):
   Code is stored not merely as raw token edges, but as slot-bearing
   `ProgramSchema` objects — alpha-renamed AST templates paired with
   inferred parameter/return types, structural operators, and semantic
   concept hints extracted from function names, docstrings, and prose.

3. Dual-Process Synthesis & Basal Ganglia Gating (ACT-R / Soar):
   - System 1 (Procedural/Schema Retrieval): Retrieves matching learned
     `ProgramSchema`s via lexical stem + GloVe distributional cosine
     similarity + arity/type compatibility.
   - System 2 (Compositional AST Search): When no learned schema matches
     (e.g., cold start or novel combination), composes candidate ASTs over
     the notional machine's primitive operators and induced loop/filter/map
     shapes, ranked by distributional semantic alignment.

4. Notional Machine Verification, Impasse-Repair & Chunking (du Boulay 1986;
   Sorva 2013; Tucker et al. 2024; Laird, Rosenbloom & Newell 1986):
   Candidates are verified by execution in an isolated subprocess oracle
   (`code_sandbox.run_snippet`) against spec-derived sanity inputs and
   postconditions. Passing syntheses are compiled/chunked into
   `CodeSchemaMemory` so RAVANA improves continually over time.
"""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

from ravana.language.code_sandbox import run_snippet


# ── Closed-class grammatical vocabulary (allowed by AGENTS.md) ──────────────

_STOPWORDS = frozenset({
    "a", "an", "the", "that", "which", "who", "to", "for", "of", "in", "on",
    "with", "by", "from", "and", "or", "is", "are", "be", "can", "could",
    "would", "should", "will", "please", "me", "you", "it", "its", "this",
    "write", "create", "make", "generate", "code", "implement", "build",
    "define", "give", "show", "python", "py", "function", "method", "program",
    "script", "def", "routine", "called", "named", "takes", "take", "accepts",
    "accept", "given", "returns", "return", "outputs", "output", "computes",
    "compute", "calculates", "calculate", "finds", "find", "checks", "check",
    "determines", "determine", "if", "whether",
})

_NUMERAL_ARITY: Dict[str, int] = {
    "a": 1, "an": 1, "one": 1, "single": 1, "1": 1,
    "two": 2, "pair": 2, "both": 2, "2": 2,
    "three": 3, "3": 3,
}

_TYPE_NOUNS: Dict[str, str] = {
    "number": "number", "numbers": "number", "num": "number", "nums": "number",
    "integer": "number", "integers": "number", "int": "number", "ints": "number",
    "float": "number", "floats": "number", "digit": "number", "digits": "number",
    "value": "number", "values": "number",
    "string": "string", "strings": "string", "str": "string", "word": "string",
    "words": "string", "text": "string", "sentence": "string", "char": "string",
    "character": "string", "characters": "string",
    "list": "list", "lists": "list", "array": "list", "arrays": "list",
    "sequence": "list", "sequences": "list", "items": "list", "elements": "list",
    "collection": "list",
}

_DEFAULT_PARAM_NAMES: Dict[str, List[str]] = {
    "number": ["a", "b", "c"],
    "string": ["s", "t", "u"],
    "list": ["xs", "ys", "zs"],
    "any": ["x", "y", "z"],
}


_SIGNATURE_WORDS = frozenset(_NUMERAL_ARITY.keys()) | frozenset(_TYPE_NOUNS.keys())


def _stem(word: str) -> str:
    """Lightweight morphological stemmer for English verbs/nouns."""
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxzho":
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("er") and len(w) > 4:
        return w[:-2]
    if w.endswith("est") and len(w) > 5:
        return w[:-3]
    return w


def _split_ident(name: str) -> List[str]:
    """Split snake_case and camelCase identifiers into lowercase tokens."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    parts = re.findall(r"[A-Za-z]+", s)
    return [p.lower() for p in parts if len(p) > 1]


def _cosine(a: Any, b: Any) -> float:
    if a is None or b is None or np is None:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _has_lexical_match(goal_tokens: Sequence[str], target_concepts: Sequence[str]) -> bool:
    g_raw = {t.lower() for t in goal_tokens if t}
    t_raw = {c.lower() for c in target_concepts if c}
    if g_raw & t_raw:
        return True
    g_stems = {_stem(t) for t in g_raw}
    t_stems = {_stem(c) for c in t_raw}
    return bool(g_stems & t_stems)


def _semantic_similarity(
    goal_tokens: Sequence[str],
    target_concepts: Sequence[str],
    glove_fn: Optional[Callable[[str], Any]] = None,
) -> float:
    """Compute similarity between goal action tokens and target concepts.

    Combines exact/stem lexical overlap with GloVe distributional cosine
    similarity so OOV synonyms (e.g., 'sum'~'add', 'bigger'~'larger',
    'backwards'~'reverse') generalize without hardcoded synonym tables.
    """
    if not goal_tokens or not target_concepts:
        return 0.0
    g_raw = [t.lower() for t in goal_tokens if t]
    g_stems = {_stem(t) for t in g_raw}
    t_raw = [c.lower() for c in target_concepts if c]
    t_stems = {_stem(c) for c in t_raw}

    # 1. Exact & stem overlap
    exact_hits = len(set(g_raw) & set(t_raw))
    stem_hits = len(g_stems & t_stems)
    lex_score = 0.0
    if exact_hits > 0:
        lex_score = 0.85 + 0.15 * min(1.0, exact_hits / max(1, len(t_raw)))
    elif stem_hits > 0:
        lex_score = 0.78 + 0.12 * min(1.0, stem_hits / max(1, len(t_raw)))

    # 2. GloVe distributional cosine similarity (max pairwise alignment)
    dist_score = 0.0
    if glove_fn is not None and np is not None:
        g_vecs = []
        for tok in g_raw:
            v = glove_fn(tok)
            if v is None:
                v = glove_fn(_stem(tok))
            if v is not None:
                g_vecs.append(v)
        t_vecs = []
        for c in t_raw:
            v = glove_fn(c)
            if v is None:
                v = glove_fn(_stem(c))
            if v is not None:
                t_vecs.append(v)
        if g_vecs and t_vecs:
            best_pair = 0.0
            for gv in g_vecs:
                for tv in t_vecs:
                    sim = _cosine(gv, tv)
                    if sim > best_pair:
                        best_pair = sim
            # Also mean-pool alignment for multi-word concepts
            g_mean = np.mean(g_vecs, axis=0)
            t_mean = np.mean(t_vecs, axis=0)
            mean_sim = _cosine(g_mean, t_mean)
            dist_score = max(0.0, 0.75 * best_pair + 0.25 * mean_sim)

    return max(lex_score, dist_score)


# ── ProgramSchema & Abstraction (Soloway & Ehrlich 1984) ────────────────────

@dataclass
class ProgramSchema:
    """Slot-bearing programming plan abstracted from a verified function."""

    schema_id: str
    name_hints: List[str]
    arity: int
    param_types: List[str]
    return_type: str
    ast_template: str  # body source using canonical params _p0, _p1, ...
    ops: Tuple[str, ...] = ()
    verified_examples: List[Tuple[List[Any], Any]] = field(default_factory=list)
    success_count: int = 1
    fail_count: int = 0
    source: str = "taught"

    def instantiate(
        self,
        fn_name: str = "f",
        param_names: Optional[List[str]] = None,
    ) -> str:
        """Bind parameter slots and emit valid Python function source."""
        names = list(param_names or [])
        while len(names) < self.arity:
            ptype = self.param_types[len(names)] if len(names) < len(self.param_types) else "any"
            pool = _DEFAULT_PARAM_NAMES.get(ptype, _DEFAULT_PARAM_NAMES["any"])
            cand = pool[len(names) % len(pool)]
            if cand in names:
                cand = f"p{len(names)}"
            names.append(cand)
        names = names[: self.arity]

        mapping = {f"_p{i}": names[i] for i in range(self.arity)}
        body = self.ast_template
        try:
            tree = ast.parse(body)

            class _Renamer(ast.NodeTransformer):
                def visit_Name(self, node: ast.Name) -> ast.AST:
                    if node.id in mapping:
                        node.id = mapping[node.id]
                    return node

            tree = _Renamer().visit(tree)
            ast.fix_missing_locations(tree)
            rendered_body = ast.unparse(tree)
        except Exception:
            rendered_body = body
            for k, v in mapping.items():
                rendered_body = re.sub(rf"\b{re.escape(k)}\b", v, rendered_body)

        indented = "\n".join("    " + ln for ln in rendered_body.splitlines() if ln.strip())
        if not indented:
            indented = "    pass"
        return f"def {fn_name}({', '.join(names)}):\n{indented}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "name_hints": list(self.name_hints),
            "arity": self.arity,
            "param_types": list(self.param_types),
            "return_type": self.return_type,
            "ast_template": self.ast_template,
            "ops": list(self.ops),
            "verified_examples": list(self.verified_examples),
            "success_count": self.success_count,
            "fail_count": self.fail_count,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProgramSchema":
        return cls(
            schema_id=str(data["schema_id"]),
            name_hints=list(data.get("name_hints", [])),
            arity=int(data.get("arity", 0)),
            param_types=list(data.get("param_types", [])),
            return_type=str(data.get("return_type", "any")),
            ast_template=str(data.get("ast_template", "pass")),
            ops=tuple(data.get("ops", ())),
            verified_examples=list(data.get("verified_examples", [])),
            success_count=int(data.get("success_count", 1)),
            fail_count=int(data.get("fail_count", 0)),
            source=str(data.get("source", "taught")),
        )


def _infer_param_types_and_ops(
    fn: ast.FunctionDef, param_names: List[str]
) -> Tuple[List[str], str, Tuple[str, ...]]:
    """Infer parameter types, return type, and structural ops from AST."""
    ptypes = {p: "any" for p in param_names}
    ops: List[str] = []
    ret_type = "any"

    for node in ast.walk(fn):
        if isinstance(node, ast.BinOp):
            ops.append(f"BinOp:{type(node.op).__name__}")
            if isinstance(node.op, (ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
                for child in ast.walk(node):
                    if isinstance(child, ast.Name) and child.id in ptypes and ptypes[child.id] == "any":
                        ptypes[child.id] = "number"
                ret_type = "number"
        elif isinstance(node, ast.Compare):
            for op in node.ops:
                ops.append(f"Compare:{type(op).__name__}")
        elif isinstance(node, ast.For):
            ops.append("For")
            if isinstance(node.iter, ast.Name) and node.iter.id in ptypes:
                ptypes[node.iter.id] = "list"
        elif isinstance(node, ast.While):
            ops.append("While")
        elif isinstance(node, ast.If):
            ops.append("If")
        elif isinstance(node, ast.IfExp):
            ops.append("IfExp")
        elif isinstance(node, ast.ListComp):
            ops.append("ListComp")
            ret_type = "list"
        elif isinstance(node, ast.Subscript):
            ops.append("Subscript")
            if isinstance(node.slice, ast.Slice) and isinstance(node.value, ast.Name):
                if node.value.id in ptypes and ptypes[node.value.id] == "any":
                    ptypes[node.value.id] = "string"
        elif isinstance(node, ast.Call):
            cname = getattr(node.func, "attr", "") or getattr(node.func, "id", "")
            if cname:
                ops.append(f"Call:{cname}")
            if cname in ("upper", "lower", "strip", "split", "replace"):
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    nm = node.func.value.id
                    if nm in ptypes:
                        ptypes[nm] = "string"
                ret_type = "string"
            elif cname in ("sum", "len", "abs"):
                ret_type = "number"

    return [ptypes[p] for p in param_names], ret_type, tuple(dict.fromkeys(ops))


def abstract_function_to_schema(
    src: str,
    context_prose: str = "",
    source: str = "taught",
) -> Optional[ProgramSchema]:
    """Abstract a concrete Python function into a slot-bearing ProgramSchema."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        return None
    fn = fns[-1]
    params = [a.arg for a in fn.args.args]
    param_types, ret_type, ops = _infer_param_types_and_ops(fn, params)

    # Strip docstring from body before templating
    body_stmts = list(fn.body)
    doc = ast.get_docstring(fn)
    if (
        doc is not None
        and body_stmts
        and isinstance(body_stmts[0], ast.Expr)
        and isinstance(body_stmts[0].value, ast.Constant)
    ):
        body_stmts = body_stmts[1:]
    if not body_stmts:
        return None

    mapping = {p: f"_p{i}" for i, p in enumerate(params)}

    class _AlphaRenamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in mapping:
                node.id = mapping[node.id]
            return node

    mod = ast.Module(body=body_stmts, type_ignores=[])
    mod = _AlphaRenamer().visit(mod)
    ast.fix_missing_locations(mod)
    template = ast.unparse(mod)

    # Semantic hints from name + docstring + prose
    hints: List[str] = []
    hints.extend(_split_ident(fn.name))
    for text_chunk in (doc or "", context_prose or ""):
        for tok in re.findall(r"[A-Za-z]+", text_chunk.lower()):
            if len(tok) > 1 and tok not in _STOPWORDS and tok not in _SIGNATURE_WORDS:
                hints.append(tok)
    hints = list(dict.fromkeys(hints))

    sid = hashlib.sha1(f"{len(params)}:{template}".encode("utf-8")).hexdigest()[:12]
    return ProgramSchema(
        schema_id=sid,
        name_hints=hints,
        arity=len(params),
        param_types=param_types,
        return_type=ret_type,
        ast_template=template,
        ops=ops,
        source=source,
    )


# ── Language Front-End: NL Goal Parser ──────────────────────────────────────

@dataclass
class NLGoalSpec:
    """Structured coding goal parsed from a natural-language specification."""

    raw_text: str
    kind: str  # "function" | "class"
    explicit_name: Optional[str]
    arity: Optional[int]
    param_types: List[str]
    param_names: List[str]
    action_tokens: List[str]
    examples: List[Tuple[Tuple[Any, ...], Any]] = field(default_factory=list)


_GEN_VERB_RE = re.compile(
    r"\b(?:write|create|make|generate|code|implement|build|define|give me|show me)\b",
    re.IGNORECASE,
)
_EXPLAIN_ONLY_RE = re.compile(
    r"^\s*(?:what\s+is|what\s+are|what\s+does|explain|describe|tell\s+me\s+about)\b",
    re.IGNORECASE,
)
_CODE_NOUN_RE = re.compile(
    r"\b(?:function|method|def|program|script|class|code|python)\b",
    re.IGNORECASE,
)


def parse_nl_code_goal(text: str) -> Optional[NLGoalSpec]:
    """Parse a natural-language request to write code into an `NLGoalSpec`.

    Returns None for definitional/explanatory questions ('what is a function')
    or non-coding chat so ordinary dialogue and ProgrammingLexicon are untouched.
    """
    if not text or not text.strip():
        return None
    low = " ".join(text.lower().split())
    if _EXPLAIN_ONLY_RE.match(low):
        return None
    if not (_GEN_VERB_RE.search(low) and _CODE_NOUN_RE.search(low)):
        return None

    kind = "class" if re.search(r"\bclass\b", low) else "function"

    explicit_name = None
    m_name = re.search(r"\b(?:called|named)\s+([A-Za-z_][A-Za-z0-9_]*)", text)
    if m_name:
        explicit_name = m_name.group(1)

    # Infer arity & parameter types from closed-class NP cues
    arity: Optional[int] = None
    param_types: List[str] = []

    # Check "<numeral> <type_noun>" e.g. "two numbers", "a string", "a list of numbers"
    m_np = re.search(
        r"\b(a|an|one|single|two|pair of|three|1|2|3)\s+"
        r"(?:([a-z]+)\s+)?(numbers?|integers?|ints?|floats?|strings?|words?|text|sentences?|lists?|arrays?|sequences?|items?|elements?|values?)\b",
        low,
    )
    if m_np:
        num_tok = m_np.group(1).split()[0]
        noun_tok = m_np.group(3)
        arity = _NUMERAL_ARITY.get(num_tok, 1)
        inferred_t = _TYPE_NOUNS.get(noun_tok, "any")
        param_types = [inferred_t] * arity
    elif re.search(r"\b(list|array|sequence)\b", low):
        arity = 1
        param_types = ["list"]
    elif re.search(r"\b(string|word|sentence|text)\b", low):
        arity = 1
        param_types = ["string"]
    elif re.search(r"\b(?:converts?|turns?|maps?|changes?)\s+[a-z]+\s+to\s+[a-z]+\b", low):
        arity = 1
        param_types = ["number"]

    # Check for second argument cue: "a list and a number/target"
    m_two = re.search(
        r"\b(?:a|an)\s+(list|array|string|number)\s+and\s+(?:a|an)\s+(number|integer|string|value|target|item|element)\b",
        low,
    )
    if m_two:
        t1 = _TYPE_NOUNS.get(m_two.group(1), "any")
        t2 = _TYPE_NOUNS.get(m_two.group(2), "any")
        arity = 2
        param_types = [t1, t2]

    param_names: List[str] = []
    for i, t in enumerate(param_types):
        pool = _DEFAULT_PARAM_NAMES.get(t, _DEFAULT_PARAM_NAMES["any"])
        cand = pool[i % len(pool)]
        if cand in param_names:
            cand = f"p{i}"
        param_names.append(cand)

    # Extract action/object tokens from the predicate
    # Strip the leading "write a python function that/to..." framing if present
    pred_part = re.sub(
        r"^.*?\b(?:function|method|def|program|script|class|code)\b(?:\s+(?:called|named)\s+\w+)?\s*(?:that|which|to|for)?\s*",
        "",
        low,
        count=1,
    )
    if not pred_part.strip():
        pred_part = low
    raw_words = re.findall(r"[a-z]+", pred_part)
    action_tokens = [
        w for w in raw_words
        if len(w) > 1 and w not in _STOPWORDS and w not in _SIGNATURE_WORDS
    ]
    if not action_tokens:
        action_tokens = [
            w for w in re.findall(r"[a-z]+", low)
            if len(w) > 1 and w not in _STOPWORDS and w not in _SIGNATURE_WORDS
        ]

    return NLGoalSpec(
        raw_text=text,
        kind=kind,
        explicit_name=explicit_name,
        arity=arity,
        param_types=param_types,
        param_names=param_names,
        action_tokens=action_tokens,
    )


# ── Notional Machine Primitives (System 2 Compositional Search Space) ───────

@dataclass(frozen=True)
class _PrimitiveOp:
    op_id: str
    arity: int
    param_types: Tuple[str, ...]
    return_type: str
    concepts: Tuple[str, ...]
    body_template: str  # uses _p0, _p1
    postcondition: str  # "numeric" | "extremum_max" | "extremum_min" | "reverse_str" | "bool" | "list" | "str"


_PRIMITIVE_OPS: Tuple[_PrimitiveOp, ...] = (
    # Binary numeric
    _PrimitiveOp("bin_add", 2, ("number", "number"), "number",
                 ("add", "sum", "plus", "total", "combine", "addition"),
                 "return _p0 + _p1", "numeric"),
    _PrimitiveOp("bin_sub", 2, ("number", "number"), "number",
                 ("subtract", "difference", "minus", "subtracting"),
                 "return _p0 - _p1", "numeric"),
    _PrimitiveOp("bin_mul", 2, ("number", "number"), "number",
                 ("multiply", "product", "times", "multiplication"),
                 "return _p0 * _p1", "numeric"),
    _PrimitiveOp("bin_div", 2, ("number", "number"), "number",
                 ("divide", "quotient", "division"),
                 "return _p0 / _p1 if _p1 != 0 else 0", "numeric"),
    _PrimitiveOp("bin_mod", 2, ("number", "number"), "number",
                 ("modulo", "remainder", "mod"),
                 "return _p0 % _p1 if _p1 != 0 else 0", "numeric"),
    _PrimitiveOp("bin_pow", 2, ("number", "number"), "number",
                 ("power", "exponent", "raise"),
                 "return _p0 ** _p1", "numeric"),
    _PrimitiveOp("bin_max", 2, ("number", "number"), "number",
                 ("larger", "largest", "greater", "greatest", "maximum", "max", "bigger", "biggest"),
                 "return _p0 if _p0 > _p1 else _p1", "extremum_max"),
    _PrimitiveOp("bin_min", 2, ("number", "number"), "number",
                 ("smaller", "smallest", "less", "least", "minimum", "min", "tinier"),
                 "return _p0 if _p0 < _p1 else _p1", "extremum_min"),
    _PrimitiveOp("bin_avg", 2, ("number", "number"), "number",
                 ("average", "mean", "midpoint"),
                 "return (_p0 + _p1) / 2", "numeric"),
    # Unary numeric
    _PrimitiveOp("un_square", 1, ("number",), "number",
                 ("square", "squared"),
                 "return _p0 * _p0", "numeric"),
    _PrimitiveOp("un_cube", 1, ("number",), "number",
                 ("cube", "cubed"),
                 "return _p0 * _p0 * _p0", "numeric"),
    _PrimitiveOp("un_double", 1, ("number",), "number",
                 ("double", "twice"),
                 "return _p0 * 2", "numeric"),
    _PrimitiveOp("un_abs", 1, ("number",), "number",
                 ("absolute", "magnitude"),
                 "return abs(_p0)", "numeric"),
    _PrimitiveOp("un_even", 1, ("number",), "bool",
                 ("even",),
                 "return _p0 % 2 == 0", "bool"),
    _PrimitiveOp("un_odd", 1, ("number",), "bool",
                 ("odd",),
                 "return _p0 % 2 != 0", "bool"),
    _PrimitiveOp("un_positive", 1, ("number",), "bool",
                 ("positive",),
                 "return _p0 > 0", "bool"),
    _PrimitiveOp("un_factorial", 1, ("number",), "number",
                 ("factorial",),
                 "acc = 1\nfor i in range(1, _p0 + 1):\n    acc *= i\nreturn acc", "numeric"),
    _PrimitiveOp("un_fibonacci", 1, ("number",), "number",
                 ("fibonacci", "fib"),
                 "curr, nxt = 0, 1\nfor _ in range(_p0):\n    curr, nxt = nxt, curr + nxt\nreturn curr", "numeric"),
    _PrimitiveOp("un_prime", 1, ("number",), "bool",
                 ("prime",),
                 "if _p0 < 2:\n    return False\nfor i in range(2, int(_p0 ** 0.5) + 1):\n    if _p0 % i == 0:\n        return False\nreturn True", "bool"),
    # Unary string
    _PrimitiveOp("str_reverse", 1, ("string",), "string",
                 ("reverse", "reversed", "backward", "backwards", "invert", "flip"),
                 "return _p0[::-1]", "reverse_str"),
    _PrimitiveOp("str_upper", 1, ("string",), "string",
                 ("uppercase", "upper", "capitalize"),
                 "return _p0.upper()", "str"),
    _PrimitiveOp("str_lower", 1, ("string",), "string",
                 ("lowercase", "lower"),
                 "return _p0.lower()", "str"),
    _PrimitiveOp("str_len", 1, ("string",), "number",
                 ("length", "count", "size", "characters"),
                 "return len(_p0)", "numeric"),
    _PrimitiveOp("str_palindrome", 1, ("string",), "bool",
                 ("palindrome",),
                 "return _p0 == _p0[::-1]", "bool"),
    _PrimitiveOp("str_vowels", 1, ("string",), "number",
                 ("vowel", "vowels"),
                 "return sum(1 for ch in _p0.lower() if ch in 'aeiou')", "numeric"),
    # Binary string
    _PrimitiveOp("str_concat", 2, ("string", "string"), "string",
                 ("concatenate", "join", "combine", "append"),
                 "return _p0 + _p1", "str"),
    # Unary list (non-compositional basics)
    _PrimitiveOp("list_sort", 1, ("list",), "list",
                 ("sort", "sorted", "order", "ascending"),
                 "return sorted(_p0)", "list"),
    _PrimitiveOp("list_reverse", 1, ("list",), "list",
                 ("reverse", "reversed", "backward"),
                 "return _p0[::-1]", "list"),
    _PrimitiveOp("list_unique", 1, ("list",), "list",
                 ("unique", "distinct", "deduplicate", "duplicates"),
                 "return list(dict.fromkeys(_p0))", "list"),
    _PrimitiveOp("list_avg", 1, ("list",), "number",
                 ("average", "mean"),
                 "return sum(_p0) / len(_p0) if _p0 else 0", "numeric"),
    # Binary list
    _PrimitiveOp("list_contains", 2, ("list", "any"), "bool",
                 ("contains", "includes", "search", "present"),
                 "return _p1 in _p0", "bool"),
)

# Compositional list fold/filter/map dimensions (generalizing program_induction.py + pbe.py)
_LIST_FILTERS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("none", (), ""),
    ("even", ("even", "evens"), "x % 2 == 0"),
    ("odd", ("odd", "odds"), "x % 2 != 0"),
    ("pos", ("positive", "positives"), "x > 0"),
    ("neg", ("negative", "negatives"), "x < 0"),
)
_LIST_MAPS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("none", (), "x"),
    ("square", ("square", "squares", "squared"), "x * x"),
    ("double", ("double", "doubled", "twice"), "x * 2"),
    ("abs", ("absolute",), "abs(x)"),
)
_LIST_AGGS: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    ("sum", ("sum", "total", "add"), "return sum([{m} for x in _p0{f}])", "numeric"),
    ("count", ("count", "length", "many", "number"), "return len([{m} for x in _p0{f}])", "numeric"),
    ("max", ("max", "maximum", "largest", "biggest"), "vals = [{m} for x in _p0{f}]\nreturn max(vals) if vals else 0", "numeric"),
    ("min", ("min", "minimum", "smallest"), "vals = [{m} for x in _p0{f}]\nreturn min(vals) if vals else 0", "numeric"),
    ("list", ("filter", "keep", "only", "find", "get", "return"), "return [{m} for x in _p0{f}]", "list"),
)


# ── Execution Oracle Verification (Notional Machine) ────────────────────────

def _sample_inputs_for(param_types: Sequence[str], arity: int) -> Tuple[Any, ...]:
    vals: List[Any] = []
    for i in range(arity):
        t = param_types[i] if i < len(param_types) else "number"
        if t == "string":
            vals.append("abc" if i == 0 else "xyz")
        elif t == "list":
            vals.append([1, 2, 3, 4])
        else:
            vals.append(2 + i)  # 2, 3, 4
    return tuple(vals)


def verify_candidate_execution(
    src: str,
    fn_name: str,
    param_types: Sequence[str],
    arity: int,
    postcondition: str = "",
    examples: Sequence[Tuple[Tuple[Any, ...], Any]] = (),
) -> Tuple[bool, List[Tuple[List[Any], Any]]]:
    """Run candidate code in the isolated child-process sandbox and check sanity."""
    try:
        ast.parse(src)
    except SyntaxError:
        return False, []

    test_cases: List[Tuple[Tuple[Any, ...], Optional[Any]]] = []
    for args, want in examples:
        test_cases.append((tuple(args), want))
    if not test_cases:
        sample = _sample_inputs_for(param_types, arity)
        test_cases.append((sample, None))

    harness_lines = [src, "", "import json as _json", "_results = []"]
    for idx, (args, _want) in enumerate(test_cases):
        args_repr = ", ".join(repr(a) for a in args)
        harness_lines.append(f"_r{idx} = {fn_name}({args_repr})")
        harness_lines.append(f"_results.append(_r{idx})")
    harness_lines.append("print(_json.dumps(_results))")
    program = "\n".join(harness_lines)

    res = run_snippet(program, timeout=5)
    if not res.get("ok"):
        return False, []

    import json
    try:
        outputs = json.loads((res.get("stdout") or "").strip().splitlines()[-1])
    except Exception:
        return False, []

    recorded: List[Tuple[List[Any], Any]] = []
    for (args, want), got in zip(test_cases, outputs):
        if want is not None and got != want:
            return False, []
        if postcondition == "extremum_max" and len(args) >= 2:
            if got != max(args):
                return False, []
        elif postcondition == "extremum_min" and len(args) >= 2:
            if got != min(args):
                return False, []
        elif postcondition == "reverse_str" and len(args) == 1 and isinstance(args[0], str):
            if not isinstance(got, str) or got != args[0][::-1]:
                return False, []
        elif postcondition == "bool":
            if not isinstance(got, bool):
                return False, []
        elif postcondition == "numeric":
            if not isinstance(got, (int, float)) or isinstance(got, bool):
                return False, []
        elif postcondition == "list":
            if not isinstance(got, list):
                return False, []
        elif postcondition == "str":
            if not isinstance(got, str):
                return False, []
        recorded.append((list(args), got))

    return True, recorded


# ── CodeSchemaMemory: Continual Learning & Dual-Process Synthesis ───────────

class CodeSchemaMemory:
    """Stores, retrieves, synthesizes, verifies, and chunks `ProgramSchema`s."""

    def __init__(self) -> None:
        self.schemas: Dict[str, ProgramSchema] = {}
        # Basal ganglia / ACC adaptive gating stats per op_id or schema_id:
        # {"wins": int, "losses": int, "neg_tokens": List[List[str]]}
        self.op_stats: Dict[str, Dict[str, Any]] = {}

    def record_feedback(
        self,
        op_or_schema_id: str,
        goal_tokens: Sequence[str],
        positive: bool,
    ) -> None:
        """Update striatal utility & contrastive negative exclusions from feedback."""
        if not op_or_schema_id:
            return
        st = self.op_stats.setdefault(
            op_or_schema_id, {"wins": 0, "losses": 0, "neg_tokens": []}
        )
        if positive:
            st["wins"] = int(st.get("wins", 0)) + 1
            if op_or_schema_id in self.schemas:
                self.schemas[op_or_schema_id].success_count += 1
        else:
            st["losses"] = int(st.get("losses", 0)) + 1
            toks = [t.lower() for t in goal_tokens if t]
            if toks and toks not in st["neg_tokens"]:
                st["neg_tokens"].append(toks)
                if len(st["neg_tokens"]) > 32:
                    st["neg_tokens"] = st["neg_tokens"][-32:]
            if op_or_schema_id in self.schemas:
                self.schemas[op_or_schema_id].fail_count += 1

    def _effective_sim_floor(
        self,
        key: str,
        has_lex: bool,
        goal_arity: Optional[int],
        cand_arity: int,
    ) -> float:
        """ACC-DDM adaptive decision threshold.

        Distributional-only matches require higher evidence than lexical/stem
        matches, and missing arity on a binary operator raises caution further.
        Wins lower the threshold slightly (skill learning); losses raise it.
        """
        base = 0.42 if has_lex else 0.62
        if not has_lex and goal_arity is None and cand_arity >= 2:
            base += 0.08
        st = self.op_stats.get(key) or {}
        wins = int(st.get("wins", 0))
        losses = int(st.get("losses", 0))
        adj = min(0.22, 0.08 * losses) - min(0.10, 0.02 * wins)
        return max(0.42, min(0.85, base + adj))

    def _is_negatively_excluded(
        self,
        key: str,
        goal_tokens: Sequence[str],
        glove_fn: Optional[Callable[[str], Any]] = None,
    ) -> bool:
        st = self.op_stats.get(key) or {}
        for neg in st.get("neg_tokens", []):
            if _semantic_similarity(goal_tokens, neg, glove_fn=glove_fn) >= 0.72:
                return True
        return False

    def learn_from_code(
        self,
        code: str,
        context_prose: str = "",
        source: str = "taught",
    ) -> int:
        """Extract and store ProgramSchemas for every function in `code`."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return 0
        added = 0
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            fn_src = ast.unparse(node)
            schema = abstract_function_to_schema(fn_src, context_prose=context_prose, source=source)
            if schema is None:
                continue
            if schema.schema_id in self.schemas:
                existing = self.schemas[schema.schema_id]
                for h in schema.name_hints:
                    if h not in existing.name_hints:
                        existing.name_hints.append(h)
                existing.success_count += 1
            else:
                self.schemas[schema.schema_id] = schema
                added += 1
        return added

    def retrieve_schemas(
        self,
        goal: NLGoalSpec,
        glove_fn: Optional[Callable[[str], Any]] = None,
        top_k: int = 3,
    ) -> List[Tuple[float, ProgramSchema]]:
        """System 1: rank learned schemas against `NLGoalSpec`."""
        scored: List[Tuple[float, ProgramSchema]] = []
        for sc in self.schemas.values():
            if self._is_negatively_excluded(sc.schema_id, goal.action_tokens, glove_fn=glove_fn):
                continue
            sim = _semantic_similarity(goal.action_tokens, sc.name_hints, glove_fn=glove_fn)
            if sim < 0.35:
                continue
            score = sim
            if sim < 0.68:
                continue
            if goal.arity is not None:
                if sc.arity == goal.arity:
                    score += 0.15
                else:
                    score -= 0.25
            if goal.param_types and sc.param_types:
                matches = sum(
                    1 for gt, st in zip(goal.param_types, sc.param_types)
                    if gt == st or gt == "any" or st == "any"
                )
                score += 0.10 * (matches / max(1, len(goal.param_types)))
            # Experience bonus (ACT-R utility / base-level activation)
            score += min(0.08, 0.02 * (sc.success_count - sc.fail_count))
            scored.append((score, sc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def _synthesize_system2(
        self,
        goal: NLGoalSpec,
        glove_fn: Optional[Callable[[str], Any]] = None,
    ) -> List[Tuple[float, ProgramSchema, str]]:
        """System 2: rank primitive operators and compositional list plans."""
        candidates: List[Tuple[float, ProgramSchema, str]] = []

        # 1. Primitive notional-machine operators
        for op in _PRIMITIVE_OPS:
            if self._is_negatively_excluded(op.op_id, goal.action_tokens, glove_fn=glove_fn):
                continue
            sim = _semantic_similarity(goal.action_tokens, op.concepts, glove_fn=glove_fn)
            has_lex = _has_lexical_match(goal.action_tokens, op.concepts)
            floor = self._effective_sim_floor(op.op_id, has_lex, goal.arity, op.arity)
            if sim < floor:
                continue
            score = sim
            if goal.arity is not None:
                if op.arity == goal.arity:
                    score += 0.18
                else:
                    score -= 0.25
            if goal.param_types:
                matches = sum(
                    1 for gt, ot in zip(goal.param_types, op.param_types)
                    if gt == ot or gt == "any" or ot == "any"
                )
                mismatches = sum(
                    1 for gt, ot in zip(goal.param_types, op.param_types)
                    if gt != ot and gt != "any" and ot != "any"
                )
                score += 0.12 * (matches / max(1, len(goal.param_types)))
                score -= 0.30 * (mismatches / max(1, len(goal.param_types)))
            sid = hashlib.sha1(f"prim:{op.op_id}".encode("utf-8")).hexdigest()[:12]
            sc = ProgramSchema(
                schema_id=sid,
                name_hints=list(dict.fromkeys(list(goal.action_tokens) + list(op.concepts))),
                arity=op.arity,
                param_types=list(op.param_types),
                return_type=op.return_type,
                ast_template=op.body_template,
                ops=(op.op_id,),
                source="chunked",
            )
            candidates.append((score, sc, op.postcondition))

        # 2. Compositional list filter x map x aggregate
        if not goal.param_types or "list" in goal.param_types or goal.arity in (None, 1):
            best_f = max(
                ((_semantic_similarity(goal.action_tokens, fc, glove_fn), fid, fcond)
                 for fid, fc, fcond in _LIST_FILTERS if fc),
                key=lambda x: x[0],
                default=(0.0, "none", ""),
            )
            best_m = max(
                ((_semantic_similarity(goal.action_tokens, mc, glove_fn), mid, mexpr)
                 for mid, mc, mexpr in _LIST_MAPS if mc),
                key=lambda x: x[0],
                default=(0.0, "none", "x"),
            )
            best_a = max(
                ((_semantic_similarity(goal.action_tokens, ac, glove_fn), aid, atpl, art)
                 for aid, ac, atpl, art in _LIST_AGGS),
                key=lambda x: x[0],
                default=(0.0, "sum", "", "numeric"),
            )
            f_sim, f_id, f_cond = (best_f if best_f[0] >= 0.65 else (0.0, "none", ""))
            m_sim, m_id, m_expr = (best_m if best_m[0] >= 0.65 else (0.0, "none", "x"))
            a_sim, a_id, a_tpl, a_rt = best_a
            if a_sim >= 0.55 and (f_id != "none" or m_id != "none" or "list" in goal.param_types):
                f_clause = f" if {f_cond}" if f_cond else ""
                body = a_tpl.format(m=m_expr, f=f_clause)
                comp_score = 0.55 * a_sim + 0.25 * f_sim + 0.20 * m_sim
                if "list" in goal.param_types:
                    comp_score += 0.15
                sid = hashlib.sha1(f"comp:{f_id}:{m_id}:{a_id}".encode("utf-8")).hexdigest()[:12]
                sc = ProgramSchema(
                    schema_id=sid,
                    name_hints=list(goal.action_tokens),
                    arity=1,
                    param_types=["list"],
                    return_type=a_rt,
                    ast_template=body,
                    ops=(f"filter:{f_id}", f"map:{m_id}", f"agg:{a_id}"),
                    source="chunked",
                )
                candidates.append((comp_score, sc, a_rt))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates

    def synthesize(
        self,
        goal: NLGoalSpec,
        glove_fn: Optional[Callable[[str], Any]] = None,
    ) -> Optional[Tuple[str, ProgramSchema, str]]:
        """Synthesize, execution-verify, and chunk a Python function for `goal`.

        Returns `(source_code, schema, mode)` where mode is `'system1_schema'`
        or `'system2_synthesized'`, or None if no candidate passes verification.
        """
        fn_name = goal.explicit_name or "f"
        param_names = goal.param_names or None

        # System 1: learned schemas first
        s1_cands = self.retrieve_schemas(goal, glove_fn=glove_fn, top_k=3)
        for score, sc in s1_cands:
            if score < 0.62:
                continue
            code = sc.instantiate(fn_name=fn_name, param_names=param_names)
            test_types = goal.param_types if goal.param_types else sc.param_types
            ok, traces = verify_candidate_execution(
                code, fn_name, test_types, sc.arity,
                postcondition=sc.return_type if sc.return_type in ("bool", "list", "str") else "",
                examples=goal.examples,
            )
            if ok:
                sc.success_count += 1
                if traces and not sc.verified_examples:
                    sc.verified_examples.extend(traces)
                return code, sc, "system1_schema"
            sc.fail_count += 1

        # System 2: compositional search over notional machine primitives
        s2_cands = self._synthesize_system2(goal, glove_fn=glove_fn)
        # ACC conflict monitoring: if the top candidate is a weak distributional-only
        # match and the runner-up is nearly tied, abstain so impasse resolution fires.
        if len(s2_cands) >= 2:
            top_score, top_sc, _ = s2_cands[0]
            second_score = s2_cands[1][0]
            if top_score < 0.72 and (top_score - second_score) < 0.05:
                return None
        for score, sc, postcond in s2_cands[:5]:
            if score < 0.55:
                break
            code = sc.instantiate(fn_name=fn_name, param_names=param_names)
            test_types = goal.param_types if goal.param_types else sc.param_types
            ok, traces = verify_candidate_execution(
                code, fn_name, test_types, sc.arity,
                postcondition=postcond,
                examples=goal.examples,
            )
            if ok:
                if traces:
                    sc.verified_examples.extend(traces)
                # Soar chunking / ACT-R production compilation: store verified schema!
                if sc.schema_id in self.schemas:
                    existing = self.schemas[sc.schema_id]
                    for h in sc.name_hints:
                        if h not in existing.name_hints:
                            existing.name_hints.append(h)
                    existing.success_count += 1
                else:
                    self.schemas[sc.schema_id] = sc
                return code, sc, "system2_synthesized"

        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schemas": {sid: sc.to_dict() for sid, sc in self.schemas.items()},
            "op_stats": dict(self.op_stats),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CodeSchemaMemory":
        mem = cls()
        if isinstance(data, dict):
            raw_schemas = data.get("schemas") if "schemas" in data else data
            if isinstance(raw_schemas, dict):
                for sid, raw in raw_schemas.items():
                    if not isinstance(raw, dict) or "schema_id" not in raw:
                        continue
                    try:
                        mem.schemas[str(sid)] = ProgramSchema.from_dict(raw)
                    except Exception:
                        continue
            if isinstance(data.get("op_stats"), dict):
                mem.op_stats = dict(data["op_stats"])
        return mem
