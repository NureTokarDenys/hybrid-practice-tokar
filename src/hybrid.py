"""HYBRID (neuro-symbolic) pipeline:

    problem text --(skeleton from the answer format)--+
                 --(LLM formalizer: one constraint per condition)--> IR
                 --(merge + repair + validation, ONE retry with the errors)--> Z3 solver
                 --(deterministic decoder, LLM fallback)--> answer

What was changed compared with the starter code:
    1. Skeleton. Whatever can be read from the answer format without understanding the puzzle is built by
       code, not by the model: the answer variables, their domains, the numbering of answer words
       ("labels") and, for position grids, one all_different group per category. The model only has to
       translate the numbered conditions. This is generic code for answer shapes, not per-problem code.
    2. FORMALIZER_PROMPT: general modelling rules + four worked examples (none from any problem set);
       the model returns every constraint together with the condition it encodes. The model may use
       helper functions day(), part(), same_day(), next_to(), directly_before(); expand_macros() compiles
       them into plain IR expressions, so the solver still receives the standard IR (docs/ir.md).
    3. repair_ir() + validate_ir(): mechanical fixes (names with spaces/hyphens, '&&', '||', '=', helpers,
       impossible all_different), then a full check: domains, names, every constraint separately, typical
       mistakes of small models ("X == 5 or 6", a condition inside "objective").
       semantic_warnings(): checks of a valid IR against the text - a numbered condition or a number of the
       text not encoded, a single constraint that can never hold, a knight's statement not written as X == (S).
    4. solve(): ONE retry. Invalid IR -> the whole IR is written again with the list of errors.
       Valid IR with warnings -> a targeted patch: the model returns only fixes of the flagged constraints and
       new constraints for missing facts, the rest of the IR is kept. The better of the two attempts is used.
       An invalid JSON answer (LLMError, e.g. a looping model) is also an error that gets the retry.
    5. run_solver(): enumerates up to 10 solutions, counted on the ANSWER variables, so "unique" and
       "multiple" are told apart and helper variables cannot create a fake "multiple".
       For status "none" the unsat core (conflicting constraints) is recorded for the failure analysis.
    6. present(): deterministic decoder for the answer shapes key -> number, key -> word and
       position -> {category: value}; the LLM presenter is kept only as a fallback.

See docs/ir.md for the IR format.
"""
import ast
import json
import keyword
import re
from typing import Any, Optional

import z3
from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none")."""


class ConstraintItem(BaseModel):
    condition: str          # the condition of the puzzle this constraint encodes (copied text)
    expr: str               # the IR expression


class IRModel(BaseModel):
    """JSON schema the formalizer must follow: docs/ir.md, with each constraint paired with its condition.

    labels - number -> answer word; used only by the decoder, ignored by the solver.
    """
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[ConstraintItem] = Field(default_factory=list)
    objective: Optional[dict[str, str]] = None
    labels: Optional[dict[str, Any]] = None


SOLVER_KEYS = ("variables", "all_different", "constraints", "objective")
NUMBER_DOMAIN = [0, 1000]
RETRY_TEMPERATURE = 0.4

IR_SPEC = """IR format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},     integer variables and their domains
  "all_different": [["<name>", ...], ...],                                 groups whose values must all differ
  "constraints": [{"condition": "<condition text>", "expr": "<expression>"}, ...]   every expr must be true
  "objective": {"maximize": "<expression>"} or {"minimize": "<expression>"}  ONLY if the puzzle asks for a best value
  "labels": {"<number>": "<answer word>", ...}                             copy them from "Variables to use"
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Never put text in quotes inside an expression: everything is a number. Write "(X == 5) or (X == 6)", never "X == 5 or 6"."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. You answer only with JSON."

MODELLING_RULES = """How to encode (general rules):
R1. Start from "Variables to use": copy those variables, domains and labels exactly. You may add helper variables.
R2. Words are numbered as the labels say. Two-valued roles: 1 = knight / truth-teller, 0 = knave / liar.
R3. Days with several slots ("slots" in "Variables to use"): use the helpers day(X) and part(X); their numbers are
    listed in "slots" (e.g. day 0 = Mon, part 1 = afternoon).
    "same day": same_day(X, Y)          "the day after X": day(Y) == day(X) + 1          "on an earlier day": day(X) < day(Y)
    "in the afternoon": part(X) == <number of afternoon>          "on Tuesday": day(X) == <number of Tue>
    "X is the first of all": X < Y for every other Y.          "X is the last of all": X > Y for every other Y.
R4. Positions: ONLY when the text says "directly" / "immediately" / "right before": directly_before(X, Y);
    "next to / neighbouring": next_to(X, Y);  "somewhere in front of / before / earlier" (no "directly"): X < Y.
    The helpers day, part, same_day, next_to, directly_before are the only functions besides abs().
R5. Numbers: "at least k": X >= k; "no more than k / at most k": X <= k; "fewer than Y": X < Y; "in total": A + B == T.
R6. Knights and knaves: a statement S said by X becomes X == (S). Do NOT put knights into all_different.
    "us" / "we" / "all of us" includes the speaker. "X is a knave" is (X == 0); "all of us are knaves": (A + B + C == 0).
R7. "if A then B": not (A) or (B). "exactly one of ...": (A) + (B) + (C) == 1.
R8. One item in "constraints" per numbered condition (and per fact stated in the introduction, such as
    "each of them is different" or "at least one"). Copy the condition text into "condition".
    Translate the condition; do not solve the puzzle and do not guess values. Add no conditions that are not in the text.
R9. "objective" only when the puzzle asks for the largest / smallest / best value. Otherwise leave it out."""

FEW_SHOT = r"""Example 1.
Puzzle: Five lectures - Algebra, Biology, Chemistry, Drawing and Ethics - are held on Tuesday and Wednesday. Each day has three slots: first, second and third (6 slots), so one slot stays free.
1. Ethics is the last lecture of the week. 2. Chemistry is in the slot directly after Algebra, on the same day.
3. Drawing is on an earlier day than Biology. 4. Algebra is in a first slot.
Variables to use: {"variables": {"Algebra": [1, 6], "Biology": [1, 6], "Chemistry": [1, 6], "Drawing": [1, 6], "Ethics": [1, 6]}, "labels": {"1": "Tue first", "2": "Tue second", "3": "Tue third", "4": "Wed first", "5": "Wed second", "6": "Wed third"}, "slots": {"per_day": 3, "day": {"0": "Tue", "1": "Wed"}, "part": {"0": "first", "1": "second", "2": "third"}}}
IR:
{"variables": {"Algebra": [1, 6], "Biology": [1, 6], "Chemistry": [1, 6], "Drawing": [1, 6], "Ethics": [1, 6]},
 "all_different": [["Algebra", "Biology", "Chemistry", "Drawing", "Ethics"]],
 "constraints": [
  {"condition": "1. Ethics is the last lecture of the week.", "expr": "Ethics > Algebra and Ethics > Biology and Ethics > Chemistry and Ethics > Drawing"},
  {"condition": "2. Chemistry is in the slot directly after Algebra, on the same day.", "expr": "directly_before(Algebra, Chemistry) and same_day(Algebra, Chemistry)"},
  {"condition": "3. Drawing is on an earlier day than Biology.", "expr": "day(Drawing) < day(Biology)"},
  {"condition": "4. Algebra is in a first slot.", "expr": "part(Algebra) == 0"}],
 "labels": {"1": "Tue first", "2": "Tue second", "3": "Tue third", "4": "Wed first", "5": "Wed second", "6": "Wed third"}}

Example 2.
Puzzle: Knights always tell the truth, knaves always lie. Ada says: "Bo is a knave." Bo says: "Ada and I are both knights." Cy says: "At least two of us three are knights."
Variables to use: {"variables": {"Ada": [0, 1], "Bo": [0, 1], "Cy": [0, 1]}, "labels": {"1": "knight", "0": "knave"}}
IR:
{"variables": {"Ada": [0, 1], "Bo": [0, 1], "Cy": [0, 1]},
 "constraints": [
  {"condition": "Ada says: Bo is a knave.", "expr": "Ada == (Bo == 0)"},
  {"condition": "Bo says: Ada and I are both knights.", "expr": "Bo == ((Ada == 1) and (Bo == 1))"},
  {"condition": "Cy says: At least two of us three are knights.", "expr": "Cy == (Ada + Bo + Cy >= 2)"}],
 "labels": {"1": "knight", "0": "knave"}}

Example 3.
Puzzle: Olek, Pavlo and Rita live in houses 1 to 3 in a row; house 1 is on the left. Each has a different pet: a cat, a dog or a parrot.
1. The cat owner lives directly to the left of Rita. 2. Pavlo lives in house 3. 3. Olek does not own the parrot. 4. The dog lives in house 3.
Variables to use: {"variables": {"Olek": [1, 3], "Pavlo": [1, 3], "Rita": [1, 3], "cat": [1, 3], "dog": [1, 3], "parrot": [1, 3]}, "all_different": [["Olek", "Pavlo", "Rita"], ["cat", "dog", "parrot"]]}
IR:
{"variables": {"Olek": [1, 3], "Pavlo": [1, 3], "Rita": [1, 3], "cat": [1, 3], "dog": [1, 3], "parrot": [1, 3]},
 "all_different": [["Olek", "Pavlo", "Rita"], ["cat", "dog", "parrot"]],
 "constraints": [
  {"condition": "1. The cat owner lives directly to the left of Rita.", "expr": "directly_before(cat, Rita)"},
  {"condition": "2. Pavlo lives in house 3.", "expr": "Pavlo == 3"},
  {"condition": "3. Olek does not own the parrot.", "expr": "Olek != parrot"},
  {"condition": "4. The dog lives in house 3.", "expr": "dog == 3"}]}

Example 4.
Puzzle: Ivo, Jan and Kim picked 12 apples together. Each picked at least 2 apples and no two picked the same number. Ivo picked more than Kim. Kim picked at most 3.
Variables to use: {"variables": {"Ivo": [0, 1000], "Jan": [0, 1000], "Kim": [0, 1000]}}
IR:
{"variables": {"Ivo": [0, 1000], "Jan": [0, 1000], "Kim": [0, 1000]},
 "all_different": [["Ivo", "Jan", "Kim"]],
 "constraints": [
  {"condition": "picked 12 apples together", "expr": "Ivo + Jan + Kim == 12"},
  {"condition": "Each picked at least 2 apples", "expr": "Ivo >= 2 and Jan >= 2 and Kim >= 2"},
  {"condition": "Ivo picked more than Kim.", "expr": "Ivo > Kim"},
  {"condition": "Kim picked at most 3.", "expr": "Kim <= 3"}]}"""

FORMALIZER_PROMPT = """Translate the puzzle below into the IR format. Do not solve the puzzle.

{ir_spec}

{rules}

{examples}

Now the real task.
Puzzle:
{text}
Variables to use: {skeleton}
{feedback}
Answer with the IR JSON only."""


# ----------------------------------------------------------------------------- answer format -> skeleton
def _norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _quoted(s: str) -> list:
    return re.findall(r'"([^"]+)"', s)


def _ident(name: str) -> str:
    """'Wrap-up' -> 'Wrap_up', 'guitar case' -> 'guitar_case'."""
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(name).strip()).strip("_")
    if s and s[0].isdigit():
        s = "v_" + s
    return s


def parse_answer_format(fmt: str) -> Optional[dict]:
    """Recognise the common answer shapes. Returns a description or None."""
    m = re.search(r'keys are ((?:"[^"]+"[,\s]*(?:and\s+)?)+)and whose values are objects with the keys '
                  r'((?:"[^"]+"[,\s]*(?:and\s+)?)+)', fmt)
    if m:
        positions, cats = _quoted(m.group(1)), _quoted(m.group(2))
        values, tail = {}, fmt[m.end():]
        for cat in cats:
            mm = re.search(re.escape(cat) + r'\s*:\s*((?:"[^"]+"[,\s]*(?:and\s+|or\s+)?)+)', tail)
            if not mm:
                return None
            values[cat] = _quoted(mm.group(1))
        if not all(p.strip().lstrip("-").isdigit() for p in positions):
            return None
        return {"kind": "grid", "positions": positions, "categories": values}
    m = re.search(r'each of ((?:"[^"]+"[,\s]*(?:and\s+)?)+)\s*to\s+(.*)', fmt, re.S)
    if m:
        keys, rest = _quoted(m.group(1)), m.group(2)
        words = _quoted(rest)
        if not words and re.search(r"\b(integer|number|count|age|amount)\b", rest, re.I):
            return {"kind": "numbers", "keys": keys}
        if words:
            return {"kind": "words", "keys": keys, "words": words}
    return None


def _detect_slots(words: list) -> Optional[dict]:
    """'Mon morning', 'Mon afternoon', 'Tue morning', ... -> {"per_day": 2, "day": {...}, "part": {...}}."""
    parts = [w.split() for w in words]
    if len(words) < 4 or any(len(p) != 2 for p in parts):
        return None
    days = []
    for d, _ in parts:
        if not days or days[-1] != d:
            days.append(d)
    if len(days) < 2 or len(set(days)) != len(days) or len(words) % len(days):
        return None
    per_day = len(words) // len(days)
    if per_day < 2:
        return None
    first = [p for d, p in parts[:per_day]]
    for i, (d, p) in enumerate(parts):                      # regular grid: day i // P, part i % P
        if d != days[i // per_day] or p != first[i % per_day]:
            return None
    return {"per_day": per_day, "day": {str(i): d for i, d in enumerate(days)},
            "part": {str(i): p for i, p in enumerate(first)}}


_MACRO_SPELLING = [(r"\bsame[ -]day\s*\(", "same_day("), (r"\bnext[ -]to\s*\(", "next_to("),
                   (r"\bdirectly[ -]before\s*\(", "directly_before(")]


def expand_macros(expr: str, slots: Optional[dict]) -> str:
    """Compile the helper functions into plain IR expressions (deterministic, before validation)."""
    for pat, rep in _MACRO_SPELLING:
        expr = re.sub(pat, rep, expr)
    if not re.search(r"\b(day|part|same_day|next_to|directly_before)\s*\(", expr):
        return expr
    tree = ast.parse(expr, mode="eval")
    per_day = (slots or {}).get("per_day")

    def P(a):
        if not per_day:
            raise ValueError("day()/part()/same_day() can be used only when 'slots' are given")
        return per_day

    class Expand(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if not isinstance(node.func, ast.Name):
                return node
            n, a = node.func.id, [ast.unparse(x) for x in node.args]
            if n == "day" and len(a) == 1:
                s = f"(({a[0]}) - 1) // {P(a)}"
            elif n == "part" and len(a) == 1:
                s = f"(({a[0]}) - 1) % {P(a)}"
            elif n == "same_day" and len(a) == 2:
                s = f"(({a[0]}) - 1) // {P(a)} == (({a[1]}) - 1) // {P(a)}"
            elif n == "next_to" and len(a) == 2:
                s = f"abs(({a[0]}) - ({a[1]})) == 1"
            elif n == "directly_before" and len(a) == 2:
                s = f"({a[0]}) + 1 == ({a[1]})"
            else:
                return node
            return ast.parse(s, mode="eval").body
    return ast.unparse(Expand().visit(tree))


def make_skeleton(problem: dict) -> Optional[dict]:
    """The part of the IR that follows from the answer format alone (no understanding of the puzzle)."""
    shape = parse_answer_format(problem["answer_format"])
    if not shape:
        return None
    if shape["kind"] == "numbers":
        return {"variables": {_ident(k): list(NUMBER_DOMAIN) for k in shape["keys"]}, "fixed_domains": False}
    if shape["kind"] == "words":
        words = shape["words"]
        if len(words) == 2:                                   # two-valued answer: boolean, 1 = first word
            dom, labels = [0, 1], {"1": words[0], "0": words[1]}
        else:
            dom, labels = [1, len(words)], {str(i + 1): w for i, w in enumerate(words)}
        sk = {"variables": {_ident(k): list(dom) for k in shape["keys"]}, "labels": labels}
        slots = _detect_slots(words)
        if slots:
            sk["slots"] = slots
        return sk
    pos = sorted(int(p) for p in shape["positions"])
    dom = [pos[0], pos[-1]]
    variables, groups = {}, []
    for vals in shape["categories"].values():
        groups.append([_ident(v) for v in vals])
        for v in vals:
            variables[_ident(v)] = list(dom)
    sk = {"variables": variables}
    if all(len(g) == len(pos) for g in groups):                # N values for N positions: a permutation
        sk["all_different"] = groups
    return sk


# ----------------------------------------------------------------------------- formalisation
def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    skeleton = make_skeleton(problem)
    shown = {k: v for k, v in (skeleton or {}).items() if k != "fixed_domains"}
    sk_text = json.dumps(shown, ensure_ascii=False) if skeleton else \
        "(choose them yourself; answer format: " + problem["answer_format"] + ")"
    fb = (f"\nA PREVIOUS ENCODING OF THIS PUZZLE WAS REJECTED.\n{feedback}\n"
          f"Write the whole IR again, fixing every listed problem; keep the parts that were correct.\n") \
        if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, rules=MODELLING_RULES, examples=FEW_SHOT,
                                      text=problem["text"], skeleton=sk_text, feedback=fb)
    # the retry is sampled with a little temperature: at 0.0 the model tends to repeat the same IR
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM, temperature=RETRY_TEMPERATURE if feedback else 0.0)
    ir = parsed.model_dump(exclude_none=True)
    ir["conditions"] = [c["condition"] for c in ir["constraints"]]      # kept for the analysis only
    ir["constraints"] = [c["expr"] for c in ir["constraints"]]
    return ir


# ----------------------------------------------------------------------------- merge, repair, validation
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED = set(keyword.kwlist) | {"abs"}


def _rename(ir: dict, renames: dict) -> None:
    """Rename variables everywhere (in place). Valid identifiers are replaced as whole words."""
    if not renames:
        return
    ir["variables"] = {renames.get(k, k): v for k, v in ir["variables"].items()}
    ir["all_different"] = [[renames.get(x, x) for x in g] for g in ir.get("all_different", [])]
    order = sorted(renames, key=len, reverse=True)           # longest first: "duffel bag" before "bag"

    def sub(s):
        if not isinstance(s, str):
            return s
        for old in order:
            pat = r"(?<![A-Za-z0-9_])" + re.escape(old) + r"(?![A-Za-z0-9_])"
            s = re.sub(pat, renames[old], s)
        return s
    ir["constraints"] = [sub(c) for c in ir.get("constraints", [])]
    if ir.get("objective"):
        ir["objective"] = {k: sub(v) for k, v in ir["objective"].items()}


def repair_ir(ir: dict, skeleton: Optional[dict] = None) -> tuple[dict, list]:
    """Mechanical, meaning-preserving fixes + merge with the skeleton. Returns (new_ir, list of fixes)."""
    fixes, ir = [], json.loads(json.dumps(ir))
    ir.setdefault("variables", {})
    if not isinstance(ir["variables"], dict):
        return ir, fixes
    # 1. names that are not identifiers, or that differ from a skeleton name only in spelling
    sk_vars = (skeleton or {}).get("variables", {})
    sk_by_norm = {_norm(k): k for k in sk_vars}
    renames = {}
    for name in list(ir["variables"]):
        target = sk_by_norm.get(_norm(name))
        if target and target != name and target not in ir["variables"]:
            renames[name] = target
        elif not _IDENT.match(name):
            new = _ident(name)
            if new and new not in ir["variables"] and new not in renames.values():
                renames[name] = new
    if renames:
        _rename(ir, renames)
        fixes.append(f"renamed variables {renames}")
    # 2. skeleton: domains, missing variables, labels, all_different groups
    if skeleton:
        for name, dom in sk_vars.items():
            if name in ir["variables"] and not skeleton.get("fixed_domains", True):
                continue                                     # numbers: the model's bounds come from the text
            if ir["variables"].get(name) != dom:
                fixes.append(f"domain of {name}: {ir['variables'].get(name)} -> {dom} (from the answer format)")
                ir["variables"][name] = dom
        if skeleton.get("labels") and ir.get("labels") != skeleton["labels"]:
            fixes.append(f"labels {ir.get('labels')} -> {skeleton['labels']} (from the answer format)")
            ir["labels"] = skeleton["labels"]
        have = {frozenset(g) for g in ir.get("all_different", []) if isinstance(g, list)}
        for g in skeleton.get("all_different", []):
            if frozenset(g) not in have:
                ir.setdefault("all_different", []).append(g)
                fixes.append(f"added all_different {g} (from the answer format)")
    # 2b. an all_different group with more variables than values can never hold (e.g. knights in [0, 1])
    kept = []
    for g in ir.get("all_different", []) or []:
        sizes = [_domain_size(ir["variables"].get(x)) for x in g] if isinstance(g, list) else [None]
        if isinstance(g, list) and len(g) > 2 and all(s is not None for s in sizes) and len(g) > max(sizes):
            fixes.append(f"removed impossible all_different {g}: {len(g)} variables, {max(sizes)} values")
        else:
            kept.append(g)
    if "all_different" in ir:
        ir["all_different"] = kept
    if skeleton and skeleton.get("slots"):
        ir["slots"] = skeleton["slots"]
    # 3. operator spelling and helper functions
    cons = []
    for c in ir.get("constraints", []):
        if not isinstance(c, str):
            cons.append(c)
            continue
        new = c.replace("&&", " and ").replace("||", " or ")
        new = re.sub(r"(?<![=!<>])=(?!=)", "==", new)          # single '=' -> '=='
        new = re.sub(r"!(?!=)", " not ", new)                    # '!' (not '!=') -> 'not'
        try:
            new = expand_macros(new, ir.get("slots"))
        except (SyntaxError, ValueError):
            pass                                                 # validate_ir reports it
        if new != c:
            fixes.append(f"rewrote constraint {c!r} -> {new!r}")
        cons.append(new)
    if "constraints" in ir:
        ir["constraints"] = cons
    return ir, fixes


def solver_ir(ir: dict) -> dict:
    """The part of the IR that ir_solver understands."""
    out = {k: ir[k] for k in SOLVER_KEYS if ir.get(k)}
    out["variables"] = ir["variables"]
    return out


_OPTIMISATION_WORDS = re.compile(r"\b(maximi[sz]e|minimi[sz]e|maximum|minimum|maximal|minimal|largest|smallest|"
                                 r"highest|lowest|greatest|fewest|cheapest|best|optimal|"
                                 r"as (?:many|few|much|little|large|small) as possible)\b", re.I)


def validate_ir(ir: dict, problem: Optional[dict] = None) -> list:
    """Return a list of human-readable error messages; an empty list means the IR is valid."""
    errors = []
    variables = ir.get("variables")
    if not isinstance(variables, dict) or not variables:
        return ['"variables" must be a non-empty object {"Name": [lo, hi], ...}.']

    zv = {}
    for name, dom in variables.items():
        if not _IDENT.match(name) or name in _RESERVED:
            errors.append(f'variable name "{name}" is not allowed: use letters, digits and "_" only '
                          f'(e.g. "{_ident(name) or "X1"}").')
            continue
        if isinstance(dom, list):
            if len(dom) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in dom):
                errors.append(f'domain of "{name}" must be [lo, hi] with two integers, got {json.dumps(dom)}. '
                              f'Words are not allowed: use their numbers.')
                continue
            if dom[0] > dom[1]:
                errors.append(f'domain of "{name}" is empty: lo {dom[0]} > hi {dom[1]}.')
                continue
        elif isinstance(dom, dict):
            vals = dom.get("values")
            if set(dom) != {"values"} or not isinstance(vals, list) or not vals or \
                    not all(isinstance(x, int) and not isinstance(x, bool) for x in vals):
                errors.append(f'domain of "{name}" must be {{"values": [integers]}}, got {json.dumps(dom)}.')
                continue
        else:
            errors.append(f'domain of "{name}" must be [lo, hi] or {{"values": [...]}}, got {json.dumps(dom)}.')
            continue
        zv[name] = z3.Int(name)

    for i, grp in enumerate(ir.get("all_different", []) or []):
        if not isinstance(grp, list) or len(grp) < 2:
            errors.append(f"all_different group {i + 1} must be a list of at least two variable names, got {grp}.")
            continue
        unknown = [g for g in grp if g not in variables]
        if unknown:
            errors.append(f"all_different group {i + 1} uses undeclared variables {unknown}; declare them in "
                          f'"variables" or remove them.')
            continue
        sizes = [_domain_size(variables[g]) for g in grp]
        if all(s is not None for s in sizes) and len(grp) > max(sizes):
            errors.append(f"all_different group {i + 1} {grp} is impossible: {len(grp)} variables but only "
                          f"{max(sizes)} possible values. Remove this group (e.g. several people can be knaves).")

    conv = ir_solver._Conv(zv)
    cons = ir.get("constraints", []) or []
    if not cons:
        errors.append('"constraints" is empty: encode every numbered condition of the puzzle.')
    for i, c in enumerate(cons):
        msg = _check_expr(c, conv, variables)
        if msg:
            errors.append(f"constraint {i + 1} {json.dumps(c)}: {msg}")

    obj = ir.get("objective")
    if obj:
        if not isinstance(obj, dict) or len(obj) != 1 or next(iter(obj)) not in ("maximize", "minimize"):
            errors.append('objective must be {"maximize": "<expr>"} or {"minimize": "<expr>"}.')
        else:
            expr = next(iter(obj.values()))
            msg = _check_expr(expr, conv, variables)
            if msg:
                errors.append(f"objective: {msg}")
            elif re.search(r"==|!=|<|>", expr):
                errors.append(f'objective {json.dumps(expr)} contains a condition. A condition belongs to '
                              f'"constraints"; remove "objective".')
            elif problem is not None and not _OPTIMISATION_WORDS.search(problem["text"]):
                errors.append('the puzzle does not ask for a largest/smallest/best value: remove "objective" '
                              'and encode every condition in "constraints".')

    labels = ir.get("labels")
    if labels:
        bad = [k for k in labels if not re.fullmatch(r"-?\d+", str(k).strip())]
        if bad:
            errors.append(f'"labels" keys must be numbers (the value a variable takes), got {bad}.')

    if not errors:                                   # final safety net: exactly what the solver will do
        try:
            ir_solver.build(solver_ir(ir))
        except Exception as e:  # noqa: BLE001
            errors.append(f"the solver cannot build the model: {e}")
    return errors


_NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_QUANT = r"(?:at least|at most|no more than|no fewer than|not more than|not fewer than|exactly|more than|fewer than|less than)"


def semantic_warnings(ir: dict, problem: dict) -> list:
    """Checks of a VALID IR against the puzzle text. They cannot prove the IR wrong, so they are warnings:
    they trigger the (single) retry, but do not stop the pipeline."""
    warns, text = [], problem["text"]
    # (a) every numbered condition must be encoded
    conds = " ".join(str(c) for c in ir.get("conditions", []))
    numbered = re.findall(r"(?m)^\s*(\d+)\.\s+(.+)$", text)
    if len(ir.get("constraints", [])) < len(numbered):          # fewer constraints than conditions
        for n, line in numbered:
            if not re.search(r"(?<!\d)" + n + r"\.", conds) and _norm(line[:30]) not in _norm(conds):
                warns.append(f'condition {n} ("{line.strip()[:80]}") is not encoded: add a constraint for it.')
    # (b) numbers stated in the text (outside the condition numbering) must appear in the IR
    body = re.sub(r"(?m)^\s*\d+\.\s+", " ", text)
    stated = {int(x) for x in re.findall(r"(?<![\w.])(\d+)(?![\w])", body)}
    stated |= {_NUM_WORDS[w.lower()] for w in re.findall(_QUANT + r"\s+(" + "|".join(_NUM_WORDS) + r")\b", body, re.I)}
    used = set()
    for s in list(ir.get("constraints", [])) + list((ir.get("objective") or {}).values()):
        used |= {int(x) for x in re.findall(r"\d+", str(s))}
    for dom in ir["variables"].values():
        if isinstance(dom, list):
            used |= set(dom)
        elif isinstance(dom, dict):
            used |= set(dom.get("values", []))
    names = [v for v in ir["variables"]][:6]
    for k in sorted(stated - used):
        words = "|".join([str(k)] + [w for w, v in _NUM_WORDS.items() if v == k])
        ctx = re.search(r"[^.\n]*\b(" + words + r")\b[^.\n]*", body, re.I)
        phrase = ctx.group(0).strip() if ctx else str(k)
        hint = ""
        q = re.search(r"\b(at least|no fewer than|not fewer than)\s+(" + words + r")\b", phrase, re.I)
        if q:
            hint = " e.g. " + " and ".join(f"{n} >= {k}" for n in names[:4])
        elif re.search(r"\b(at most|no more than|not more than)\s+(" + words + r")\b", phrase, re.I):
            hint = " e.g. " + " and ".join(f"{n} <= {k}" for n in names[:4])
        elif re.search(r"\b(together|in total|total|sum)\b", phrase, re.I):
            hint = f" e.g. {' + '.join(names[:4])} == {k}"
        warns.append(f'the fact "{phrase[:90]}" (number {k}) is not encoded in any constraint: add it as a new '
                     f'constraint.{hint}')
    # (b2) knights and knaves: every statement "X says: ..." must be encoded as X == (...)
    for speaker in dict.fromkeys(re.findall(r"\b([A-Z][a-z]+) says\b", text)):
        var = {_norm(v): v for v in ir["variables"]}.get(_norm(speaker))
        if var and not any(re.match(r"\s*\(?\s*" + re.escape(var) + r"\s*==\s*\(", c) for c in ir.get("constraints", [])):
            warns.append(f'the statement of {speaker} is not encoded as {var} == (statement): a knight\'s statement is '
                         f'true and a knave\'s is false, so write "{var} == (<the statement>)".')
    # (c) a single constraint that cannot hold even alone is almost surely a wrong translation
    try:
        zv, base, conv = ir_solver.build(dict(solver_ir(ir), constraints=[]))
        for i, c in enumerate(ir.get("constraints", [])):
            s = z3.Solver()
            s.set("timeout", 5000)
            s.add(*base)
            s.add(ir_solver._as_bool(conv(ast.parse(c, mode="eval"))))
            if s.check() == z3.unsat:
                cond = (ir.get("conditions") or [None] * (i + 1))[i] if i < len(ir.get("conditions", [])) else None
                warns.append(f"constraint {i + 1} {json.dumps(c)}" + (f' (for "{cond[:70]}")' if cond else "") +
                             " can never be true together with the domains and all_different: it is mistranslated. "
                             "Two variables of one all_different group are never equal; 'same day' compares days, "
                             "'neighbouring' is abs(X - Y) == 1.")
    except Exception:  # noqa: BLE001
        pass
    return warns


def _domain_size(dom) -> Optional[int]:
    if isinstance(dom, list) and len(dom) == 2 and all(isinstance(x, int) for x in dom):
        return dom[1] - dom[0] + 1
    if isinstance(dom, dict) and isinstance(dom.get("values"), list):
        return len(set(dom["values"]))
    return None


def _check_expr(expr, conv, variables) -> Optional[str]:
    if not isinstance(expr, str) or not expr.strip():
        return "must be a non-empty string expression."
    if re.search(r"['\"]", expr):
        return "contains text in quotes; only numbers and variable names are allowed (use the numbers of the words)."
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        return f"is not a valid expression ({e.msg}). Use ==, !=, <, <=, >, >=, and, or, not, abs()."
    for node in ast.walk(tree):                      # "X == 5 or 6" means "(X == 5) or 6", which is always true
        if isinstance(node, ast.BoolOp):
            for v in node.values:
                if isinstance(v, ast.Constant) and not isinstance(v.value, bool):
                    return (f"a bare number {v.value!r} next to and/or: \"X == 5 or 6\" means \"(X == 5) or 6\", "
                            f"which is always true. Write \"(X == 5) or (X == 6)\".")
    try:
        conv(tree)
    except ValueError as e:
        text = str(e)
        if text.startswith("unknown variable"):
            name = text.split(":", 1)[1].strip()
            return (f'uses "{name}", which is not declared in "variables" '
                    f'(declared: {", ".join(list(variables)[:30])}).')
        return (f"{text}; allowed: numbers, variables, + - * // %, comparisons, and/or/not, abs(), "
                f"next_to(X, Y), directly_before(X, Y), and day(X), part(X), same_day(X, Y) when slots are given.")
    except Exception as e:  # noqa: BLE001  (z3 sort errors etc.)
        return f"cannot be translated: {e}"
    return None


# ----------------------------------------------------------------------------- answer decoding
def make_decoder(problem: dict, ir: dict):
    """Returns (decode(assignment) -> solution dict, answer variables) or (None, None)."""
    shape = parse_answer_format(problem["answer_format"])
    if not shape:
        return None, None
    by_norm = {_norm(v): v for v in ir["variables"]}
    labels = {str(k).strip(): str(v) for k, v in (ir.get("labels") or {}).items()}

    if shape["kind"] == "numbers":
        vars_ = [by_norm.get(_norm(k)) for k in shape["keys"]]
        if None in vars_:
            return None, None
        return (lambda a: {k: a[v] for k, v in zip(shape["keys"], vars_)}), set(vars_)

    if shape["kind"] == "words":
        keys, words = shape["keys"], shape["words"]
        allowed = {_norm(w): w for w in words}
        key_vars = [by_norm.get(_norm(k)) for k in keys]
        if None not in key_vars:                                   # KEY -> number of a word
            def word_of(var, v):
                if str(v) in labels and _norm(labels[str(v)]) in allowed:
                    return allowed[_norm(labels[str(v)])]
                raise KeyError(f"no word for {var} = {v}")
            return (lambda a: {k: word_of(v, a[v]) for k, v in zip(keys, key_vars)}), set(key_vars)
        return None, None

    if shape["kind"] == "grid":                                    # position -> {category: value}
        cat_vars = {}
        for cat, vals in shape["categories"].items():
            vs = [by_norm.get(_norm(x)) for x in vals]
            if None in vs:
                return None, None
            cat_vars[cat] = list(zip(vals, vs))

        def grid(a):
            out = {p: {} for p in shape["positions"]}
            for cat, pairs in cat_vars.items():
                for val, var in pairs:
                    p = str(a[var])
                    if p not in out or cat in out[p]:
                        raise KeyError(f"position {p} for {cat} is invalid or taken twice")
                    out[p][cat] = val
            return out
        return grid, {v for pairs in cat_vars.values() for _, v in pairs}
    return None, None


# ----------------------------------------------------------------------------- solver
def run_solver(ir: dict, answer_vars: Optional[set] = None, limit: int = 10) -> dict:
    """Run Z3 on the IR. Returns {"status": ..., "solutions": [...], "objective": ...}.

    The starter code used limit=1 and therefore always said "unique". Here the solver enumerates up to
    `limit` solutions. Solutions are counted on the ANSWER variables only: two assignments that differ
    only in a helper variable give the same answer and must not turn "unique" into "multiple".
    """
    core = solver_ir(ir)
    if core.get("objective"):
        return ir_solver.solve(core, limit=limit)
    zv, cons, _ = ir_solver.build(core)
    proj = [zv[v] for v in zv if not answer_vars or v in answer_vars] or list(zv.values())
    s = z3.Solver()
    s.set("timeout", 60000)
    s.add(*cons)
    sols = []
    while len(sols) < limit and s.check() == z3.sat:
        m = s.model()
        sol = {k: m.eval(v, model_completion=True).as_long() for k, v in zv.items()}
        sols.append(sol)
        s.add(z3.Or(*[x != m.eval(x, model_completion=True) for x in proj]))
    status = "none" if not sols else ("unique" if len(sols) == 1 else "multiple")
    out = {"status": status, "solutions": sols}
    if status == "none":
        out["unsat_core"] = unsat_core(ir)
    return out


def unsat_core(ir: dict) -> list:
    """Which constraints conflict (for the failure analysis only; not used to change the answer)."""
    try:
        base = dict(solver_ir(ir), constraints=[])
        zv, cons, conv = ir_solver.build(base)
        s = z3.Solver()
        s.set("timeout", 20000)
        s.add(*cons)
        tags = {}
        for i, c in enumerate(ir.get("constraints", [])):
            t = z3.Bool(f"c{i}")
            tags[str(t)] = c
            s.assert_and_track(ir_solver._as_bool(conv(ast.parse(c, mode="eval"))), t)
        if s.check() == z3.unsat:
            return [tags[str(t)] for t in s.unsat_core()]
        return ["(the domains / all_different alone are contradictory)"]
    except Exception as e:  # noqa: BLE001
        return [f"(unsat core not available: {e})"]


# ----------------------------------------------------------------------------- presentation
PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment.

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""


def present(problem: dict, ir: dict, result: dict, decoder=None) -> tuple[dict, str]:
    """Turn the solver result into the required answer format. Returns (answer, method).

    Status and objective are always taken from the solver. The solution is produced by deterministic code
    when the answer shape is recognised; otherwise the language model translates the assignment (fallback).
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump(), "none"
    first = result["solutions"][0]
    if decoder is not None:
        try:
            return Answer(status=status, solution=decoder(first), objective=result.get("objective")).model_dump(), \
                "deterministic"
        except (KeyError, ValueError, TypeError):
            pass
    prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(solver_ir(ir), ensure_ascii=False),
                                   assignment=json.dumps(first, ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump(), "llm"


# ----------------------------------------------------------------------------- pipeline
def _attempt(problem: dict, feedback: Optional[str], trace: dict):
    """One formalisation attempt. Returns (ir or None, errors, warnings)."""
    entry = {"feedback": feedback} if feedback else {}
    try:
        raw_ir = formalize(problem, feedback)
    except llm.LLMError as e:
        msg = f"your answer was not valid IR JSON ({str(e)[:300]}). Keep the answer short."
        entry.update({"ir": None, "errors": [msg], "raw_model_output": (e.raw or "")[:4000]})
        trace["attempts"].append(entry)
        return None, [msg], []
    ir, fixes = repair_ir(raw_ir, make_skeleton(problem))
    errors = validate_ir(ir, problem)
    warnings = [] if errors else semantic_warnings(ir, problem)
    entry.update({"ir": raw_ir, "errors": errors, "warnings": warnings})
    if fixes:
        entry.update({"repairs": fixes, "repaired_ir": ir})
    trace["attempts"].append(entry)
    return ir, errors, warnings


class Fix(BaseModel):
    number: int             # number of a constraint in the current list
    expr: str               # corrected expression


class Patch(BaseModel):
    fixes: list[Fix] = Field(default_factory=list)
    new: list[ConstraintItem] = Field(default_factory=list)


PATCH_PROMPT = """A puzzle was translated into constraints for a solver. Most of the translation is correct,
but an automatic check found the problems listed below. Fix ONLY these problems.

{ir_spec}

{rules}

Puzzle:
{text}

Variables: {variables}
all_different: {all_different}
{labels}
Current constraints:
{constraints}

Problems found:
{problems}

Answer with JSON: {{"fixes": [{{"number": <number of a wrong constraint>, "expr": "<corrected expression>"}}],
"new": [{{"condition": "<text of a missing fact or condition>", "expr": "<expression>"}}]}}
Use "fixes" ONLY for the constraints named in the problems and "new" for facts that are missing.
Never change a constraint that is not named in the problems. Do not solve the puzzle."""


def _patch_attempt(problem: dict, ir: dict, warnings: list, trace: dict):
    """Retry for a VALID IR with warnings: the model returns only corrections, the rest of the IR is kept."""
    cons, conds = list(ir.get("constraints", [])), list(ir.get("conditions", []))
    listing = "\n".join(f"{i + 1}. [{conds[i] if i < len(conds) else ''}] {c}" for i, c in enumerate(cons))
    labels = f"labels: {json.dumps(ir['labels'], ensure_ascii=False)}" if ir.get("labels") else ""
    if ir.get("slots"):
        labels += f"\nslots: {json.dumps(ir['slots'], ensure_ascii=False)}"
    prompt = PATCH_PROMPT.format(ir_spec=IR_SPEC, rules=MODELLING_RULES, text=problem["text"],
                                 variables=json.dumps(ir["variables"]), all_different=json.dumps(ir.get("all_different", [])),
                                 labels=labels, constraints=listing, problems="\n".join(f"- {w}" for w in warnings))
    entry = {"kind": "patch", "feedback": "\n".join(warnings)}
    try:
        parsed, raw = llm.ask_json(prompt, Patch, system=SYSTEM, temperature=RETRY_TEMPERATURE)
    except llm.LLMError as e:
        entry.update({"ir": None, "errors": [str(e)[:300]], "raw_model_output": (e.raw or "")[:4000]})
        trace["attempts"].append(entry)
        return None, [str(e)[:300]], []
    patch = parsed.model_dump()
    new_ir = json.loads(json.dumps(ir))
    # only constraints named in a warning may be replaced; everything else was not flagged and stays
    flagged = {int(n) for w in warnings for n in re.findall(r"^constraint (\d+) ", w)}
    for spk in re.findall(r"^the statement of \w+ is not encoded as (\w+) ==", "\n".join(warnings), re.M):
        flagged |= {i + 1 for i, c in enumerate(cons) if re.search(r"\b" + re.escape(spk) + r"\b", c)}
    rejected = []
    for f in patch["fixes"]:
        if f["number"] in flagged and 1 <= f["number"] <= len(cons):
            new_ir["constraints"][f["number"] - 1] = f["expr"]
        else:
            rejected.append(f)
    if rejected:
        entry["rejected_fixes"] = rejected
        # a "fix" of an unflagged constraint while facts are missing is the model's way of adding a fact:
        # it is appended as a NEW constraint, the original constraint stays untouched
        if any(w.startswith("the fact ") or w.startswith("condition ") for w in warnings):
            for f in rejected:
                new_ir["constraints"].append(f["expr"])
                new_ir.setdefault("conditions", []).append("(added from a rejected fix)")
    for n in patch["new"]:
        new_ir["constraints"].append(n["expr"])
        new_ir.setdefault("conditions", []).append(n["condition"])
    new_ir, fixes = repair_ir(new_ir, make_skeleton(problem))
    errors = validate_ir(new_ir, problem)
    new_warnings = [] if errors else semantic_warnings(new_ir, problem)
    entry.update({"patch": patch, "ir": new_ir, "errors": errors, "warnings": new_warnings})
    if fixes:
        entry["repairs"] = fixes
    trace["attempts"].append(entry)
    return new_ir, errors, new_warnings


def _feedback(ir: Optional[dict], errors: list, warnings: list) -> str:
    # the previous IR itself is NOT shown: a small model then tends to copy it unchanged;
    # every message already quotes the expression it is about
    lines = []
    if errors:
        lines += ["Errors:"] + [f"- {e}" for e in errors]
    if warnings:
        lines += ["Probable mistakes (check them against the puzzle text):"] + [f"- {w}" for w in warnings]
    return "\n".join(lines)


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace = {"attempts": []}
    try:
        return _solve(problem, trace)
    except HybridError as e:
        e.trace = trace                                  # run.py stores it, so failed runs can be analysed
        raise


def _solve(problem: dict, trace: dict) -> dict:
    ir, errors, warnings = _attempt(problem, None, trace)
    if errors or warnings:                               # ONE retry with the errors / warnings as feedback
        if errors:                                       # invalid IR: the whole IR is written again
            ir2, errors2, warnings2 = _attempt(problem, _feedback(ir, errors, warnings), trace)
        else:                                            # valid IR with suspicious parts: targeted patch
            ir2, errors2, warnings2 = _patch_attempt(problem, ir, warnings, trace)
        # keep the better attempt: no errors first, then fewer warnings; on a tie the retry wins
        if (bool(errors2), len(warnings2)) <= (bool(errors), len(warnings)):
            ir, errors, warnings = ir2, errors2, warnings2
            trace["used_attempt"] = 2
        else:
            trace["used_attempt"] = 1
    if errors:
        raise HybridError("invalid IR after retry: " + "; ".join(errors)[:1000])

    decoder, answer_vars = make_decoder(problem, ir)
    try:
        result = run_solver(ir, answer_vars)
    except ValueError as e:                              # the solver rejected the IR
        raise HybridError(f"solver rejected the IR: {e}") from e
    trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "answer_variables": sorted(answer_vars) if answer_vars else None,
                       "first_solution": result["solutions"][0] if result["solutions"] else None,
                       "second_solution": result["solutions"][1] if len(result["solutions"]) > 1 else None}
    if "unsat_core" in result:
        trace["solver"]["unsat_core"] = result["unsat_core"]

    answer, method = present(problem, ir, result, decoder)
    trace["presentation"] = method
    return {"answer": answer, "trace": trace}
