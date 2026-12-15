"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(repair + validation, ONE retry with the errors)--> Z3 solver
                 --(presentation)--> answer

What was changed compared with the starter code:
    1. FORMALIZER_PROMPT: general modelling rules + four worked examples (none from any problem set);
       the model returns every constraint together with the condition it encodes.
    2. repair_ir() + validate_ir(): mechanical fixes (names with spaces/hyphens, '&&', '||', '=',
       impossible all_different), then a full check: domains, names, every constraint separately, typical
       mistakes of small models ("X == 5 or 6", a condition inside "objective").
    3. solve(): ONE retry: the whole IR is written again with the list of errors.
       An invalid JSON answer (LLMError, e.g. a looping model) is also an error that gets the retry.
    4. run_solver(): enumerates up to 10 solutions, so "unique" and "multiple" are told apart.
       For status "none" the unsat core (conflicting constraints) is recorded for the failure analysis.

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
  "labels": {"<number>": "<answer word>", ...}                             the answer word of every number
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Never put text in quotes inside an expression: everything is a number. Write "(X == 5) or (X == 6)", never "X == 5 or 6"."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. You answer only with JSON."

MODELLING_RULES = """How to encode (general rules):
R1. One integer variable for every key of the answer format, named exactly like the key. You may add helper variables.
R2. Answer words get numbers 1, 2, 3, ... in the order of the answer format; write them in "labels".
    Two-valued roles: 1 = knight / truth-teller, 0 = knave / liar.
R3. Days with several slots: slot numbers go day by day (see the labels). With P slots per day
    the day of X is (X - 1) // P and the part of the day is (X - 1) % P (0 = the first part).
    "same day": (X - 1) // P == (Y - 1) // P          "on an earlier day": (X - 1) // P < (Y - 1) // P
    "X is the first of all": X < Y for every other Y.          "X is the last of all": X > Y for every other Y.
R4. Positions: "directly before / right before": X + 1 == Y;  "next to / neighbouring": abs(X - Y) == 1;
    "somewhere in front of / before / earlier": X < Y.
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
IR:
{"variables": {"Algebra": [1, 6], "Biology": [1, 6], "Chemistry": [1, 6], "Drawing": [1, 6], "Ethics": [1, 6]},
 "all_different": [["Algebra", "Biology", "Chemistry", "Drawing", "Ethics"]],
 "constraints": [
  {"condition": "1. Ethics is the last lecture of the week.", "expr": "Ethics > Algebra and Ethics > Biology and Ethics > Chemistry and Ethics > Drawing"},
  {"condition": "2. Chemistry is in the slot directly after Algebra, on the same day.", "expr": "Algebra + 1 == Chemistry and (Algebra - 1) // 3 == (Chemistry - 1) // 3"},
  {"condition": "3. Drawing is on an earlier day than Biology.", "expr": "(Drawing - 1) // 3 < (Biology - 1) // 3"},
  {"condition": "4. Algebra is in a first slot.", "expr": "(Algebra - 1) % 3 == 0"}],
 "labels": {"1": "Tue first", "2": "Tue second", "3": "Tue third", "4": "Wed first", "5": "Wed second", "6": "Wed third"}}

Example 2.
Puzzle: Knights always tell the truth, knaves always lie. Ada says: "Bo is a knave." Bo says: "Ada and I are both knights." Cy says: "At least two of us three are knights."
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
IR:
{"variables": {"Olek": [1, 3], "Pavlo": [1, 3], "Rita": [1, 3], "cat": [1, 3], "dog": [1, 3], "parrot": [1, 3]},
 "all_different": [["Olek", "Pavlo", "Rita"], ["cat", "dog", "parrot"]],
 "constraints": [
  {"condition": "1. The cat owner lives directly to the left of Rita.", "expr": "cat + 1 == Rita"},
  {"condition": "2. Pavlo lives in house 3.", "expr": "Pavlo == 3"},
  {"condition": "3. Olek does not own the parrot.", "expr": "Olek != parrot"},
  {"condition": "4. The dog lives in house 3.", "expr": "dog == 3"}]}

Example 4.
Puzzle: Ivo, Jan and Kim picked 12 apples together. Each picked at least 2 apples and no two picked the same number. Ivo picked more than Kim. Kim picked at most 3.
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
Answer format: {answer_format}
{feedback}
Answer with the IR JSON only."""


# ----------------------------------------------------------------------------- helpers
def _ident(name: str) -> str:
    """'Wrap-up' -> 'Wrap_up', 'guitar case' -> 'guitar_case'."""
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(name).strip()).strip("_")
    if s and s[0].isdigit():
        s = "v_" + s
    return s


# ----------------------------------------------------------------------------- formalisation
def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = (f"\nA PREVIOUS ENCODING OF THIS PUZZLE WAS REJECTED.\n{feedback}\n"
          f"Write the whole IR again, fixing every listed problem; keep the parts that were correct.\n") \
        if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, rules=MODELLING_RULES, examples=FEW_SHOT,
                                      text=problem["text"], answer_format=problem["answer_format"], feedback=fb)
    # the retry is sampled with a little temperature: at 0.0 the model tends to repeat the same IR
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM, temperature=RETRY_TEMPERATURE if feedback else 0.0)
    ir = parsed.model_dump(exclude_none=True)
    ir["conditions"] = [c["condition"] for c in ir["constraints"]]      # kept for the analysis only
    ir["constraints"] = [c["expr"] for c in ir["constraints"]]
    return ir


# ----------------------------------------------------------------------------- repair, validation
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


def repair_ir(ir: dict) -> tuple[dict, list]:
    """Mechanical, meaning-preserving fixes. Returns (new_ir, list of fixes)."""
    fixes, ir = [], json.loads(json.dumps(ir))
    ir.setdefault("variables", {})
    if not isinstance(ir["variables"], dict):
        return ir, fixes
    # 1. names that are not identifiers ("Wrap-up", "guitar case")
    renames = {}
    for name in list(ir["variables"]):
        if not _IDENT.match(name):
            new = _ident(name)
            if new and new not in ir["variables"] and new not in renames.values():
                renames[name] = new
    if renames:
        _rename(ir, renames)
        fixes.append(f"renamed variables {renames}")
    # 2. an all_different group with more variables than values can never hold (e.g. knights in [0, 1])
    kept = []
    for g in ir.get("all_different", []) or []:
        sizes = [_domain_size(ir["variables"].get(x)) for x in g] if isinstance(g, list) else [None]
        if isinstance(g, list) and len(g) > 2 and all(s is not None for s in sizes) and len(g) > max(sizes):
            fixes.append(f"removed impossible all_different {g}: {len(g)} variables, {max(sizes)} values")
        else:
            kept.append(g)
    if "all_different" in ir:
        ir["all_different"] = kept
    # 3. operator spelling
    cons = []
    for c in ir.get("constraints", []):
        if not isinstance(c, str):
            cons.append(c)
            continue
        new = c.replace("&&", " and ").replace("||", " or ")
        new = re.sub(r"(?<![=!<>])=(?!=)", "==", new)          # single '=' -> '=='
        new = re.sub(r"!(?!=)", " not ", new)                    # '!' (not '!=') -> 'not'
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
        return f"{text}; allowed: numbers, variables, + - * // %, comparisons, and/or/not, abs()."
    except Exception as e:  # noqa: BLE001  (z3 sort errors etc.)
        return f"cannot be translated: {e}"
    return None


# ----------------------------------------------------------------------------- solver
def run_solver(ir: dict, limit: int = 10) -> dict:
    """Run Z3 on the IR. Returns {"status": ..., "solutions": [...], "objective": ...}.

    The starter code used limit=1 and therefore always said "unique". Here the solver enumerates up to
    `limit` solutions, so "unique" and "multiple" can be told apart.
    """
    core = solver_ir(ir)
    if core.get("objective"):
        return ir_solver.solve(core, limit=limit)
    zv, cons, _ = ir_solver.build(core)
    proj = list(zv.values())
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


def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format.

    The model translates the assignment. Status and objective are always taken from the solver.
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()
    prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(solver_ir(ir), ensure_ascii=False),
                                   assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


# ----------------------------------------------------------------------------- pipeline
def _attempt(problem: dict, feedback: Optional[str], trace: dict):
    """One formalisation attempt. Returns (ir or None, errors)."""
    entry = {"feedback": feedback} if feedback else {}
    try:
        raw_ir = formalize(problem, feedback)
    except llm.LLMError as e:
        msg = f"your answer was not valid IR JSON ({str(e)[:300]}). Keep the answer short."
        entry.update({"ir": None, "errors": [msg], "raw_model_output": (e.raw or "")[:4000]})
        trace["attempts"].append(entry)
        return None, [msg]
    ir, fixes = repair_ir(raw_ir)
    errors = validate_ir(ir, problem)
    entry.update({"ir": raw_ir, "errors": errors})
    if fixes:
        entry.update({"repairs": fixes, "repaired_ir": ir})
    trace["attempts"].append(entry)
    return ir, errors


def _feedback(errors: list) -> str:
    # the previous IR itself is NOT shown: a small model then tends to copy it unchanged;
    # every message already quotes the expression it is about
    return "\n".join(["Errors:"] + [f"- {e}" for e in errors])


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace = {"attempts": []}
    try:
        return _solve(problem, trace)
    except HybridError as e:
        e.trace = trace                                  # run.py stores it, so failed runs can be analysed
        raise


def _solve(problem: dict, trace: dict) -> dict:
    ir, errors = _attempt(problem, None, trace)
    if errors:                                           # ONE retry: the whole IR is written again with the errors
        ir, errors = _attempt(problem, _feedback(errors), trace)
    if errors:
        raise HybridError("invalid IR after retry: " + "; ".join(errors)[:1000])

    try:
        result = run_solver(ir)
    except ValueError as e:                              # the solver rejected the IR
        raise HybridError(f"solver rejected the IR: {e}") from e
    trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "first_solution": result["solutions"][0] if result["solutions"] else None,
                       "second_solution": result["solutions"][1] if len(result["solutions"]) > 1 else None}
    if "unsat_core" in result:
        trace["solver"]["unsat_core"] = result["unsat_core"]

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}
