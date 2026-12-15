"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver
                 --(presentation)--> answer

Done so far (the remaining TODO(team) parts follow the order of the starter code):
    1. FORMALIZER_PROMPT: general modelling rules + four worked examples (none from any problem set);
       the model returns every constraint together with the condition it encodes.

See docs/ir.md for the IR format.
"""
import json
from typing import Any, Optional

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


# ----------------------------------------------------------------------------- formalisation
def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems.\n" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, rules=MODELLING_RULES, examples=FEW_SHOT,
                                      text=problem["text"], answer_format=problem["answer_format"], feedback=fb)
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM, temperature=0.0)
    ir = parsed.model_dump(exclude_none=True)
    ir["conditions"] = [c["condition"] for c in ir["constraints"]]      # kept for the analysis only
    ir["constraints"] = [c["expr"] for c in ir["constraints"]]
    return ir


# ----------------------------------------------------------------------------- validation
def solver_ir(ir: dict) -> dict:
    """The part of the IR that ir_solver understands."""
    out = {k: ir[k] for k in SOLVER_KEYS if ir.get(k)}
    out["variables"] = ir["variables"]
    return out


def validate_ir(ir: dict, problem: Optional[dict] = None) -> list:
    """Return a list of human-readable error messages; an empty list means the IR is valid.

    TODO(team): domains, declared names, syntax of every constraint.
    """
    return []


# ----------------------------------------------------------------------------- solver
def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR. Returns {"status": ..., "solutions": [...], "objective": ...}.

    TODO(team): with limit=1 the solver stops after the first solution, so it reports "unique" even when
    several solutions exist. Think about what limit you need to tell "unique" from "multiple".
    """
    return ir_solver.solve(solver_ir(ir), limit=1)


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
def _attempt(problem: dict, trace: dict):
    """One formalisation attempt. Returns (ir, errors)."""
    raw_ir = formalize(problem)
    ir = raw_ir
    errors = validate_ir(ir, problem)
    trace["attempts"].append({"ir": raw_ir, "errors": errors})
    return ir, errors


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace = {"attempts": []}
    return _solve(problem, trace)


def _solve(problem: dict, trace: dict) -> dict:
    ir, errors = _attempt(problem, trace)
    # TODO: ONE retry with the errors as feedback
    if errors:
        raise HybridError("invalid IR: " + "; ".join(errors)[:1000])

    try:
        result = run_solver(ir)
    except ValueError as e:                              # the solver rejected the IR
        raise HybridError(f"solver rejected the IR: {e}") from e
    trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "first_solution": result["solutions"][0] if result["solutions"] else None}

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}
