"""Conservative MetaMathQA training-time outcome verifier.

Prepared training rows store 'training-only' in references; the actual SFT
response is in row['targets'][0]. Unlike GSM8K, MetaMathQA final answers can
contain fractions, pi, and radicals, so last-number scoring is invalid here.

Accepted forms must have an explicit 'The answer is:' final line, '####' label,
or a complete final LaTeX \\boxed{...}. Unrecognized answers are UNVERIFIABLE.
No generated text is executed or passed to sympy's string parsers.
"""

import ast
import re

VERIFIER_VERSION = "metamath-explicit-exact-v1"
_ANSWER = re.compile(r"(?i)(?:the\s+(?:final\s+)?answer\s+is\s*:?|final\s+answer\s*:)\s*")
_NUMBER_COMMAS = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")
_LATEX_FRACTION = ("\\frac", "\\dfrac", "\\tfrac")


def _braced(text, start):
    if start >= len(text) or text[start] != "{":
        raise ValueError("Expected a braced LaTeX expression")
    level = 0
    for pos in range(start, len(text)):
        if text[pos] == "{":
            level += 1
        elif text[pos] == "}":
            level -= 1
            if level == 0:
                return text[start + 1 : pos], pos + 1
    raise ValueError("Unbalanced LaTeX braces")


def _expand_latex(expression, limit=12):
    """Convert a small arithmetic LaTeX subset without evaluating it."""
    if limit <= 0:
        raise ValueError("LaTeX nesting too deep")
    result = []
    i = 0
    while i < len(expression):
        command = next((c for c in _LATEX_FRACTION if expression.startswith(c, i)), None)
        if command:
            j = i + len(command)
            while j < len(expression) and expression[j].isspace():
                j += 1
            numerator, j = _braced(expression, j)
            while j < len(expression) and expression[j].isspace():
                j += 1
            denominator, j = _braced(expression, j)
            result.append(
                "(("
                + _expand_latex(numerator, limit - 1)
                + ")/("
                + _expand_latex(denominator, limit - 1)
                + "))"
            )
            i = j
        elif expression.startswith("\\sqrt", i):
            j = i + len("\\sqrt")
            while j < len(expression) and expression[j].isspace():
                j += 1
            radicand, j = _braced(expression, j)
            result.append("sqrt(" + _expand_latex(radicand, limit - 1) + ")")
            i = j
        elif expression.startswith("\\boxed", i):
            j = i + len("\\boxed")
            while j < len(expression) and expression[j].isspace():
                j += 1
            inside, j = _braced(expression, j)
            result.append("(" + _expand_latex(inside, limit - 1) + ")")
            i = j
        elif expression[i] == "{":
            inner, j = _braced(expression, i)
            result.append("(" + _expand_latex(inner, limit - 1) + ")")
            i = j
        elif expression[i] == "}":
            raise ValueError("Unexpected closing LaTeX brace")
        else:
            result.append(expression[i])
            i += 1
    return "".join(result)


def _final_answer(text):
    if not isinstance(text, str) or not text.strip():
        return None
    # Prefer the last explicit answer label, not a number in reasoning.
    matches = list(_ANSWER.finditer(text))
    if matches:
        tail = text[matches[-1].end() :].strip()
        return tail.splitlines()[0].strip() if tail else None
    if "####" in text:
        tail = text.rsplit("####", 1)[1].strip()
        return tail.splitlines()[0].strip() if tail else None
    # Only a final box with no non-punctuation trailing content is accepted.
    last = text.rfind("\\boxed{")
    if last >= 0:
        try:
            inner, end = _braced(text, last + len("\\boxed"))
        except ValueError:
            return None
        if text[end:].strip(" \t\n.$!;,\\)\\]"):
            return None
        return inner
    return None


def _normalize(answer):
    if answer is None:
        raise ValueError("Missing final answer")
    if len(answer) > 180:
        raise ValueError("Answer too long")
    value = answer.strip()
    # A final answer may be wrapped in math delimiters or terminal punctuation.
    while value.endswith((".", ";", "!")):
        value = value[:-1].rstrip()
    for opener, closer in (("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if value.startswith(opener) and value.endswith(closer):
            value = value[len(opener) : -len(closer)].strip()
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\cdot", "*").replace("\\times", "*")
    value = value.replace("\\pi", "pi").replace("π", "pi")
    value = _expand_latex(value)
    value = _NUMBER_COMMAS.sub("", value)
    value = re.sub(r"\s+", "", value)
    value = value.replace("^", "**")
    # Allow implicit multiplication in '4pi', '2sqrt(3)', and '2(3+1)'.
    value = re.sub(r"(?<=\d)(?=pi\b|sqrt\()", "*", value)
    value = re.sub(r"(?<=\d)(?=\()", "*", value)
    value = re.sub(r"(?<=\))(?=\d|pi\b|sqrt\(|\()", "*", value)
    if len(value) > 240 or re.fullmatch(r"[0-9A-Za-z_+*/().-]+", value) is None:
        raise ValueError("Unsupported mathematical symbols or answer format")
    return value


def _expression(answer):
    """Build a bounded SymPy arithmetic tree from a strict Python AST allowlist."""
    import sympy as sp

    text = _normalize(answer)
    tree = ast.parse(text, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 80:
        raise ValueError("Math expression too complex")

    def eval_node(node, depth=0):
        if depth > 16:
            raise ValueError("Math expression nested too deeply")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name) and node.id == "pi":
            return sp.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = eval_node(node.operand, depth + 1)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            a = eval_node(node.left, depth + 1)
            b = eval_node(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                if b == 0:
                    raise ValueError("Division by zero")
                return a / b
            if isinstance(node.op, ast.Pow):
                if not b.is_Integer or abs(int(b)) > 8:
                    raise ValueError("Unsupported exponent")
                return a ** int(b)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt"
            and not node.keywords
            and len(node.args) == 1
        ):
            return sp.sqrt(eval_node(node.args[0], depth + 1))
        raise ValueError("Unrecognized mathematical AST operation")

    result = eval_node(tree.body)
    if result.has(sp.nan, sp.zoo, sp.oo, -sp.oo) or result.is_finite is False:
        raise ValueError("Nonfinite Math answer")
    return result


def parsed_answer(text):
    """Return a safe expression object, or None for unsupported answer types."""
    try:
        return _expression(_final_answer(text))
    except (ValueError, SyntaxError, TypeError, OverflowError, RecursionError, ZeroDivisionError):
        return None


def decoded_math_reference(row, tokenizer):
    if row.get("references") != ["training-only"]:
        raise ValueError(f"Unexpected MetaMath training reference for {row.get('id')}")
    targets = row.get("targets")
    if not isinstance(targets, list) or len(targets) != 1 or not targets[0]:
        raise ValueError(f"Missing MetaMath training target: {row.get('id')}")
    return tokenizer.decode(targets[0], skip_special_tokens=True)


def compare_math(row, tokenizer, native_prediction, hybrid_prediction):
    """Score both branches against one parsed reference; fail closed.

    A non-parsable reference/response produces an unverified result, not a
    false assertion of model failure/success. Returns no Python code execution.
    """
    import sympy as sp

    reference = decoded_math_reference(row, tokenizer)
    gold = parsed_answer(reference)
    if gold is None:
        return {
            "verifiable": False,
            "native_passed": False,
            "hybrid_passed": False,
            "reference_answer": None,
            "reason": "unsupported_math_reference",
        }
    native, hybrid = parsed_answer(native_prediction), parsed_answer(hybrid_prediction)

    def equivalent(candidate):
        if candidate is None:
            return False
        return bool(sp.simplify(candidate - gold) == 0)

    return {
        "verifiable": True,
        "native_passed": equivalent(native),
        "hybrid_passed": equivalent(hybrid),
        "reference_answer": str(gold),
        "reason": "math_verified",
    }
