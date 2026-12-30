"""Safe AST calculator + deterministic math skills for HOLO.

Zero external AI, zero API. Every calculation is done by code (Python AST / math),
so results are exact and repeatable:
- arithmetic, powers, roots, factorial, GCD/LCM, trig/log (Bangla & English digits)
- percentages ("20% of 500", "৫০০ এর ২০% কত?")
- statistics (average, sum, median, min, max)
- finance (discount, simple/compound interest, profit/loss, % change)
- quadratic & linear equations
- BMI and date differences / age
"""

from __future__ import annotations

import ast
import math
import operator
import re
from datetime import date, datetime, timedelta, timezone

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_FUNCTIONS = {
    "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
    "factorial": math.factorial, "gcd": math.gcd, "lcm": math.lcm,
    "min": min, "max": max, "pow": pow, "hypot": math.hypot,
    "radians": math.radians, "degrees": math.degrees,
}
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_TRANSLATE = str.maketrans({"×": "*", "÷": "/", "−": "-", "–": "-", "—": "-", "^": "**"})

_NUMBER = r"[0-9০-৯٠-٩]+(?:\.[0-9০-৯٠-٩]+)?"
_NUM = r"\d+(?:\.\d+)?"
_AUTO_RE = re.compile(r"^[\d\s+\-*/().,%^a-zA-Z!]+$")
_OP_RE = re.compile(r"[+\-*/^×÷−%!]|\b(?:sqrt|cbrt|sin|cos|tan|asin|acos|atan|log|ln|log10|log2|exp|abs|round|floor|ceil|factorial|gcd|lcm|min|max|pow|hypot)\s*\(")
_PREFIX_RE = re.compile(
    r"(?i)^\s*(?:hey\s+)?(?:holo[\s,:-]+)?"
    r"(?:what\s+is|what's|whats|calculate|compute|evaluate|solve|how\s+much\s+is|find|"
    r"হিসাব\s*করো?|গণনা\s*করো?|ক্যালকুলেটর|calculator|calc)\s*[:：=\-]?\s*"
)
_SUFFIX_RE = re.compile(
    r"(?i)\s*(?:এর\s*মান\s*কত|মান\s*কত|কত\s*হবে|কত|koto\s*hobe|koto|equals?|is\s+equal\s+to|হবে)\s*[?？।.!]*\s*$"
)
_IMPLICIT_PAREN_RE = re.compile(r"(\d|\))\s*(?=\()")
_IMPLICIT_FUNC_RE = re.compile(
    r"(\d)\s*(?=(?:sqrt|cbrt|sin|cos|tan|asin|acos|atan|log10|log2|log|ln|exp|abs|round|floor|ceil|factorial|gcd|lcm|min|max|pow|hypot|radians|degrees|pi|tau)\b)"
)
_FACT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)!")
_PERCENT_EXPR_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%(?!\s*[\d(a-zA-Z])")
_SQRT_SIGN_RE = re.compile(r"√\s*(?:\(([^()]+)\)|([0-9.]+))")
_LIST_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_DATE_RE = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
_FN_WORDS_RE = re.compile(
    r"\b(?:sqrt|cbrt|sin|cos|tan|asin|acos|atan|log10|log2|log|ln|exp|abs|round|floor|ceil|factorial|gcd|lcm|min|max|pow|hypot|radians|degrees|pi|tau)\b"
)


def format_number(value: float | int) -> str:
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("non-finite")
    if abs(num) < 1e-12:
        num = 0.0
    if abs(num - round(num)) < 1e-9 and abs(num) < 1e15:
        return f"{int(round(num)):,}"
    if abs(num) >= 1e15 or abs(num) < 1e-6:
        return f"{num:.6g}"
    return format(num, ".10g")


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return float(_CONSTANTS[node.id])
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("division by zero")
        try:
            out = float(_BIN_OPS[type(node.op)](left, right))
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError(str(exc)) from exc
        if not math.isfinite(out):
            raise ValueError("non-finite")
        return out
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
        fn = _FUNCTIONS[node.func.id]
        args = [_eval_node(a) for a in node.args]
        if fn is math.factorial:
            if len(args) != 1 or args[0] < 0 or args[0] > 170 or not float(args[0]).is_integer():
                raise ValueError("bad factorial arg")
            return float(math.factorial(int(args[0])))
        if node.func.id in {"gcd", "lcm"}:
            if len(args) < 2 or any((not float(a).is_integer()) or a < 0 for a in args):
                raise ValueError("bad integer args")
            return float(fn(*[int(a) for a in args]))
        if node.func.id == "round":
            if len(args) not in {1, 2}:
                raise ValueError("bad round args")
            if len(args) == 2:
                return float(round(args[0], int(args[1])))
            return float(round(args[0]))
        try:
            return float(fn(*args))
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            raise ValueError(str(exc)) from exc
    raise ValueError("unsupported")


def _prepare_expression(expr: str) -> str:
    cleaned = (expr or "").strip().rstrip("=?？").strip()
    cleaned = cleaned.translate(_DIGITS).translate(_TRANSLATE)
    cleaned = _SQRT_SIGN_RE.sub(lambda m: f"sqrt({m.group(1) or m.group(2)})", cleaned)
    cleaned = _FACT_RE.sub(r"factorial(\1)", cleaned)
    cleaned = _PERCENT_EXPR_RE.sub(r"(\1/100)", cleaned)
    cleaned = _IMPLICIT_PAREN_RE.sub(r"\1*", cleaned)
    cleaned = _IMPLICIT_FUNC_RE.sub(r"\1*", cleaned)
    return cleaned.strip()


def evaluate_expression(expr: str) -> float:
    cleaned = _prepare_expression(expr)
    if not cleaned or len(cleaned) > 300:
        raise ValueError("invalid length")
    result = _eval_node(ast.parse(cleaned, mode="eval"))
    if not math.isfinite(result):
        raise ValueError("non-finite")
    return result


def _strip_question(text: str) -> str:
    core = (text or "").strip()
    core = re.sub(r"(?i)\s*(?:=\s*)?[?？।]+?\s*$", "", core).strip()
    core = _PREFIX_RE.sub("", core).strip()
    core = _SUFFIX_RE.sub("", core).strip()
    core = re.sub(r"(?i)\s*(?:=\s*)?[?？।]+\s*$", "", core).strip()
    core = core.rstrip("= ").strip()
    return core


def _number(token: str) -> float:
    return float(token.translate(_DIGITS))


def try_auto_calculate(text: str) -> tuple[str, str] | None:
    """Returns (display_expression, formatted_result) or None when not a calculation."""
    raw = (text or "").strip()
    if not raw or len(raw) > 360:
        return None
    core = _strip_question(raw)
    if not core:
        return None

    # Percentage-of phrasing (Bangla / Banglish / English, both number orders)
    pct = None
    p1 = re.fullmatch(r"(?i)(" + _NUMBER + r")\s*(?:%|percent|শতাংশ|শতকরা|shotkora)\s*(?:of|এর|er|from)\s*(" + _NUMBER + r")", core)
    p2 = re.fullmatch(r"(?i)(" + _NUMBER + r")\s*(?:এর|er|-এর|-er|র)\s*(" + _NUMBER + r")\s*(?:%|percent|শতাংশ|শতকরা|shotkora)", core)
    if p1:
        pct = (_number(p1.group(1)), _number(p1.group(2)), p1.group(1), p1.group(2))
    elif p2:
        pct = (_number(p2.group(2)), _number(p2.group(1)), p2.group(2), p2.group(1))
    if pct is not None:
        rate, base, rate_s, base_s = pct
        try:
            val = format_number((rate / 100.0) * base)
        except Exception:
            return None
        return f"{rate_s}% of {base_s}", val

    display = core.translate(_DIGITS).translate(_TRANSLATE)
    cleaned = display.replace("−", "-").replace("–", "-").replace("—", "-")
    # Never treat dates / hyphenated IDs as subtraction
    if _DATE_RE.search(cleaned):
        return None
    if not cleaned or not _AUTO_RE.fullmatch(cleaned):
        return None
    if not re.search(r"\d", cleaned) or not _OP_RE.search(cleaned):
        return None
    stripped_fn = _FN_WORDS_RE.sub("", cleaned)
    if re.search(r"[a-zA-Z]{2,}", stripped_fn):
        return None
    try:
        val = format_number(evaluate_expression(cleaned))
    except Exception:
        return None
    return display, val


def try_stats_calculate(text: str) -> tuple[str, str] | None:
    """Fast deterministic average/sum/median/min/max of a number list."""
    raw = (text or "").strip()
    if not raw:
        return None
    translated = raw.translate(_DIGITS)
    m = re.search(
        r"(?i)\b(average|mean|avg|sum|total|median|min|minimum|max|maximum)\b\s*(?:of|for)?\s*[:=-]?\s*([-+\d.,\s]+)$",
        translated,
    )
    if not m:
        m = re.search(r"(গড়|গড়|যোগফল|মোট|মধ্যমা|সর্বনিম্ন|সর্বোচ্চ)\s*(?:বের\s*করো?|কত)?\s*[:=-]?\s*([-+\d.,\s]+)$", translated)
    if not m:
        return None
    nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", m.group(2).replace("+", " "))]
    if len(nums) < 2 or len(nums) > 500:
        return None
    word = m.group(1).lower()
    if word in {"average", "mean", "avg", "গড়", "গড়"}:
        label, val = "average", sum(nums) / len(nums)
    elif word in {"sum", "total", "যোগফল", "মোট"}:
        label, val = "sum", sum(nums)
    elif word in {"median", "মধ্যমা"}:
        s = sorted(nums)
        n = len(s)
        label, val = "median", (s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0)
    elif word in {"min", "minimum", "সর্বনিম্ন"}:
        label, val = "min", min(nums)
    else:
        label, val = "max", max(nums)
    shown = ", ".join(str(int(x)) if float(x).is_integer() else format(x, "g") for x in nums)
    return f"{label} of [{shown}]", format_number(val)


# ---------------------------------------------------------------------------
# Word-problem skills: discount, interest, profit/loss, equations, BMI, dates
# ---------------------------------------------------------------------------

def _normalize_math_text(text: str) -> str:
    t = (text or "").translate(_DIGITS)
    t = t.replace("−", "-").replace("–", "-").replace("—", "-").replace("×", "*").replace("÷", "/")
    t = t.replace("²", "^2").replace("³", "^3")
    return t.strip()


def _num_matches(text: str) -> list[tuple[float, int, int]]:
    out: list[tuple[float, int, int]] = []
    for m in re.finditer(r"\d+(?:[,_]\d{3})*(?:\.\d+)?", text):
        try:
            out.append((float(m.group(0).replace(",", "").replace("_", "")), m.start(), m.end()))
        except ValueError:
            continue
    return out


def try_discount(text: str) -> str | None:
    t = _normalize_math_text(text)
    if not re.search(r"(?i)\b(?:discount|off|dl|ছাড়|ছাড়)\b|discount|ছাড়|ছাড়", t):
        return None
    patterns = [
        r"(?i)(\d+(?:\.\d+)?)\s*(?:%|percent|শতাংশ)?\s*(?:discount|off|ছাড়|ছাড়)\s*(?:on|of|for|at|এর|er)?\s*(?:a\s+|an\s+|the\s+)?(?:price\s*(?:of)?\s*)?(?:tk\.?|taka|টাকা)?\s*(\d+(?:\.\d+)?)",
        r"(?i)(?:discount|ছাড়|ছাড়)\s*(?:of|on|at|এর|er)?\s*(\d+(?:\.\d+)?)\s*(?:%|percent|শতাংশ)\s*(?:on|of|for|এর|er)?\s*(?:price\s*)?(\d+(?:\.\d+)?)",
        r"(?i)(\d+(?:\.\d+)?)\s*(?:taka|tk\.?|টাকা)?\s*(?:er|এর|র)\s*(?:upor|উপর)?\s*(\d+(?:\.\d+)?)\s*(?:%|percent|শতাংশ)\s*(?:discount|ছাড়|ছাড়)",
    ]
    for i, pat in enumerate(patterns):
        m = re.search(pat, t)
        if not m:
            continue
        if i == 2:  # "1500 er 20% discount": price first, rate second
            price, rate = float(m.group(1)), float(m.group(2))
        else:
            rate, price = float(m.group(1)), float(m.group(2))
        if rate <= 0 or rate > 100 or price <= 0:
            continue
        disc = price * rate / 100.0
        final = price - disc
        return (
            f"💰 **{format_number(rate)}% discount on {format_number(price)}**\n"
            f"- Discount = {format_number(price)} × {format_number(rate)} ÷ 100 = **{format_number(disc)}**\n"
            f"- Final price = {format_number(price)} − {format_number(disc)} = **{format_number(final)}**"
        )
    return None


def try_interest(text: str) -> str | None:
    t = _normalize_math_text(text)
    low = t.lower()
    if not re.search(r"interest|\bsud\b|সুদ", low):
        return None
    is_compound = bool(re.search(r"compound|চক্রবৃদ্ধি|চক্রবৃদ্ধি|compound interest|chokrobriddhi", low))
    is_simple = bool(re.search(r"simple|সরল|সাধারণ", low))
    if not (is_compound or is_simple or re.search(r"interest|\bsud\b|সুদ", low)):
        return None

    nums = _num_matches(t)
    if len(nums) < 3:
        return None
    rate_info = None
    mr = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(?:%|percent|শতাংশ|shotkora|শতকরা)", t)
    if mr:
        rate_info = (float(mr.group(1)), mr.start(1), mr.end())
    else:
        mr = re.search(r"(?i)(?:at|rate|হার|দর)\s*(\d+(?:\.\d+)?)", t)
        if mr:
            rate_info = (float(mr.group(1)), mr.start(1), mr.end())

    time_info = None
    mt = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(?:years?|yrs?|bochor|bosor|বছর)", t)
    if mt:
        time_info = (float(mt.group(1)), mt.start(1), mt.end())
    else:
        mt = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(?:months?|mash|মাস)", t)
        if mt:
            time_info = (float(mt.group(1)) / 12.0, mt.start(1), mt.end())
    if rate_info is None or time_info is None:
        return None

    def overlaps(span: tuple[int, int], ref: tuple[int, int]) -> bool:
        return not (span[1] >= ref[1] and span[0] <= ref[0])  # candidate inside ref

    rate, rs, re_ = rate_info
    years, ts, te = time_info
    principal = None
    for val, s, e in nums:
        inside_rate = s >= rs and e <= re_
        inside_time = s >= ts and e <= te
        if inside_rate or inside_time:
            continue
        if val > 0:
            principal = val
            break
    if principal is None or rate <= 0 or years <= 0:
        return None

    p, r, n = format_number(principal), format_number(rate), format_number(years)
    if is_compound:
        amount = principal * ((1.0 + rate / 100.0) ** years)
        interest = amount - principal
        return (
            f"💰 **Compound interest** (P={p}, R={r}%, T={n} yr)\n"
            f"- A = P(1 + R/100)^T = {p} × (1 + {r}/100)^{n} = **{format_number(amount)}**\n"
            f"- Interest = A − P = **{format_number(interest)}**"
        )
    interest = principal * rate * years / 100.0
    total = principal + interest
    return (
        f"💰 **Simple interest** (P={p}, R={r}%, T={n} yr)\n"
        f"- I = P × R × T ÷ 100 = {p} × {r} × {n} ÷ 100 = **{format_number(interest)}**\n"
        f"- Total = P + I = {p} + {format_number(interest)} = **{format_number(total)}**"
    )


def try_profit_loss(text: str) -> str | None:
    t = _normalize_math_text(text)
    low = t.lower()
    if not re.search(r"cost|cp|c\.p\.|ক্রয়|ক্রয়|bought|কিনে|কিনেছি", low):
        return None
    if not re.search(r"selling|sp|s\.p\.|বিক্রয়|বিক্রয়|sold|বেচে|বেচেছি", low):
        return None
    cp_m = re.search(r"(?i)(?:cost(?:\s*price)?|c\.?p\.?|ক্রয়মূল্য|ক্রয়মূল্য)\s*(?:is|was|=|:)?\s*(?:tk\.?|taka|টাকা)?\s*(\d+(?:\.\d+)?)", t)
    sp_m = re.search(r"(?i)(?:selling(?:\s*price)?|s\.?p\.?|বিক্রয়মূল্য|বিক্রয়মূল্য)\s*(?:is|was|=|:)?\s*(?:tk\.?|taka|টাকা)?\s*(\d+(?:\.\d+)?)", t)
    if not cp_m:
        cp_m = re.search(r"(?i)(?:bought|কিনে|কিনেছি)[^0-9]{0,24}?(\d+(?:\.\d+)?)", t)
    if not sp_m:
        sp_m = re.search(r"(?i)(?:sold|বেচে|বেচেছি)[^0-9]{0,24}?(\d+(?:\.\d+)?)", t)
    if not cp_m or not sp_m:
        return None
    cp, sp = float(cp_m.group(1)), float(sp_m.group(1))
    if cp <= 0 or sp <= 0:
        return None
    diff = sp - cp
    pct = abs(diff) / cp * 100.0
    if diff >= 0:
        return (
            f"💰 **Profit** (CP={format_number(cp)}, SP={format_number(sp)})\n"
            f"- Profit = SP − CP = **{format_number(diff)}**\n"
            f"- Profit% = profit ÷ CP × 100 = **{format_number(pct)}%**"
        )
    return (
        f"💰 **Loss** (CP={format_number(cp)}, SP={format_number(sp)})\n"
        f"- Loss = CP − SP = **{format_number(-diff)}**\n"
        f"- Loss% = loss ÷ CP × 100 = **{format_number(pct)}%**"
    )


def try_percent_change(text: str) -> str | None:
    t = _normalize_math_text(text)
    m = re.search(
        r"(?i)(?:percent(?:age)?\s*(?:increase|decrease|change|growth)|শতকরা\s*(?:বৃদ্ধি|হ্রাস|পরিবর্তন))\s*(?:from)?\s*(\d+(?:\.\d+)?)\s*(?:to|থেকে|-+>|→)\s*(\d+(?:\.\d+)?)",
        t,
    )
    if not m:
        m = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(?:theke|থেকে|to)\s*(\d+(?:\.\d+)?)\s*(?:percent(?:age)?\s*(?:increase|decrease|change|growth)|শতকরা\s*(?:বৃদ্ধি|হ্রাস|পরিবর্তন))", t)
    if not m:
        return None
    old, new = float(m.group(1)), float(m.group(2))
    if old == 0:
        return None
    pct = (new - old) / abs(old) * 100.0
    kind = "increase" if pct > 0 else ("decrease" if pct < 0 else "no change")
    return f"📈 **Percentage {kind}**\n- Change% = (new − old) ÷ old × 100 = ({format_number(new)} − {format_number(old)}) ÷ {format_number(old)} × 100 = **{format_number(abs(pct))}% {kind}**"


def _parse_poly_side(side: str) -> tuple[float, float, float]:
    """Parse a linear/quadratic polynomial side into (a, b, c) for a*x^2 + b*x + c."""
    s = re.sub(r"\s+", "", side).replace("*", "")
    if not s:
        raise ValueError("empty side")
    terms = re.findall(r"[+-]?[^+-]+", s)
    if not terms or "".join(terms) != s:
        raise ValueError("bad terms")
    a = b = c = 0.0
    for term in terms:
        m = re.fullmatch(r"([+-]?)(\d*\.?\d*)(x(?:\^2)?)?", term)
        if not m:
            raise ValueError("bad term")
        sign_s, num_s, var = m.group(1), m.group(2), m.group(3)
        sign = -1.0 if sign_s == "-" else 1.0
        if num_s in ("", "."):
            num = 1.0
        else:
            num = float(num_s)
        if var == "x^2":
            a += sign * num
        elif var == "x":
            b += sign * num
        else:
            if var:
                raise ValueError("bad var")
            c += sign * num
    return a, b, c


def try_equation(text: str) -> str | None:
    t = _normalize_math_text(text)
    if "=" not in t:
        return None
    eq = re.sub(r"(?i)^\s*(?:hey\s+)?holo[\s,:-]+", "", t)
    eq = re.sub(r"(?i)^\s*(?:please\s+)?(?:solve|সমাধান\s*করো?|সমাধান)(?:\s*[:：]\s*|\s+)", "", eq).strip()
    if "=" not in eq or not re.search(r"(?i)\bx\b|x\^2|\d\s*x", eq):
        return None
    lhs, rhs = eq.split("=", 1)
    # keep only the first equation-ish segment (drop trailing question words)
    rhs = re.split(r"(?i)\s*(?:koto|কত|হবে|hobe|please|for\s+x|find|with|using)\b|[?？।]", rhs, maxsplit=1)[0].strip()
    lhs = lhs.strip()
    if not lhs or not rhs:
        return None
    try:
        a1, b1, c1 = _parse_poly_side(lhs)
        a2, b2, c2 = _parse_poly_side(rhs)
    except ValueError:
        return None
    a, b, c = a1 - a2, b1 - b2, c1 - c2
    def _poly(a_: float, b_: float, c_: float, quad: bool) -> str:
        parts: list[str] = []
        if quad:
            lead = "" if abs(a_ - 1) < 1e-12 else ("-" if abs(a_ + 1) < 1e-12 else format_number(a_))
            parts.append(f"{lead}x²")
            if abs(b_) > 1e-12:
                parts.append(f"{'+' if b_ > 0 else '−'} {format_number(abs(b_))}x")
            if abs(c_) > 1e-12:
                parts.append(f"{'+' if c_ >= 0 else '−'} {format_number(abs(c_))}")
        else:
            lead = "" if abs(a_ - 1) < 1e-12 else ("-" if abs(a_ + 1) < 1e-12 else format_number(a_))
            parts.append(f"{lead}x")
            if abs(b_) > 1e-12:
                parts.append(f"{'+' if b_ >= 0 else '−'} {format_number(abs(b_))}")
        return " ".join(parts)

    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return "✏️ এটা কোনো সমীকরণ হিসেবে সমাধান হয় না (x বাদ পড়ে গেছে)।" if re.search(r"[\u0980-\u09FF]", text) else "✏️ This is not solvable for x (the x terms cancel out)."
        x = -c / b
        return f"✏️ **Linear equation** {lhs.strip()} = {rhs.strip()}\n- {_poly(b, c, 0.0, quad=False)} = 0\n- x = -c ÷ b = **x = {format_number(x)}**"
    D = b * b - 4 * a * c
    a_s, b_s, c_s = format_number(a), format_number(b), format_number(c)
    head = f"✏️ **Quadratic equation:** {_poly(a, b, c, quad=True)} = 0"
    if D < -1e-12:
        return f"{head}\n- D = b² − 4ac = {format_number(D)} (< 0)\n- **No real roots** (two complex roots)."
    rD = math.sqrt(max(D, 0.0))
    if D > 1e-12:
        x1, x2 = (-b - rD) / (2 * a), (-b + rD) / (2 * a)
        lo, hi = sorted((x1, x2))
        roots = f"**x = {format_number(lo)}** or **x = {format_number(hi)}**"
    else:
        x1 = -b / (2 * a)
        roots = f"**x = {format_number(x1)}** (double root)"
    return (
        f"{head}\n- a = {a_s}, b = {b_s}, c = {c_s}; D = b² − 4ac = **{format_number(D)}**\n"
        f"- x = (−b ± √D) ÷ 2a → {roots}"
    )


def try_bmi(text: str) -> str | None:
    t = _normalize_math_text(text)
    if not re.search(r"(?i)\bbmi\b|বিএমআই|body\s*mass\s*index", t):
        return None
    mw = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(kilograms?|kgs?|কেজি|pounds?|lbs?|lb)(?![A-Za-z])", t)
    mh = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(centimeters?|centimetres?|cm|সেমি|meters?|metres?|m|feet|foot|ft|inches|inch|ইঞ্চি)(?![A-Za-z])", t)
    if not mw or not mh:
        return None
    w = float(mw.group(1))
    w_unit = mw.group(2).lower()
    if w_unit in {"lb", "lbs", "pound", "pounds"}:
        kg = w * 0.45359237
    else:
        kg = w
    h = float(mh.group(1))
    h_unit = mh.group(2).lower()
    if h_unit.startswith("cm") or h_unit in {"centimeter", "centimeters", "centimetre", "centimetres", "সেমি"}:
        meters = h / 100.0
    elif h_unit in {"ft", "feet", "foot"}:
        meters = h * 0.3048
    elif h_unit in {"inch", "inches", "ইঞ্চি"}:
        meters = h * 0.0254
    else:
        meters = h
    if not (20 <= kg <= 400 and 0.5 <= meters <= 2.5):
        return None
    bmi = kg / (meters * meters)
    if bmi < 18.5:
        cat = "Underweight"
    elif bmi < 25:
        cat = "Healthy range (18.5–24.9)"
    elif bmi < 30:
        cat = "Overweight"
    else:
        cat = "Obese"
    return (
        f"⚖️ **BMI calculation**\n"
        f"- Weight = {format_number(kg)} kg, Height = {format_number(meters)} m\n"
        f"- BMI = weight ÷ height² = {format_number(kg)} ÷ ({format_number(meters)})² = **{format_number(round(bmi, 2))}**\n"
        f"- Category: **{cat}**\n"
        f"*এটা শুধু সাধারণ তথ্য — স্বাস্থ্য নিয়ে সিদ্ধান্তের আগে ডাক্তারের পরামর্শ নিও।*"
    )


def _date_diff_reply(d1: date, d2: date) -> str:
    if d2 < d1:
        d1, d2 = d2, d1
    days = (d2 - d1).days
    weeks, rem = divmod(days, 7)
    return (
        f"📅 **Days between {d1.isoformat()} and {d2.isoformat()}**\n"
        f"- Difference = **{days:,} days** ({weeks:,} weeks {rem} days)"
    )


def try_date_math(text: str, tz_offset: int = 6) -> str | None:
    t = _normalize_math_text(text)
    dates = []
    for m in _DATE_RE.finditer(t):
        try:
            dates.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            return "📅 তারিখটা ঠিক নেই — সঠিক ফরম্যাট: YYYY-MM-DD (যেমন 2025-01-01)।"
    if not dates:
        return None
    low = t.lower()
    if len(dates) >= 2:
        return _date_diff_reply(dates[0], dates[1])
    today = datetime.now(timezone(timedelta(hours=tz_offset))).date()
    wants_age = bool(re.search(r"\bage\b|boyos|বয়স|বয়স|how\s+old", low))
    wants_since = bool(re.search(r"since|theke|থেকে|how\s+many\s+days|koto\s+din|কত\s*দিন|days", low))
    if not (wants_age or wants_since):
        return None
    d = dates[0]
    if d > today:
        return f"📅 {d.isoformat()} ভবিষ্যতের তারিখ — আজ {today.isoformat()}।"
    if wants_age:
        years = today.year - d.year
        months = today.month - d.month
        days = today.day - d.day
        while days < 0:
            months -= 1
            prev_last = today.replace(day=1) - timedelta(days=1)
            days += prev_last.day
            if months < -24:  # safety guard against odd dates
                break
        while months < 0:
            years -= 1
            months += 12
        return f"🎂 **Age** (from {d.isoformat()} to {today.isoformat()})\n- **{years} years, {months} months, {days} days**"
    return (
        f"📅 **Days since {d.isoformat()}** (up to {today.isoformat()})\n"
        f"- Total = **{(today - d).days:,} days**"
    )


def try_math_skill(text: str, tz_offset: int = 6) -> str | None:
    """One entry point for every deterministic math skill. Returns a formatted reply body."""
    for fn in (try_discount, try_interest, try_profit_loss, try_percent_change, try_bmi, try_equation):
        try:
            out = fn(text)
        except Exception:
            out = None
        if out:
            return out
    try:
        dd = try_date_math(text, tz_offset=tz_offset)
    except Exception:
        dd = None
    if dd:
        return dd
    stats = try_stats_calculate(text)
    if stats is not None:
        expr, val = stats
        return f"`{expr}` = **{val}** 🧮"
    calc = try_auto_calculate(text)
    if calc is not None:
        expr, val = calc
        return f"`{expr}` = **{val}** 🧮"
    return None
