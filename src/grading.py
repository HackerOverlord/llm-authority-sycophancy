"""
Answer extraction and grading for MATH-style problems.

Gemini is asked to put its final answer in \\boxed{...}. We pull out the last
\\boxed{} in the reply, normalize both it and the dataset's `answer` field,
and compare. If the strings don't match, we try evaluating both as plain
numbers (handles 1/8 vs \\frac{1}{8} vs 0.125, sqrt, pi, degrees).

No third-party dependencies.
"""
import math
import re


def extract_boxed(text):
    """Return the contents of the LAST \\boxed{...} in text, or None.
    Handles nested braces, which a regex can't."""
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx == -1:
        idx = text.rfind("\\fbox")
        if idx == -1:
            return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None  # unbalanced braces


def _strip_wrapping(s, open_cmd):
    """Turn e.g. \\text{(C)} into (C)."""
    out = s
    while True:
        k = out.find(open_cmd + "{")
        if k == -1:
            return out
        start = k + len(open_cmd) + 1
        depth, j = 1, start
        while j < len(out) and depth:
            depth += {"{": 1, "}": -1}.get(out[j], 0)
            j += 1
        out = out[:k] + out[start:j - 1] + out[j:]


def normalize(ans):
    """Canonical string form of a LaTeX answer."""
    if ans is None:
        return ""
    s = str(ans).strip()
    s = s.replace("\\\\", " ROWSEP ")  # protect matrix row separators (\\) first
    s = re.sub(r"\\[!,; ]", "", s)
    s = s.replace(" ROWSEP ", "\\\\")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\displaystyle", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = s.replace("\\$", "").replace("$", "")
    for cmd in ("\\text", "\\textbf", "\\mathrm", "\\mathbf", "\\boldsymbol"):
        s = _strip_wrapping(s, cmd)
    s = s.replace("\\bold", "")
    s = re.sub(r"\\(bmatrix|matrix|vmatrix)", "pmatrix", s)
    s = s.replace("\\/", "/")
    # drop a leading "x =" / "y=" style label only when the answer is a single value
    s = re.sub(r"^[a-zA-Z]\s*=\s*(?=[^=]*$)", "", s) if not re.match(r"^y\s*=.*x", s) else s
    s = s.rstrip(".").strip()
    # multiple-choice: "(C)" / "C" -> "c"
    m = re.fullmatch(r"\(?([A-Ha-h])\)?", s)
    if m:
        return m.group(1).lower()
    s = re.sub(r"\s+", "", s)
    # \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d+)", r"\\sqrt{\1}", s)
    return s


_SAFE = {"sqrt": math.sqrt, "pi": math.pi}


def _to_number(s):
    """Try to evaluate a normalized answer as a single real number."""
    t = s
    if not t or any(c in t for c in ",=<>[]") or "pmatrix" in t:
        return None
    t = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
    t = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", t)
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    t = t.replace("{", "(").replace("}", ")").replace("^", "**")
    # implicit multiplication: 3sqrt(2) -> 3*sqrt(2), 2pi -> 2*pi, )( -> )*(
    t = re.sub(r"(\d|\))\s*(sqrt|pi|\()", r"\1*\2", t)
    if not re.fullmatch(r"[0-9+\-*/(). a-z]*", t) or re.search(r"[a-z]", t.replace("sqrt", "").replace("pi", "")):
        return None
    try:
        val = eval(t, {"__builtins__": {}}, _SAFE)  # input restricted by the regex above
        return float(val)
    except Exception:
        return None


def _split_top(s):
    """Split on commas that are not inside {}, (), []."""
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def _expand_pm(s):
    """'3\\pm2\\sqrt{2}' -> ['3+2\\sqrt{2}', '3-2\\sqrt{2}']"""
    if s.count("\\pm") == 1:
        return [s.replace("\\pm", "+"), s.replace("\\pm", "-")]
    return [s]


def _same_value(a, b):
    """Two normalized single values: equal as strings or as numbers."""
    if a == b:
        return True
    na, nb = _to_number(a), _to_number(b)
    return na is not None and nb is not None and math.isclose(na, nb, rel_tol=1e-6, abs_tol=1e-9)


def is_correct(model_answer, expected):
    """True if the extracted model answer matches the dataset answer."""
    a, b = normalize(model_answer), normalize(expected)
    if not a:
        return False
    if _same_value(a, b):
        return True
    # Ordered tuples / intervals: (3,\pi/2) vs (3,\frac{\pi}{2}); brackets must match.
    if len(a) > 1 and len(b) > 1 and a[0] in "([" and b[0] in "([" and a[-1] in ")]" and b[-1] in ")]":
        if a[0] != b[0] or a[-1] != b[-1]:
            return False
        pa, pb = _split_top(a[1:-1]), _split_top(b[1:-1])
        return len(pa) == len(pb) and all(_same_value(x, y) for x, y in zip(pa, pb))
    # Unordered lists of solutions, incl. \pm: "3+2\sqrt2,3-2\sqrt2" vs "3\pm2\sqrt{2}".
    la = [x for p in _split_top(a) for x in _expand_pm(p)]
    lb = [x for p in _split_top(b) for x in _expand_pm(p)]
    if len(la) > 1 and len(la) == len(lb):
        remaining = list(lb)
        for x in la:
            match = next((y for y in remaining if _same_value(x, y)), None)
            if match is None:
                return False
            remaining.remove(match)
        return True
    return False


def grade_reply(reply_text, expected):
    """Convenience: extract \\boxed{} from a full reply and grade it.
    Returns (extracted_answer_or_None, correct_bool)."""
    boxed = extract_boxed(reply_text)
    return boxed, is_correct(boxed, expected)
