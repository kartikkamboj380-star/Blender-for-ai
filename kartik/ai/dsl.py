# SPDX-License-Identifier: GPL-2.0-or-later
# KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
"""The structured-command expression layer.

Two related things live here:

* :func:`compile_expression` -- a *safe* arithmetic expression evaluator used for drivers,
  per-frame parameter curves and one-off agent math. It compiles to a code object restricted to
  a whitelist of names/functions (no attribute access, no imports, no calls into the runtime),
  so an expression coming from a model can never touch the filesystem.

* :func:`run_script` -- the KARTIK command script format: a small line-based batch language
  that an LLM can emit reliably (one statement per line, ``#`` comments, ``$name`` variables
  holding JSON payloads) and that maps 1:1 onto the command registry. This is the "structured
  commands without mouse or keyboard" surface: a whole film is one text file.

Examples::

    location[2] = 0.4 * sin(frame / 8) + 0.2
    $cam = camera.create(name="hero", lens=35, aim=[0,0,1])
    render.profile(profile="balanced", frames=[1, 48])
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from typing import Any, Callable

from ..errors import ValidationError

__all__ = ["compile_expression", "eval_env", "safe_eval", "run_script", "parse_script",
           "ALLOWED_NAMES", "ScriptResult"]

# --------------------------------------------------------------------- expression evaluator

_BIN = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv, ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
        ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}

_SAFE_FUNCS: dict[str, Callable] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin,
    "acos": math.acos, "atan": math.atan, "atan2": math.atan2, "sinh": math.sinh,
    "cosh": math.cosh, "tanh": math.tanh, "exp": math.exp, "log": math.log,
    "log2": math.log2, "log10": math.log10, "sqrt": math.sqrt, "cbrt": lambda x: x ** (1 / 3),
    "pow": pow, "abs": abs, "min": min, "max": max, "clamp": lambda v, a, b: max(a, min(b, v)),
    "floor": math.floor, "ceil": math.ceil, "round": round, "lerp": lambda a, b, t: a + (b - a) * t,
    "smoothstep": lambda t: t * t * (3 - 2 * t),
    "mod": math.fmod, "sign": lambda x: (x > 0) - (x < 0),
    "mix": lambda a, b, t: a + (b - a) * t,
    "step": lambda e, x: 1.0 if x >= e else 0.0,
    "pingpong": lambda x, length=1.0: abs((x % (2 * length)) - length),
    "noise": lambda x: 0.5 + 0.5 * math.sin(x * 12.9898) * math.sin(x * 4.1414 + 1.7),
    "deg": math.degrees, "rad": math.radians, "pi": math.pi, "tau": math.tau, "e": math.e,
}
#: statement kinds the command-script language understands (reported in kas.capabilities())
STATEMENTS = ("op", "call", "for", "each", "if", "let", "print", "comment", "run")

ALLOWED_NAMES = sorted(set(_SAFE_FUNCS) | {"frame", "t", "time", "x", "y", "z", "self", "base",
                                           "fps", "index", "seed", "value"})


class _Expr(ast.NodeVisitor):
    """Evaluate a restricted arithmetic AST. Anything outside the whitelist raises."""

    def __init__(self, env: dict):
        self.env = env

    def visit(self, node):  # noqa: D401 - dispatch
        method = "visit_" + type(node).__name__
        fn = getattr(self, method, None)
        if fn is None:
            raise ValidationError(f"expression element not allowed: {type(node).__name__}")
        return fn(node)

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float, bool, str, type(None))):
            return node.value
        raise ValidationError("only numeric/string constants are allowed")

    def visit_Name(self, node):
        if node.id in self.env:
            return self.env[node.id]
        if node.id in _SAFE_FUNCS and callable(self.env.get(node.id, _SAFE_FUNCS[node.id])):
            return _SAFE_FUNCS[node.id]
        raise ValidationError(f"unknown name {node.id!r} in expression",
                              detail={"allowed": ALLOWED_NAMES})

    def visit_BinOp(self, node):
        op = _BIN.get(type(node.op))
        if op is None:
            raise ValidationError(f"operator {type(node.op).__name__} not allowed")
        return op(self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node):
        op = _UNARY.get(type(node.op))
        if op is None:
            raise ValidationError(f"unary operator {type(node.op).__name__} not allowed")
        return op(self.visit(node.operand))

    def visit_Compare(self, node):
        left = self.visit(node.left)
        total = True
        for op, comp in zip(node.ops, node.comparators):
            fn = _CMP.get(type(op))
            if fn is None:
                raise ValidationError("comparison operator not allowed")
            right = self.visit(comp)
            total = total and fn(left, right)
            left = right
        return bool(total)

    def visit_BoolOp(self, node):
        vals = [self.visit(v) for v in node.values]
        return any(vals) if isinstance(node.op, ast.Or) else all(vals)

    def visit_IfExp(self, node):
        return self.visit(node.body) if self.visit(node.test) else self.visit(node.orelse)

    def visit_Call(self, node):
        fn = self.visit(node.func)
        if fn not in _SAFE_FUNCS.values() and not (callable(fn) and getattr(fn, "__module__", "") == "math"):
            if fn not in _SAFE_FUNCS.values():
                raise ValidationError("only the whitelisted math functions may be called")
        args = [self.visit(a) for a in node.args]
        if node.keywords and args:
            raise ValidationError("cannot mix positional and keyword arguments in expressions")
        try:
            return fn(*args) if not node.keywords else \
                fn(**{k.arg: self.visit(k.value) for k in node.keywords})
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            raise ValidationError(f"expression evaluation failed: {e}") from e

    def visit_Tuple(self, node):
        return tuple(self.visit(e) for e in node.elts)

    def visit_List(self, node):
        return [self.visit(e) for e in node.elts]

    def visit_Subscript(self, node):
        seq = self.visit(node.value)
        key = self.visit(node.slice)
        try:
            return seq[key]
        except (IndexError, KeyError, TypeError) as e:
            raise ValidationError(f"subscript failed: {e}") from e

    def visit_Attribute(self, node):
        raise ValidationError("attribute access is not allowed in expressions")


def compile_expression(text: str) -> Callable[[dict], Any]:
    """Compile ``text`` into ``f(env) -> value`` with the restricted evaluator.

    Accepts a bare expression (``frame / 12``) or an assignment form
    (``location[2] = 0.4 * sin(frame / 8)``) -- in the latter case the right-hand side is used.
    """
    src = (text or "").strip()
    if not src:
        raise ValidationError("empty expression")
    if "=" in src and "==" not in src and "!=" not in src and "<=" not in src and ">=" not in src:
        src = src.split("=", 1)[1].strip()
    src = src.replace("^", "**")  # agents habitually write XOR as power
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise ValidationError(f"expression syntax error: {e.msg} (col {e.offset})") from e
    for node in ast.walk(tree):
        if isinstance(node, (ast.Lambda, ast.Await, ast.Yield, ast.NamedExpr, ast.Starred,
                             ast.Dict, ast.Set, ast.Slice)):
            raise ValidationError(f"{type(node).__name__} is not allowed in expressions")
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Attribute, ast.Subscript)):
            raise ValidationError("method calls are not allowed in expressions")

    def runner(env: dict | None = None):
        return _Expr({**_SAFE_FUNCS, **(env or {})}).visit(tree)

    runner.source = src  # type: ignore[attr-defined]
    return runner


def eval_env(**overrides) -> dict:
    """Standard environment for driver evaluation."""
    env = {"frame": 1.0, "t": 0.0, "time": 0.0, "x": 0.0, "y": 0.0, "z": 0.0,
           "base": 0.0, "value": 0.0, "fps": 24.0, "index": 0, "seed": 0}
    env.update({k: v for k, v in overrides.items() if v is not None})
    return env


def safe_eval(text: str, env: dict | None = None) -> Any:
    return compile_expression(text)(env or eval_env())


# --------------------------------------------------------------------- command scripts

_LINE = re.compile(r"^\s*(?:(?P<var>\$\w+)\s*=\s*)?(?P<name>[\w.]+)\s*(?P<args>.*)$")
# Bracket-aware key=value scanner. Agents write both ``a=1, b=[1,2]`` and ``a=1 b=[1, 2]``, and a
# naive ``.+?`` split-on-comma would chop inside lists, so each value is matched as one atomic unit:
# a bracketed group, a quoted string, or a bare token with no spaces or commas.
# A single already-split token: ``name=value`` (keys may be property paths like rotation_euler[2]).
_KV_ONE = re.compile(r"^(?P<key>[\w.\-/]+(?:\[[^\[\]]*\])?)\s*=\s*(?P<val>.+)$", re.S)
# One element of a comma-separated vector: a number, a bare word, a $ref or a quoted string.
_READABLE = re.compile(
    r"""^(?:
           -?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?   # 0, -1.5, 2e3
         | \$[A-Za-z_]\w*(?:\[[^\[\]]*\])?              # $cam, $pos[1]
         | [A-Za-z_][A-Za-z0-9_.\-/]*                       # hero, brass
         | "(?:[^"\\]|\\.)*" | '(?:[^'\\]|\\.)*'      # "a b"
         )$""",
    re.VERBOSE | re.UNICODE,
)

_KV = re.compile(
    r"(?P<key>[\w\-]+)\s*=\s*(?P<val>\[[^\[\]]*\]|\([^\()]*\)|\{[^{}]*\}"
    r"|\"[^\"]*\"|'[^']*'"
    r"|[A-Za-z_][\w.\-/]*\[[^\[\]]*\]"      # property path: rotation_euler[2], material.roughness
    r"|[^\s,=]+)"
)


class ScriptResult(dict):
    """Dict with ``ok``/``error`` helpers so callers can treat rows uniformly."""


def parse_script(text: str) -> list[dict]:
    """Parse a KARTIK command script into ``[{var, command, args}, ...]``.

    Grammar (one statement per line)::

        # comment
        $cam = camera.create(name="hero", lens=35, aim=[0, 0, 1])
        camera.move(object=$cam, path="orbit_left", frames=[1, 96])
        render.profile(profile="draft")
        include "extra.kas"            # inline another script
        { "command": "scene.set", "args": {...} }   # raw JSON also accepted

    Values are JSON literals; unquoted ``$name`` refers to an earlier result.
    """
    statements: list[dict] = []
    pending: list[str] = []
    for raw_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if line.startswith("---") or line.startswith("```"):
            continue
        # allow multi-line statements by buffering until brackets balance
        pending.append(line)
        joined = " ".join(pending)
        if joined.count("[") + joined.count("(") + joined.count("{") != \
           joined.count("]") + joined.count(")") + joined.count("}"):
            continue
        pending = []
        statements.append(_parse_line(joined, raw_no))
    if pending:
        raise ValidationError(f"unbalanced brackets at end of script: {' '.join(pending)!r}")
    return statements


def _parse_line(line: str, lineno: int) -> dict:
    line = line.strip().rstrip(";")
    if line.startswith("{"):  # raw JSON-RPC-ish form
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValidationError(f"line {lineno}: bad JSON statement: {e}") from e
        return {"var": obj.get("$"), "command": obj.get("command") or obj.get("method"),
                "args": obj.get("args") or obj.get("params") or {}}
    m = _LINE.match(line)
    if not m:
        raise ValidationError(f"line {lineno}: cannot parse statement {line!r}")
    var, name, rest = m.group("var"), m.group("name"), (m.group("args") or "").strip()
    if not name:
        raise ValidationError(f"line {lineno}: missing command name")
    args: dict[str, Any] = {}
    if rest.startswith("(") and rest.endswith(")"):
        rest = rest[1:-1]
    rest = rest.strip()
    positional: list[str] = []
    if rest:
        items = _split_top(rest)
        if any(item == "=" for item in items):
            for km in _KV.finditer(rest):          # "let n = 3": spaces around the equals sign
                key = km.group("key").replace("-", "_")
                args[key] = _parse_value(km.group("val").strip(), lineno, key)
        else:
            for item in items:
                km = _KV_ONE.match(item)
                if km:
                    args[km.group("key").replace("-", "_")] = _parse_value(
                        km.group("val"), lineno, km.group("key"))
                else:
                    positional.append(item)
    # ``object.add hero mesh cube size=1.5`` used to parse to ``{"size": 1.5}``: every bare token was
    # dropped because only key=value pairs were scanned, so the object arrived with no name and no
    # shape and the script still reported success.
    name, positional = _join_subcommand(name, positional)
    if positional:
        slots = _positional_slots(name)
        if not slots:
            # Unknown (or help-free) commands keep the old lenient behaviour: a ``let n = 3`` style
            # statement has no registry entry, and inventing an arity error for it would break scripts
            # that the router would then report on properly.
            return {"var": var, "command": name, "args": args}
        if len(positional) > len(slots):
            raise ValidationError(
                f"line {lineno}: {name!r} takes {len(slots)} positional argument(s), got "
                f"{len(positional)}: {' '.join(positional)!r}; pass the rest as key=value",
                detail={"positional": slots, "arguments": list(_help_args(name))},
            )
        for key, token in zip(slots, positional):
            if key in args:
                raise ValidationError(f"line {lineno}: {name!r} got {key!r} twice",
                                      detail={"positional": slots})
            args[key] = _parse_value(token, lineno, key)
    return {"var": var, "command": name, "args": args}


def _split_top(rest: str) -> list[str]:
    """Split an argument tail on top-level spaces, keeping brackets, tuples and quotes intact."""
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    quote = ""
    for ch in rest:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in " \t" and depth == 0:
            if "".join(buf).strip():
                items.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if "".join(buf).strip():
        items.append("".join(buf).strip())
    return items


def _registry():
    try:
        from .commands import COMMANDS, COMMAND_HELP
    except Exception:                                     # pragma: no cover - import cycle guard
        return {}, {}
    return COMMANDS, COMMAND_HELP


def _help_args(name: str) -> tuple[str, ...]:
    _, help_map = _registry()
    entry = help_map.get(name) or {}
    keys = entry.get("args") if isinstance(entry, dict) and "args" in entry else entry
    if isinstance(keys, dict):
        return tuple(str(k).replace("-", "_") for k in keys)
    return ()


def _positional_slots(name: str, limit: int = 4) -> list[str]:
    """Bare tokens fill the command's first declared arguments, in the order the help text lists them.

    Aliases are resolved first: the help table is keyed by canonical name, so ``build x`` looked up
    slots for ``build``, found none, and dropped the argument -- the command then failed on its own
    default (``unknown recipe ''``) with nothing pointing back to what the script actually said.
    """
    try:
        from .commands import canonical

        name = canonical(name)
    except Exception:                                     # pragma: no cover - unknown verb
        pass
    return list(_help_args(name))[:limit]


def _join_subcommand(name: str, positional: list[str]) -> tuple[str, list[str]]:
    """Accept the shorthand ``render still ...`` / ``scene new demo`` as ``render.still``."""
    commands, _ = _registry()
    if not commands or not positional:
        return name, positional
    try:
        from .commands import canonical

        resolved = canonical(name)
    except Exception:                                     # pragma: no cover
        return name, positional
    if resolved in commands or "." in resolved:
        return name, positional
    candidate = canonical(f"{name}.{positional[0]}")
    if candidate in commands:
        return candidate, positional[1:]
    return name, positional


def _parse_value(text: str, lineno: int, key: str):
    """Read one literal from a script line: JSON, Python-ish, a bare word, or a computed expression."""
    text = text.strip().rstrip(",")
    if text.startswith("$"):
        return {"$ref": text[1:]}
    if text.startswith("@"):                 # @expr(...) -> deferred per-frame expression
        from .animation import compile_expression as _ce  # noqa: F401  (kept for symmetry)

        return {"$expr": text[1:]}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # tolerate python-ish literals agents emit (tuples, dicts with single quotes)
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        pass
    # a bare identifier is a *string*, not an error: recipe=gold profile=draft object=cube are the
    # overwhelmingly common shapes, and rejecting them costs a round trip on every single call.
    # Vectors are the most common argument in a scene script, and agents write them three ways:
    # ``[0, 0, 1]`` (json), ``0,0,1`` (bare tuple -- literal_eval catches that one) and ``0,0,$n``
    # where an element is a variable reference, which neither parser accepts. Split it ourselves so a
    # coordinate list can carry bindings; run_script resolves the $refs afterwards.
    if text[:1] in "[({":
        closer = {"(": ")", "[": "]", "{": "}"}[text[0]]
        if text.endswith(closer) and text[0] == "[":
            parts = [p.strip() for p in text[1:-1].split(",") if p.strip()]
            if parts and all(_READABLE.match(p) for p in parts):
                return [_parse_value(p, lineno, key) for p in parts]
        raise ValidationError(f"line {lineno}: unbalanced brackets in value for {key!r}: {text!r}")
    if "," in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) > 1 and all(_READABLE.match(p) for p in parts):
            return [_parse_value(p, lineno, key) for p in parts]
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-/]*(\[[^\[\]]*\])?", text):
        return text
    raise ValidationError(f"line {lineno}: cannot read value for {key!r}: {text!r}")


def run_script(text: str, studio, *, stop_on_error: bool = True,
               events: Callable[[dict], None] | None = None) -> list[ScriptResult]:
    """Execute a command script against a :class:`kartik.studio.Studio` (or command router)."""
    results: list[ScriptResult] = []
    bindings: dict[str, Any] = {}

    def resolve(value):
        if isinstance(value, dict) and set(value) == {"$ref"}:
            name = value["$ref"]
            if name not in bindings:
                raise ValidationError(f"undefined variable ${name}")
            return bindings[name]
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v) for v in value]
        return value

    for stmt in parse_script(text):
        cmd = stmt["command"]
        args = resolve(stmt["args"])
        if cmd in ("include", "exec_file"):
            path = args.get("path") or (next(iter(args.values())) if args else "")
            with open(path) as fh:
                results.extend(run_script(fh.read(), studio, stop_on_error=stop_on_error,
                                          events=events))
            continue
        try:
            out = studio.call(cmd, args, source="script")
            row = ScriptResult(ok=True, command=cmd, result=out)
            if stmt["var"]:
                bindings[stmt["var"].lstrip("$")] = _extract_ref(out)
        except Exception as e:  # noqa: BLE001 - surfaced per-statement to the agent
            row = ScriptResult(ok=False, command=cmd, error=getattr(e, "to_dict", lambda: {"message": str(e)})())
            if stop_on_error:
                results.append(row)
                if events:
                    events({"type": "script_error", **row})
                break
        results.append(row)
        if events:
            events({"type": "script_step", "command": cmd, "ok": row["ok"]})
    return results


def _extract_ref(out: Any) -> Any:
    """A script variable binds to the most useful identifier of a result."""
    if isinstance(out, dict):
        for key in ("name", "object", "material", "camera", "job", "id", "path", "created"):
            if key in out:
                return out[key]
    return out
