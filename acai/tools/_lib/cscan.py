"""Symbols of brace languages (C, C++, JS/TS, Java, Rust, Go, C#) with their line extents.

No parser: comments, strings and character literals are blanked (newlines kept), then
every ``{`` is classified by the text before it (since the last ``;``, ``{`` or ``}``):
``struct X``, ``class X``, ``namespace X``, ``enum X``, or a function header ending
with ``)`` (``int A::f(int x) const``). Control statements, lambdas and initializer
lists are not symbols. The matching ``}`` gives the extent.

Good enough to answer "show me ``SemanticAnalyser::exec``" without a grep + sed
chain (lython runs, 2026-12-28), and to give ``file_outline`` real line ranges.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

BRACE_EXTS = {".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".inl", ".ipp",
              ".cu", ".cuh", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".java", ".rs", ".go",
              ".cs", ".kt", ".swift", ".scala"}

_CONTROL = {"if", "for", "while", "switch", "catch", "do", "else", "try", "return",
            "sizeof", "decltype", "alignof", "static_assert", "defined", "elif", "foreach",
            "using", "synchronized", "match", "loop", "unsafe", "select", "case"}


def blank(src: str) -> str:
    """*src* with comments, string / char literals and preprocessor lines blanked."""
    out = list(src)
    i, n = 0, len(src)
    line_start = True
    while i < n:
        c = src[i]
        if line_start and c == "#" and src[i:i + 7] not in ("#region", "#endreg"):
            # a preprocessor directive (C family): blank to the end of line, with continuations
            j = i
            while j < n and src[j] != "\n":
                if src[j] == "\\" and j + 1 < n and src[j + 1] == "\n":
                    j += 2
                    continue
                j += 1
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
            continue
        if c == "\n":
            line_start = True
            i += 1
            continue
        if not c.isspace():
            line_start = False
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            j = n if j == -1 else j
            for k in range(i, j):
                out[k] = " "
            i = j
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            j = n if j == -1 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
            continue
        if c == "R" and i + 1 < n and src[i + 1] == '"' and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            # C++ raw string R"delim( ... )delim"
            m = re.match(r'R"([^(\s]{0,16})\(', src[i:])
            if m:
                end = src.find(")" + m.group(1) + '"', i + m.end())
                end = n if end == -1 else end + len(m.group(1)) + 2
                for k in range(i + 1, end):
                    if out[k] != "\n":
                        out[k] = " "
                i = end
                continue
        if c in "\"'`":
            if c == "'" and i > 0 and (src[i - 1].isalnum()) and i + 1 < n and src[i + 1].isalnum():
                # C++14 digit separator 1'000 / Rust lifetimes 'a: leave it
                i += 1
                continue
            q = c
            j = i + 1
            while j < n and src[j] != q:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == "\n" and q != "`":
                    break
                j += 1
            for k in range(i + 1, min(j, n)):
                if out[k] != "\n":
                    out[k] = " "
            i = j + 1
            continue
        i += 1
    return "".join(out)


@dataclass
class Symbol:
    kind: str                 # namespace | class | struct | union | enum | function | method | impl ...
    name: str                 # as written: f, A::f, operator==
    line_start: int
    line_end: int
    signature: str
    parent: str = ""          # enclosing class / namespace
    children: list["Symbol"] = field(default_factory=list)

    @property
    def qualified(self) -> str:
        return f"{self.parent}::{self.name}" if self.parent and "::" not in self.name else self.name

    def to_dict(self) -> dict:
        d = {"type": self.kind, "name": self.name, "line_start": self.line_start,
             "line_end": self.line_end, "signature": self.signature}
        if self.children:
            d["members"] = [c.to_dict() for c in self.children]
        return d


_TYPE_HEAD = re.compile(
    r"(?:^|[\s;}])(?:template\s*<.*>\s*)?(?:typedef\s+)?(?:export\s+)?(?:pub(?:\([^)]*\))?\s+)?"
    r"(?:public\s+|private\s+|protected\s+|internal\s+|static\s+|final\s+|abstract\s+|sealed\s+|partial\s+)*"
    r"(namespace|class|struct|union|enum(?:\s+class|\s+struct)?|interface|trait|impl|object|record)"
    r"(?:\s+\[\[[^\]]*\]\]|\s+alignas\([^)]*\)|\s+[A-Z_]+_API)?"
    r"(?:\s+([\w:.<>]+))?", re.S)
_FUNC_HEAD = re.compile(r"([~\w:.$<>]+|operator\s*[^\s(]+(?:\(\))?)\s*(?:<[^<>]*>)?\s*\($", re.S)


def _header(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _classify(head: str) -> tuple[str, str] | None:
    """(kind, name) of the block whose ``{`` follows *head*, or None."""
    h = head.strip()
    if not h:
        return None
    # initializer lists, assignments, lambdas, arrays: `= {`, `return {`, `[&](...) {`, `({`
    if h.endswith(("=", ",", "(", "[", "return", "?", ":")) and not h.endswith("::"):
        if not re.search(r"\)\s*:\s*$", h):          # a constructor's member init list ends with ':' too rarely
            return None
    m = _TYPE_HEAD.search(" " + h)
    if m and not re.search(r"\)\s*(const|noexcept|override|final|->.*)?\s*$", h.split("{")[0]):
        kind = m.group(1).split()[0]
        name = (m.group(2) or "").strip()
        name = re.split(r":(?!:)|(?<!:):", name)[0] if not name.endswith("::") else name
        if kind == "impl":
            # Rust: impl Trait for Type / impl Type
            mm = re.search(r"\bimpl(?:<[^>]*>)?\s+([\w:<>]+)(?:\s+for\s+([\w:<>]+))?", h)
            name = (mm.group(2) or mm.group(1)) if mm else name
        return kind, name or "(anonymous)"
    # function: text up to the matching '(' of the last ')' group
    body = re.sub(r"\s*(const|noexcept(\([^)]*\))?|override|final|volatile|mutable|&&|&|"
                  r"throw\([^)]*\)|->\s*[\w:<>*&\s,]+|requires .*|where .*|:\s*[\w:<>, ]+)\s*$", "", h)
    # strip a constructor's member-initializer list `) : a(1), b{2}`
    body = re.sub(r"\)\s*:(?!:)\s*[\w:]+(?:<[^{}()]*>)?\s*[({].*$", ")", body, flags=re.S)
    if not body.endswith(")"):
        # JS/TS/Go: `method() {`, `func (r T) Name(args) T {`, `=> {`
        if body.endswith("=>"):
            return None
        mret = re.search(r"\)\s*[\w.*\[\]<>, ()]*$", body)
        if not mret:
            return None
        body = body[: mret.start() + 1]
    depth = 0
    for i in range(len(body) - 1, -1, -1):
        if body[i] == ")":
            depth += 1
        elif body[i] == "(":
            depth -= 1
            if depth == 0:
                before = body[:i].rstrip()
                break
    else:
        return None
    mf = _FUNC_HEAD.search(before + "(")
    if not mf:
        return None
    name = mf.group(1).strip()
    last = re.split(r"::|\.", name)[-1]
    if last in _CONTROL or not re.match(r"[~\w$]|operator", last):
        return None
    if re.search(r"(^|\W)(new|delete|throw|return|co_return|co_await)\s*$", before[: mf.start()]):
        return None
    return "function", name


_ACCESS = re.compile(r"^(?:\s*(?:public|private|protected|signals|slots|Q_SLOTS|Q_SIGNALS)(?:\s+(?:slots|Q_SLOTS))?\s*:(?!:))+")
_INIT_BRACE = re.compile(r"\)\s*(?:noexcept\s*)?:(?!:)[^;{}]*[\w>]\s*$")


def stack_in_function(stack) -> bool:
    """Inside a function body (or an unknown block): nothing in there is a symbol."""
    return any((s is None and kind == "block") or (s is not None and s.kind in ("function", "method"))
               for s, kind in stack)


def scan(src: str) -> list[Symbol]:
    """The symbols of *src* (a brace-language file), nested by class / namespace."""
    text = blank(src)
    line_at = [0] * (len(text) + 1)
    ln = 1
    for i, ch in enumerate(text):
        line_at[i] = ln
        if ch == "\n":
            ln += 1
    line_at[len(text)] = ln

    roots: list[Symbol] = []
    # stack entries: (symbol or None, kind of the block)
    stack: list[tuple[Symbol | None, str]] = []
    seg_start = 0
    for i, ch in enumerate(text):
        if ch == ";":
            seg_start = i + 1
        elif ch == "{":
            head = text[seg_start:i]
            m_acc = _ACCESS.match(head)
            if m_acc:  # `public:` before a member: not part of it
                seg_start += m_acc.end()
                head = text[seg_start:i]
            if not stack_in_function(stack) and _INIT_BRACE.search(head):
                # `A::A(int a) : _a{a}, _b{} {`: a member's brace-init, the body comes later
                stack.append((None, "init"))
                continue
            parent_sym = next((s for s, _ in reversed(stack) if s is not None), None)
            in_function = stack_in_function(stack)
            if not in_function and re.fullmatch(r"\s*extern\s*(?:\S+\s*)?", head):
                stack.append((None, "transparent"))  # extern "C" { ... }
                seg_start = i + 1
                continue
            cls = None if in_function else _classify(head)
            if cls:
                kind, name = cls
                if kind == "function" and parent_sym is not None and parent_sym.kind in (
                        "class", "struct", "union", "interface", "trait", "impl", "object", "record"):
                    kind = "method"
                first_line = line_at[seg_start + (len(head) - len(head.lstrip()))]
                sym = Symbol(kind, name, first_line, line_at[i], _header(head)[:240],
                             parent=(parent_sym.qualified if parent_sym else ""))
                (parent_sym.children if parent_sym else roots).append(sym)
                stack.append((sym, kind))
            else:
                stack.append((None, "block"))
            seg_start = i + 1
        elif ch == "}":
            if stack:
                sym, kind = stack.pop()
                if kind == "init":
                    continue  # still in the constructor's head
                if sym is not None:
                    sym.line_end = line_at[i]
            seg_start = i + 1
    return roots


def walk(symbols: list[Symbol]):
    for s in symbols:
        yield s
        yield from walk(s.children)


def name_matches(sym: Symbol, query: str) -> bool:
    """``exec`` matches ``A::exec``; ``A::exec`` matches a method exec in class A."""
    q = query.replace(".", "::")
    qual = sym.qualified.replace(".", "::")
    if qual == q or sym.name == q:
        return True
    return qual.endswith("::" + q) or sym.name.endswith("::" + q)
