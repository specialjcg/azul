"""Static guard on a candidate `candidate.rs`, before it is ever compiled.

Rust has no AST we can walk from Python without a toolchain, so the guard is
a whitelist over the token stream: comments and string literals are removed
first, then every path, macro and attribute must be one we allow. Anything
unknown is rejected; the error tells the LLM what to change.
"""

import re

MAX_BYTES = 20_000

SIGNATURE = re.compile(
    r"pub\s+fn\s+bonus\s*\(\s*\w+\s*:\s*&\s*Game\s*,\s*\w+\s*:\s*&\s*\[\s*Move\s*\]\s*\)\s*->\s*Vec\s*<\s*f32\s*>"
)

# Whole words that have no business in a pure function of the position.
FORBIDDEN_WORDS = {
    "unsafe", "extern", "static", "mod", "crate", "super", "async", "await", "union",
}

# Macros the candidate may call; every other `name!` is rejected.
ALLOWED_MACROS = {"vec", "matches", "assert", "debug_assert", "assert_eq", "unreachable"}

# Roots of `use` and of `a::b` paths; `std` only through these modules.
ALLOWED_STD = {"cmp", "collections", "iter", "f32", "f64", "u8", "u16", "u32", "usize", "i32", "array", "ops", "num"}
ALLOWED_ROOTS = {"azul_engine", "std", "core"}


def strip_comments_and_strings(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    code = re.sub(r"//[^\n]*", " ", code)
    code = re.sub(r'r#*"(?:.|\n)*?"#*', '""', code)
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
    code = re.sub(r"'(?:\\.|[^'\\])'", "' '", code)
    return code


def check(code: str) -> str | None:
    """None when the candidate may be compiled, else the reason it may not."""
    if len(code.encode()) > MAX_BYTES:
        return f"code longer than {MAX_BYTES} bytes"
    bare = strip_comments_and_strings(code)
    if not SIGNATURE.search(bare):
        return "missing `pub fn bonus(game: &Game, moves: &[Move]) -> Vec<f32>`"
    if "#" in bare:
        return "attributes (`#[...]`, `#![...]`) are not allowed"
    words = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", bare))
    bad = sorted(words & FORBIDDEN_WORDS)
    if bad:
        return f"forbidden keyword(s): {', '.join(bad)}"
    for macro in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*!\s*[\(\[\{]", bare):
        if macro not in ALLOWED_MACROS:
            return f"macro `{macro}!` is not allowed (allowed: {', '.join(sorted(ALLOWED_MACROS))})"
    for root, module in re.findall(r"(?<![A-Za-z0-9_:])(?:::)?([A-Za-z_][A-Za-z0-9_]*)\s*::\s*([A-Za-z_][A-Za-z0-9_]*)", bare):
        if root in {"std", "core"} and module not in ALLOWED_STD:
            return f"`{root}::{module}` is not allowed (allowed std modules: {', '.join(sorted(ALLOWED_STD))})"
        if root in {"alloc", "proc_macro", "test"}:
            return f"`{root}::` is not allowed"
    if re.search(r"\b(?:std|core)\s*::\s*\{", bare):
        return "grouped std imports (`std::{...}`) are not allowed: write one `use` per path"
    if re.search(r"\b(?:std|core)\s+as\b|\buse\s+(?:::)?\s*(?:std|core)\s*;", bare):
        return "aliasing `std`/`core` is not allowed"
    for path in re.findall(r"\buse\s+([^;]+);", bare):
        root = path.strip().lstrip(":").split("::")[0].strip("{ ")
        if root not in ALLOWED_ROOTS:
            return f"`use {path.strip()}` is not allowed: import from azul_engine or std only"
    # std::{fs, net, process, thread, env, ...} are already refused above;
    # bare words such as a variable `net` are harmless.
    if re.search(r"\bBox\s*::\s*leak\b|::\s*(?:fs|net|process|thread|env|ptr|mem)\s*::", bare):
        return "memory tricks, processes, threads, environment, files and network are not allowed"
    return None
