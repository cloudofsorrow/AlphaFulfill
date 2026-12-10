"""Safe extraction and validation for v4 presolve/dispatch code."""

from __future__ import annotations

import ast
import re


def extract_code_block(text: str, language: str = "python") -> str:
    """Extract a fenced code block, accepting an unclosed fence or raw code."""
    pattern = rf"```(?:{language})?\s*\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return matches[0].strip()
    fallback = re.findall(r"```\w*\s*\n(.*?)```", text, re.DOTALL)
    if fallback:
        return fallback[0].strip()
    unclosed = re.search(rf"```(?:{language})?\s*\n(.*)$", text, re.DOTALL)
    if unclosed:
        return unclosed.group(1).strip()
    return text.strip()


DENIED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "builtins",
        "ftplib",
        "http",
        "importlib",
        "io",
        "os",
        "pathlib",
        "pickle",
        "requests",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "urllib",
    }
)

DANGEROUS_CALLS: frozenset[str] = frozenset(
    {"__import__", "eval", "exec", "compile", "open", "input"}
)

DANGEROUS_ATTRIBUTES: frozenset[str] = frozenset(
    {"system", "popen", "call", "run", "check_output", "check_call", "request", "urlopen"}
)


def extract_and_validate_presolve(
    llm_response: str,
    *,
    max_helpers: int | None = None,
    allowed_imports: frozenset[str] | set[str] | None = None,
) -> tuple[str | None, str]:
    """Extract code containing ``presolve(inst)``."""
    return _extract_and_validate(
        llm_response,
        required_name="presolve",
        required_args=["inst"],
        required_markers=["# PRESOLVE_PURPOSE:", "# ARTIFACT_DATA_SCHEMA:"],
        max_helpers=max_helpers,
        allowed_imports=allowed_imports,
    )


def extract_and_validate_dispatch(
    llm_response: str,
    *,
    max_helpers: int | None = None,
    allowed_imports: frozenset[str] | set[str] | None = None,
) -> tuple[str | None, str]:
    """Extract code containing ``dispatch(q, j, S, rng, artifact, t, T)``."""
    return _extract_and_validate(
        llm_response,
        required_name="dispatch",
        required_args=["q", "j", "S", "rng", "artifact", "t", "T"],
        required_markers=["# DISPATCH_STRATEGY:"],
        max_helpers=max_helpers,
        allowed_imports=allowed_imports,
    )


def _extract_and_validate(
    llm_response: str,
    *,
    required_name: str,
    required_args: list[str],
    required_markers: list[str],
    max_helpers: int | None,
    allowed_imports: frozenset[str] | set[str] | None,
) -> tuple[str | None, str]:
    allowed = set(allowed_imports) if allowed_imports is not None else None
    block = extract_code_block(llm_response)
    if not block:
        return None, "No code block found in LLM response."
    missing_markers = [marker for marker in required_markers if marker not in block]
    if missing_markers:
        return None, "Missing required code markers: " + ", ".join(missing_markers)

    try:
        tree = ast.parse(block)
    except SyntaxError as exc:
        return None, f"Syntax error: {exc}"

    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    target = next((n for n in funcs if n.name == required_name), None)
    if target is None:
        return None, f"No '{required_name}' function found."

    args = [a.arg for a in target.args.args]
    if len(args) < len(required_args) or args[: len(required_args)] != required_args:
        return (
            None,
            f"{required_name}() signature mismatch. Expected "
            f"({', '.join(required_args)}), got ({', '.join(args)})",
        )

    defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    helpers = [n for n in defs if getattr(n, "name", None) != required_name]
    if max_helpers is not None and len(helpers) > max_helpers:
        return None, f"Too many helper functions/classes: {len(helpers)} > {max_helpers}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if allowed is not None and root not in allowed:
                    return None, f"Disallowed import: '{alias.name}'"
                if allowed is None and root in DENIED_IMPORT_ROOTS:
                    return None, f"Unsafe import: '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if allowed is not None and root not in allowed:
                return None, f"Disallowed import from: '{node.module}'"
            if allowed is None and root in DENIED_IMPORT_ROOTS:
                return None, f"Unsafe import from: '{node.module}'"
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in DANGEROUS_CALLS:
                return None, f"Potentially unsafe call to '{func.id}' detected."
            if isinstance(func, ast.Attribute) and func.attr in DANGEROUS_ATTRIBUTES:
                return None, f"Potentially unsafe call to '{func.attr}' detected."

    return block, "OK"
