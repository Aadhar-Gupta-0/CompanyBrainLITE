"""Check the rubric's structure rules on every Python file of the project.

Reports, for every ``.py`` file outside hidden folders:

* functions or methods longer than ``MAX_FUNCTION_LINES`` lines
  (the body, excluding the docstring),
* functions, methods, classes and modules without a docstring.

Then runs ``pycodestyle`` (PEP 8) if it is installed. Usage::

    python tools/check_style.py
"""

import ast
import subprocess
import sys
from pathlib import Path


MAX_FUNCTION_LINES = 30
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKIPPED_PARTS = {".git", ".venv", "venv", "dist", "__pycache__",
                 ".brainlite_cache"}


def python_files():
    """Return every Python file of the project, sorted."""
    return sorted(path for path in PROJECT_ROOT.rglob("*.py")
                  if not SKIPPED_PARTS & set(path.parts))


def body_length(node):
    """Return the number of lines of a function body without docstring."""
    body = node.body
    if ast.get_docstring(node) is not None:
        body = body[1:]
    if not body:
        return 0
    return body[-1].end_lineno - body[0].lineno + 1


def check_file(path):
    """Return a list of problem descriptions for one file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    name = path.relative_to(PROJECT_ROOT).as_posix()
    problems = [] if ast.get_docstring(tree) else [f"{name}: no docstring"]
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
            continue
        where = f"{name}:{node.lineno} {node.name}"
        if ast.get_docstring(node) is None:
            problems.append(f"{where}: no docstring")
        if not isinstance(node, ast.ClassDef) and \
                body_length(node) > MAX_FUNCTION_LINES:
            problems.append(f"{where}: {body_length(node)} lines")
    return problems


def run_pycodestyle(files):
    """Run pycodestyle on the files; return its exit code."""
    try:
        import pycodestyle  # noqa: F401
    except ImportError:
        print("pycodestyle not installed; skipping the PEP 8 check.")
        return 0
    command = [sys.executable, "-m", "pycodestyle", *map(str, files)]
    return subprocess.run(command, check=False).returncode


def main():
    """Run all checks and return 0 when everything passes."""
    files = python_files()
    problems = [problem for path in files for problem in check_file(path)]
    for problem in problems:
        print(problem)
    print(f"{len(files)} files checked, {len(problems)} structure problems.")
    pep8_status = run_pycodestyle(files)
    print("PEP 8:", "ok" if pep8_status == 0 else "problems found")
    return 1 if problems or pep8_status else 0


if __name__ == "__main__":
    sys.exit(main())
