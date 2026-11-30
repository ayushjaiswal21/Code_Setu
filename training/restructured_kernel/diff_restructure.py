"""Restructures a raw unified diff into explicit REMOVED/ADDED blocks per file,
so the model sees direction as a block label instead of a single +/- character
it can under-weight (see training/DIRECTIONALITY_FIX_DESIGN.md).

Context lines are dropped except the @@ hunk header (often carries the
enclosing function/class name, e.g. "@@ ... export default {" or
"def _initialize_master_working_set():") -- that's usually enough to say
*where* the change is, and REMOVED/ADDED say *what* changed.
"""
import re

FILE_RE = re.compile(r"^diff --git a/(\S+) b/\S+", re.M)
HUNK_RE = re.compile(r"^@@ .*@@\s*(.*)$")


def restructure(diff_text: str) -> str:
    blocks = []
    current_file = None
    removed, added, hunk_context = [], [], []

    def flush():
        if removed or added:
            parts = [f"FILE: {current_file}"] if current_file else []
            if hunk_context:
                parts.append("CONTEXT: " + " | ".join(hunk_context))
            if removed:
                parts.append("REMOVED:\n" + "\n".join(removed))
            if added:
                parts.append("ADDED:\n" + "\n".join(added))
            blocks.append("\n".join(parts))
        removed.clear()
        added.clear()
        hunk_context.clear()

    for line in diff_text.splitlines():
        file_m = FILE_RE.match(line)
        if file_m:
            flush()
            current_file = file_m.group(1)
            continue
        if line.startswith("+++") or line.startswith("---") or line.startswith("index "):
            continue
        hunk_m = HUNK_RE.match(line)
        if hunk_m:
            if hunk_m.group(1):
                hunk_context.append(hunk_m.group(1).strip())
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith("-"):
            removed.append(line[1:])
        # unchanged context lines (no prefix) are dropped by design

    flush()
    return "\n\n".join(blocks)
