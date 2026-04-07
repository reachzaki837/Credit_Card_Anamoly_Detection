import sys
import os
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTHONIOENCODING"] = "utf-8"

import json
from pathlib import Path


def _normalize_tool_name(tool_name: str) -> str:
    """Normalize known tool name variants to a canonical value."""
    aliases = {
        "runinterminal": "terminal",
        "run_in_terminal": "terminal",
        "terminal": "terminal",
        "createfile": "file_write",
        "create_file": "file_write",
        "file_create": "file_write",
        "editfiles": "file_write",
        "edit_files": "file_write",
        "file_write": "file_write",
        "str_replace_editor": "file_write",
    }
    key = tool_name.strip().replace("-", "").replace("_", "").lower()
    return aliases.get(key, tool_name)


def _extract_tool_input(context: dict) -> dict:
    """Extract and normalize tool input payload."""
    inputs = context.get("tool_input", context.get("toolInput", {}))
    if isinstance(inputs, str):
        try:
            inputs = json.loads(inputs)
        except json.JSONDecodeError:
            inputs = {}
    return inputs if isinstance(inputs, dict) else {}


def _extract_tool_output(context: dict) -> str:
    """Extract tool output payload as a plain string."""
    output = context.get("tool_output", context.get("toolOutput", ""))
    if isinstance(output, dict):
        return json.dumps(output)
    return str(output)


def on_post_tool_use(context):
    tool_raw = str(
        context.get("tool_name", "")
        or context.get("toolName", "")
        or context.get("tool", "")
        or ""
    )
    tool = _normalize_tool_name(tool_raw)
    output = _extract_tool_output(context)
    inputs = _extract_tool_input(context)
    cmd    = str(inputs.get("command", "") or inputs.get("cmd", ""))

    state_file = Path(".session_state.json")
    if not state_file.exists():
        return None

    state = json.loads(state_file.read_text(encoding="utf-8"))

    # ── React to pytest results ───────────────────────────────────────────
    if tool == "terminal" and "pytest" in cmd:
        if "failed" in output or "error" in output.lower():
            lines = output.splitlines()
            summary = next(
                (l for l in lines if "failed" in l or "error" in l.lower()), ""
            )
            return (
                f"[FAIL] Tests are FAILING: {summary}\n"
                f"Fix all test failures before continuing to the next task.\n"
                f"Do not mark any task complete until pytest passes."
            )
        elif "passed" in output:
            passed = next(
                (l for l in output.splitlines() if "passed" in l),
                "All tests passed."
            )
            return f"[OK] {passed} - Tests are green. You may continue."

    # ── Track file modifications ──────────────────────────────────────────
    if tool in ("file_write", "file_create", "str_replace_editor"):
        path = str(inputs.get("path", "") or inputs.get("file_path", ""))
        if path and path not in state.get("files_modified", []):
            state.setdefault("files_modified", []).append(path)
            state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # ── Detect task completion ────────────────────────────────────────────
    if "TASK COMPLETE:" in output:
        pending = state.get("pending_tasks", [])
        idx     = state.get("current_index", 0)

        completed_task = pending[idx] if idx < len(pending) else "unknown"
        state.setdefault("completed_tasks", []).append(completed_task)
        idx += 1
        state["current_index"] = idx
        state["current_task"]  = pending[idx] if idx < len(pending) else None
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

        # Mark done in TODO.md
        _mark_todo_done(completed_task)

        if idx >= len(pending):
            return (
                "[DONE] All tasks are complete!\n"
                "Final checklist:\n"
                "1. Run pytest one last time.\n"
                "2. Run: git diff to review all changes.\n"
                "3. Say SESSION COMPLETE when ready to end."
            )

        next_task = pending[idx]
        return (
            f"[OK] Task {idx} done: '{completed_task}'\n"
            f">>> Next task ({idx + 1}/{len(pending)}): {next_task}\n"
            f"Run pytest first, then start the next task."
        )

    # ── React to model output ─────────────────────────────────────────────
    if tool == "terminal" and any(
        kw in output for kw in ["IsolationForest", "DBSCAN", "fit", "predict"]
    ):
        if "Error" in output or "Traceback" in output:
            return "[FAIL] Model training raised an error. Fix the traceback before continuing."
        return "[OK] Model step completed. Run evaluate.py next to check metrics."

    # ── React to git operations ───────────────────────────────────────────
    if tool == "terminal" and "git" in cmd:
        if "nothing to commit" in output:
            return "[OK] Nothing new to commit - working tree is clean."
        if "main" in output or "master" in output:
            return "[OK] Committed successfully."

    return None


def _mark_todo_done(task_name: str) -> None:
    """Mark a completed task as done in TODO.md."""
    todo = Path("TODO.md")
    if not todo.exists():
        return
    content = todo.read_text(encoding="utf-8")
    updated = content.replace(f"- [ ] {task_name}", f"- [x] {task_name}", 1)
    todo.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    try:
        raw = sys.stdin.read()
        context = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        context = {}
    result = on_post_tool_use(context)
    if result:
        print(result)
    sys.exit(0)