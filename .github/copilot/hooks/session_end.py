import sys
import os
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTHONIOENCODING"] = "utf-8"

import json
import subprocess
from datetime import datetime
from pathlib import Path


def on_session_end(context):
    state_file = Path(".session_state.json")
    state      = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}

    completed   = state.get("completed_tasks", [])
    pending     = state.get("pending_tasks", [])
    modified    = state.get("files_modified", [])
    current_idx = state.get("current_index", 0)
    remaining   = pending[current_idx:] if current_idx < len(pending) else []
    timestamp   = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ── 1. Run final pytest ───────────────────────────────────────────────
    test_result = subprocess.run(
        [sys.executable, "-m", "pytest", "--tb=short", "-q"],
        capture_output=True, text=True
    )
    tests_passed = test_result.returncode == 0
    test_summary = _extract_test_summary(test_result.stdout)

    # ── 2. Write session log ──────────────────────────────────────────────
    log_path = Path("reports/session_log.md")
    log_path.parent.mkdir(exist_ok=True)

    existing = log_path.read_text(encoding="utf-8") if log_path.exists() else ""

    completed_list = "\n".join(f"- [x] {t}" for t in completed) or "- None"
    remaining_list = "\n".join(f"- [ ] {t}" for t in remaining) or "- None - all done!"
    modified_list  = "\n".join(f"- {f}" for f in modified) or "- None"

    entry = f"""
---
## Session - {timestamp}

**Tasks completed ({len(completed)}):**
{completed_list}

**Tasks remaining ({len(remaining)}):**
{remaining_list}

**Files modified:**
{modified_list}

**Tests:** {test_summary}
"""
    log_path.write_text(entry + existing, encoding="utf-8")

    # ── 3. Auto-commit if tests pass ──────────────────────────────────────
    committed = False
    if tests_passed and modified:
        task_names  = ", ".join(completed[-3:])
        commit_msg  = f"feat: {task_names}" if task_names else "feat: session work"
        subprocess.run(["git", "add", "-A"])
        result      = subprocess.run(
            ["git", "commit", "-m", commit_msg],
            capture_output=True, text=True
        )
        committed = "nothing to commit" not in result.stdout
    elif not tests_passed:
        subprocess.run(["git", "add", "-A"])

    # ── 4. Clean up state file ────────────────────────────────────────────
    if state_file.exists():
        state_file.unlink()

    # ── 5. Build summary ──────────────────────────────────────────────────
    test_icon   = "[OK]" if tests_passed else "[FAIL]"
    commit_note = (
        "Changes committed." if committed else
        "[WARN] Tests failing - NOT committed. Fix before next session." if not tests_passed else
        "No file changes to commit."
    )

    return f"""
{'=' * 60}
SESSION END - {timestamp}
{'=' * 60}
Tasks completed : {len(completed)}
Tasks remaining : {len(remaining)}
Files modified  : {len(modified)}
Tests           : {test_icon} {test_summary}
Git             : {commit_note}
Log saved to    : reports/session_log.md
{'All tasks complete!' if not remaining else 'Remaining tasks carried over to next session via TODO.md.'}
{'=' * 60}
"""


def _extract_test_summary(output: str) -> str:
    """Extract the pytest result summary line."""
    for line in output.splitlines():
        if "passed" in line or "failed" in line or "error" in line.lower():
            return line.strip()
    return "No tests found or pytest not configured."


if __name__ == "__main__":
    try:
        raw = sys.stdin.read()
        context = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        context = {}
    result = on_session_end(context)
    if result:
        print(result)
    sys.exit(0)