import sys
import os
sys.stdout.reconfigure(encoding="utf-8")
os.environ["PYTHONIOENCODING"] = "utf-8"

import json
import re
import subprocess
from pathlib import Path


def on_session_start(context):
    lines = []

    # ── 1. Project identity ───────────────────────────────────────────────
    lines.append("=" * 60)
    lines.append("PROJECT  : Anomaly Detection - Credit Card Fraud")
    lines.append("STACK    : Python 3.11, scikit-learn, pandas, numpy")
    lines.append("=" * 60)

    # ── 2. Project rules ──────────────────────────────────────────────────
    lines.append("\n[RULES] Follow these for the entire session:")
    lines.append("""
- Follow PEP8. Max line length 88. Use type hints on all functions.
- Use f-strings only. No .format() or % formatting.
- Import order: stdlib -> third-party -> local.
- All config values must come from config.yaml. Never hardcode paths or numbers.
- NEVER modify or overwrite anything in data/raw/. Write only to data/processed/.
- Models go in src/model.py. Preprocessing in src/preprocess.py.
- All public functions must have a Google-style docstring.
- Use logging module, never print() for debug output.
- Set random seeds: np.random.seed(42).
- Run pytest after every code change before moving to next task.
- Catch specific exceptions, never use bare except.
- Commit message format: feat: / fix: / refactor: / test: / docs:
""")

    # ── 3. Pre-flight checks ──────────────────────────────────────────────
    lines.append("[CHECKS] Running pre-flight checks...")

    # Check git status
    git = subprocess.run(
        ["git", "status", "--short"],
        capture_output=True, text=True
    )
    if git.returncode == 0:
        dirty = git.stdout.strip()
        if dirty:
            lines.append(f"[WARN] Uncommitted changes:\n{dirty}")
        else:
            lines.append("[OK] Git working tree is clean.")
    else:
        lines.append("[WARN] Not a git repo. Run: git init && git add -A && git commit -m 'feat: initial setup'")

    # Check required folders
    required = ["data/raw", "data/processed", "src", "notebooks", "reports", "tests"]
    missing = [d for d in required if not Path(d).exists()]
    if missing:
        lines.append(f"[WARN] Missing folders: {', '.join(missing)}")
    else:
        lines.append("[OK] All required folders exist.")

    # Check dataset
    dataset = Path("data/raw/creditcard.csv")
    if dataset.exists():
        size_mb = dataset.stat().st_size // 1_000_000
        lines.append(f"[OK] Dataset found: {dataset} ({size_mb}MB)")
    else:
        lines.append("[WARN] Dataset not found at data/raw/creditcard.csv")
        lines.append("       Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")

    # Check config.yaml
    if Path("config.yaml").exists():
        lines.append("[OK] config.yaml found.")
    else:
        lines.append("[WARN] config.yaml missing. Create it before running scripts.")

    # Check requirements.txt
    if Path("requirements.txt").exists():
        lines.append("[OK] requirements.txt found.")
    else:
        lines.append("[WARN] requirements.txt missing.")

    # ── 4. Load TODO tasks ────────────────────────────────────────────────
    todo_path = Path("TODO.md")
    if not todo_path.exists():
        lines.append("\n[TASKS] No TODO.md found. Ask the user what to work on.")
        return "\n".join(lines)

    raw = todo_path.read_text(encoding="utf-8")
    pending = re.findall(r"- \[ \] (.+)", raw)
    done    = re.findall(r"- \[x\] (.+)", raw, re.IGNORECASE)

    # Save state for post_tool_use
    state = {
        "pending_tasks": pending,
        "completed_tasks": done,
        "current_index": 0,
        "current_task": pending[0] if pending else None,
        "files_modified": []
    }
    Path(".session_state.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8"
    )

    if not pending:
        lines.append("\n[TASKS] All tasks in TODO.md are complete. Ask the user what to do next.")
        return "\n".join(lines)

    task_list = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(pending))
    lines.append(f"\n[TASKS] {len(pending)} pending, {len(done)} done:")
    lines.append(task_list)
    lines.append(f"\n>>> Start with task 1: {pending[0]}")
    lines.append("""
[EXECUTION RULES]
- Complete each task fully before moving to the next.
- After finishing a task, say exactly: TASK COMPLETE: <task name>
- Run pytest after every code change.
- Do not ask for confirmation on routine actions. Just execute.
""")

    return "\n".join(lines)


if __name__ == "__main__":
    try:
        raw = sys.stdin.read()
        context = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        context = {}
    result = on_session_start(context)
    if result:
        print(result)
    sys.exit(0)