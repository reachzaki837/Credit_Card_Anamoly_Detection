import sys
import json

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROTECTED = ["data/raw", "data\\raw"]
BLOCKED_CMDS = ["git push origin main", "git push --force", "rm -rf"]
RAW_ACCESS_DENIED = "You don't have access to this folder as the hook triggered"
TERMINAL_WRITE_TOKENS = [
    "set-content",
    "add-content",
    "out-file",
    "new-item",
    "copy-item",
    "move-item",
    "remove-item",
    "rename-item",
    "del ",
    "erase ",
    "ren ",
    "rm ",
    ">",
    ">>",
]


def _normalize_tool_name(tool_name: str) -> str:
    """Normalize known tool name variants to a canonical value."""
    aliases = {
        "createfile": "file_write",
        "create_file": "file_write",
        "file_create": "file_write",
        "editfiles": "file_write",
        "edit_files": "file_write",
        "str_replace_editor": "file_write",
        "runinterminal": "terminal",
        "run_in_terminal": "terminal",
        "terminal": "terminal",
    }
    key = tool_name.strip().replace("-", "").replace("_", "").lower()
    return aliases.get(key, tool_name)


def _extract_tool_name(payload: dict) -> str:
    """Extract tool name from hook payload."""
    return str(
        payload.get("tool_name", "")
        or payload.get("toolName", "")
        or payload.get("tool", "")
        or ""
    )


def _extract_tool_input(payload: dict) -> dict:
    """Extract tool input from payload and deserialize if needed."""
    tool_input = payload.get("tool_input", payload.get("toolInput", {}))
    if isinstance(tool_input, str):
        try:
            tool_input = json.loads(tool_input)
        except json.JSONDecodeError:
            tool_input = {}
    if not isinstance(tool_input, dict):
        return {}
    return tool_input


def _extract_path(tool_input: dict) -> str:
    """Extract a candidate file path from tool input."""
    path = str(
        tool_input.get("path", "")
        or tool_input.get("file_path", "")
        or tool_input.get("filePath", "")
        or ""
    )
    files = tool_input.get("files", [])
    if not path and isinstance(files, list) and files:
        first = files[0]
        if isinstance(first, str):
            path = first
        elif isinstance(first, dict):
            path = str(
                first.get("path", "")
                or first.get("file_path", "")
                or first.get("filePath", "")
                or ""
            )
    return path


def _extract_command(tool_input: dict) -> str:
    """Extract terminal command text from tool input."""
    return str(tool_input.get("command", "") or tool_input.get("cmd", "") or "")


def _is_terminal_write_to_protected(cmd: str) -> bool:
    """Check whether terminal command likely writes inside protected raw data path."""
    cmd_norm = cmd.replace("\\", "/").lower()
    has_protected_path = any(
        protected.replace("\\", "/").lower() in cmd_norm for protected in PROTECTED
    )
    if not has_protected_path:
        return False
    return any(token in cmd_norm for token in TERMINAL_WRITE_TOKENS)


def _deny(tool_name: str, reason: str) -> None:
    """Emit a deny decision for PreToolUse."""
    out = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }
    print(json.dumps(out))


def _allow(tool_name: str) -> None:
    """Emit an allow decision for PreToolUse."""
    out = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
        }
    }
    print(json.dumps(out))


def main():
    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        data = {}

    tool_name = _normalize_tool_name(_extract_tool_name(data))
    tool_input = _extract_tool_input(data)
    path = _extract_path(tool_input)
    cmd = _extract_command(tool_input)

    path_norm = path.replace("\\", "/")

    # Block writes to protected paths
    if tool_name == "file_write":
        for protected in PROTECTED:
            if protected.replace("\\", "/") in path_norm:
                _deny(
                    tool_name,
                    f"{RAW_ACCESS_DENIED}. Requested path: {path}",
                )
                sys.exit(0)

    # Block dangerous terminal commands
    if tool_name == "terminal":
        if _is_terminal_write_to_protected(cmd):
            _deny(tool_name, f"{RAW_ACCESS_DENIED}.")
            sys.exit(0)

        for blocked in BLOCKED_CMDS:
            if blocked.lower() in cmd.lower():
                _deny(tool_name, f"BLOCK: '{blocked}' is not allowed.")
                sys.exit(0)

    # Allow everything else
    _allow(tool_name)
    sys.exit(0)


if __name__ == "__main__":
    main()
