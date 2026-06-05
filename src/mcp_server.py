
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("file-system-server")

# --- Sandbox configuration -------------------------------------------------
# All filesystem operations are confined to WORKSPACE_ROOT. This prevents the
# agent (or a prompt injection arriving via a web-search result) from reading
# secrets like ../src/.env or writing outside the intended workspace.
# Defaults to <project_root>/research (this file lives in <project_root>/src),
# resolved from __file__ so it's independent of the process working directory.
# Override with the MCP_WORKSPACE_ROOT env var if needed.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = Path(os.getenv("MCP_WORKSPACE_ROOT", _PROJECT_ROOT / "research")).resolve()
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)

# Writes are limited by size and extension; reads are allowed for any file
# that lives inside the sandbox.
MAX_WRITE_BYTES = int(os.getenv("MCP_MAX_WRITE_BYTES", str(5 * 1024 * 1024)))  # 5 MB
ALLOWED_WRITE_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".log"}


class SandboxError(Exception):
    """Raised when a path escapes the workspace sandbox."""


def _safe_path(file_path: str) -> Path:
    """Resolve `file_path` inside WORKSPACE_ROOT, rejecting any escape.

    Relative paths are resolved against the workspace root. Absolute paths and
    `..` traversal are allowed only if the final, symlink-resolved location is
    still inside the sandbox.
    """
    if not file_path or not str(file_path).strip():
        raise SandboxError("Empty path is not allowed")

    candidate = Path(file_path)
    if not candidate.is_absolute():
        candidate = WORKSPACE_ROOT / candidate

    resolved = candidate.resolve()
    if resolved != WORKSPACE_ROOT and not resolved.is_relative_to(WORKSPACE_ROOT):
        raise SandboxError(
            f"Access denied: '{file_path}' is outside the workspace sandbox"
        )
    return resolved


@mcp.tool()
def read_file(file_path: str) -> str:
    """Read contents of a file (restricted to the workspace sandbox)"""
    try:
        path = _safe_path(file_path)
        if not path.is_file():
            return f"Error: file not found: {file_path}"
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except SandboxError as e:
        return f"Error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"

@mcp.tool()
def write_file(file_path: str, content: str) -> str:
    """Write content to a file (restricted to the workspace sandbox)"""
    try:
        path = _safe_path(file_path)

        if path.suffix.lower() not in ALLOWED_WRITE_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_WRITE_EXTENSIONS))
            return f"Error: writing '{path.suffix}' files is not allowed (allowed: {allowed})"

        encoded = content.encode("utf-8")
        if len(encoded) > MAX_WRITE_BYTES:
            return f"Error: content exceeds max write size of {MAX_WRITE_BYTES} bytes"

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Written {len(content)} characters to {file_path}"
    except SandboxError as e:
        return f"Error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.tool()
def list_directory(directory_path: str = ".") -> str:
    """List contents of a directory (restricted to the workspace sandbox)"""
    try:
        path = _safe_path(directory_path)
        if not path.exists():
            return f"Directory not found: {directory_path}"
        if not path.is_dir():
            return f"Not a directory: {directory_path}"

        items = []
        for item in sorted(path.iterdir()):
            item_type = "DIR" if item.is_dir() else "FILE"
            items.append(f"{item_type} {item.name}")

        return "\n".join(items) if items else "(empty)"
    except SandboxError as e:
        return f"Error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


@mcp.resource("research://files")
def list_research_files():
    """List all research files saved by the AI assistant"""
    try:
        research_files = sorted(WORKSPACE_ROOT.glob("research_*.txt"))
        return [f"research://files/{file.name}" for file in research_files]
    except Exception:
        return []


@mcp.resource("research://files/{filename}")
def get_research_file(filename: str):
    """Get content of a specific research file"""
    try:
        if not filename.startswith("research_") or not filename.endswith(".txt"):
            return None

        path = _safe_path(filename)
        if not path.is_file():
            return None

        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except SandboxError:
        return None
    except Exception:
        return None


if __name__ == "__main__":
    mcp.run(transport="stdio")
