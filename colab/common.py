from __future__ import annotations

import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

STOCKFISH_19_LINUX_X86_64_URL = (
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_19/stockfish-linux-x86-64-universal.tar.gz"
)


def ensure_repo_on_path() -> Path:
    """Ensure the ponder repository root is importable when running colab/*.py directly."""
    repo_root = Path(__file__).resolve().parent.parent
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return repo_root


def read_hf_token() -> str | None:
    """Read HuggingFace token from environment or ~/.cache/huggingface/token without hardcoding."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.is_file():
        val = token_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def gpu_info() -> dict[str, Any]:
    """Inspect local CUDA/GPU availability without failing on CPU-only hosts."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": False,
        "device_name": None,
        "vram_total_mb": None,
        "torch_version": None,
    }
    try:
        import torch
    except ImportError:
        return info

    info["torch_version"] = str(torch.__version__)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["cuda_available"] = True
        info["device_name"] = str(props.name)
        info["vram_total_mb"] = round(props.total_memory / (1024 * 1024), 1)
    return info


def default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def reset_peak_vram() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)


def parse_install_hint(hint: str) -> list[str]:
    """Parse a module INSTALL_HINT like 'pip install pkg1 pkg2' into package specifiers."""
    tokens = shlex.split(hint.strip())
    if len(tokens) >= 2 and tokens[0] in {"pip", "pip3", "uv"}:
        idx = 1
        if tokens[0] == "uv" and idx < len(tokens) and tokens[idx] == "pip":
            idx += 1
        if idx < len(tokens) and tokens[idx] == "install":
            idx += 1
        return tokens[idx:]
    return tokens


def install_packages(packages: Sequence[str]) -> None:
    """Install packages via uv pip (if present) or python -m pip."""
    pkgs = [p for p in packages if p]
    if not pkgs:
        return
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [uv_bin, "pip", "install", "--python", sys.executable, *pkgs]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", *pkgs]
    subprocess.run(cmd, check=True)


def install_model_deps(model_key: str) -> list[str]:
    """Install only the upstream dependencies declared by the requested model adapter."""
    ensure_repo_on_path()
    from ponder.eval.adapters.base import get_install_hint

    hint = get_install_hint(model_key)
    pkgs = parse_install_hint(hint)
    install_packages(pkgs)
    return pkgs


def ensure_stockfish19(
    dest_dir: str | Path = "~/.cache/ponder/stockfish19",
    *,
    url: str = STOCKFISH_19_LINUX_X86_64_URL,
) -> Path:
    """Locate or install the Stockfish 19 Linux x86_64 binary."""
    env_bin = os.environ.get("STOCKFISH_BIN", "").strip()
    if env_bin:
        path = Path(env_bin).expanduser()
        if path.is_file():
            return path
        raise FileNotFoundError(f"STOCKFISH_BIN points to missing file: {path}")

    cache_dir = Path(dest_dir).expanduser()
    cached_bin = cache_dir / "stockfish"
    if cached_bin.is_file() and os.access(cached_bin, os.X_OK):
        return cached_bin

    system_sf = shutil.which("stockfish")
    if system_sf:
        return Path(system_sf)

    if platform.system().lower() != "linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError(
            "automatic Stockfish 19 download supports Linux x86_64 only; pass --stockfish or set STOCKFISH_BIN"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    archive_path = cache_dir / "stockfish19.tar.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "ponder-colab-gauntlet"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        archive_path.write_bytes(resp.read())

    extracted_bin: Path | None = None
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name.startswith("stockfish") and not name.endswith((".txt", ".md", ".nnue")):
                src = tar.extractfile(member)
                if src is None:
                    continue
                cached_bin.write_bytes(src.read())
                cached_bin.chmod(cached_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                extracted_bin = cached_bin
                break

    archive_path.unlink(missing_ok=True)
    if extracted_bin is None:
        raise RuntimeError(f"could not locate stockfish binary inside archive from {url}")
    return extracted_bin
