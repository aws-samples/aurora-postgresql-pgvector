"""Import a module from another lab's directory.

Lab directories start with a digit and hold a hyphen, so ``import`` cannot name them, and
three of them have an ``agent.py``. Each module is loaded from its file under its own alias.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPOSITORY = Path(__file__).resolve().parents[1]


def load_lab_module(lab: str, name: str, alias: str) -> ModuleType:
    """Return ``<lab>/<name>.py`` as module ``alias``, loading it on the first call.

    The lab's directory is on ``sys.path`` while the module loads, because lab 5's ``agent.py``
    imports its sibling ``memory.py`` by name, as it does when you run it from its own folder.

    Args:
        lab: The lab's directory name, such as ``05-valkey-cache-memory``.
        name: The module's file name without ``.py``.
        alias: The name the module is registered under in ``sys.modules``.

    Raises:
        FileNotFoundError: If the lab has no such file.
    """
    if alias in sys.modules:
        return sys.modules[alias]
    directory = REPOSITORY / lab
    path = directory / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run the lab from a full checkout")
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    sys.path.insert(0, str(directory))
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(alias, None)
        raise
    finally:
        sys.path.remove(str(directory))
    return module


def lab4_agent() -> ModuleType:
    """Return lab 4's ``agent`` module, which holds the analytics prompts."""
    return load_lab_module("04-mcp-data-agent", "agent", "lab4_agent")


def lab5_agent() -> ModuleType:
    """Return lab 5's ``agent`` module, which holds the Valkey connection and its errors."""
    return load_lab_module("05-valkey-cache-memory", "agent", "lab5_agent")
