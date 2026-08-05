"""Voice adapter: a pipecat pipeline driving the same engine the chat UI drives.

Importing anything in this package can pull in pipecat, so the nltk workaround
below has to run here rather than in `bot.py` — `voice.pipeline` imports
pipecat too, and would otherwise fail when imported on its own.
"""

from __future__ import annotations

import os


def _disable_nltk_import_guard_if_venv_is_inside_cwd() -> None:
    """Work around a false positive in nltk's CWE-427 import guard.

    pipecat imports nltk (sentence splitting, so TTS can start speaking on the
    first complete sentence). nltk installs a meta-path finder that blocks any
    module resolving *underneath the current working directory* when nltk
    initiated the import — the threat being an attacker who drops a malicious
    `regex.py` into the directory you happen to run Python from.

    That check compares the module's resolved path against the CWD and says
    nothing about sys.path. So with the virtualenv inside the repo (`.venv/`,
    the layout the README documents) *every* installed package resolves under
    the CWD, and importing pipecat from the project root fails outright.
    `PYTHONSAFEPATH=1`, which the error message recommends, does not help.

    Rather than switching the guard off unconditionally, only do so when that
    specific misdetection is what's happening: the interpreter's own
    site-packages lives under the CWD. When the venv is outside the project (or
    in Docker, where dependencies sit in /usr/local and WORKDIR is /app) the
    guard stays fully active — which is what you want, because those are the
    cases where an untrusted CWD is actually plausible.

    The clean fix is to create the virtualenv outside the repo; then this never
    triggers.
    """
    import sysconfig
    from pathlib import Path

    if os.environ.get("NLTK_DISABLE_IMPORT_SECURITY"):
        return
    try:
        site_packages = Path(sysconfig.get_paths()["purelib"]).resolve()
        site_packages.relative_to(Path.cwd().resolve())
    except (ValueError, OSError, KeyError):
        return  # site-packages is not under the CWD — leave the guard alone
    os.environ["NLTK_DISABLE_IMPORT_SECURITY"] = "1"


_disable_nltk_import_guard_if_venv_is_inside_cwd()
