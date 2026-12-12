"""Application roles; Unix permissions still protect the shared checkout and models."""
import json
import logging
import os
from pathlib import Path
import socket

CONFIG = Path(__file__).resolve().parent.parent / ".rraa-admin.json"


def is_admin():
    host = socket.gethostname().partition(".")[0].lower()
    try:
        import pwd
        login = pwd.getpwuid(os.geteuid()).pw_name
    except (ImportError, KeyError):
        return False
    try:
        accounts = json.loads(CONFIG.read_text(encoding="utf-8"))
        if not isinstance(accounts, dict) or not all(isinstance(v, str) for v in accounts.values()):
            raise ValueError("Expected a mapping of short hostnames to UNIX logins.")
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("Cannot read administrator configuration %s: %s", CONFIG, exc)
        return False
    return accounts.get(host) == login


def require_admin():
    if not is_admin():
        raise PermissionError("This action requires the Rice Atlas administrator account.")
