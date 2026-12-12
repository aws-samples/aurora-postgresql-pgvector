"""Hide the database's host, address, login user and ARNs from what a participant sees.

``redacted`` replaces the host, the cluster endpoint and the ARNs, wherever they appear, with
their names, such as ``<PGHOST>``: for what a model or a tool wrote, such as an answer, a step
or a ``tool:`` line. ``redacted_error`` also hides what libpq and psycopg name in a connection
error: the host, its address and the user. ``without_login_details`` hides the same login
details but keeps the ARNs, for a start error or a missing prerequisite that the participant
may have to fix, such as a wrong ``DB_CLUSTER_ARN``. The Lab 4 agent and the Lab 6 analytics
specialist need the cluster endpoint in their system prompt, so ``hide`` adds it once they have
it.
"""

import os
import re
from collections.abc import Callable
from typing import Any

from workshop_common.tools.analytics_prompt import CONNECTION_ARGUMENTS

LOGIN_SETTINGS = ("PGHOST",)
REDACTED_SETTINGS = (*LOGIN_SETTINGS, "DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN")
# What libpq and psycopg print about a connection, and what each becomes:
#   connection to server at "HOST" (ADDRESS), port 5432 failed
#   could not translate host name "HOST" to address
#   failed to resolve host 'HOST'
#   - host: 'HOST', port: '5432', hostaddr: 'ADDRESS': connection failed: ...
#   no pg_hba.conf entry for host "CLIENT ADDRESS", user "USER", database "postgres"
#   password authentication failed for user "USER"
#   role "USER" does not exist; role "USER" is not permitted to log in
#   too many connections for role "USER"
#   server certificate for "NAME" (and 2 other names) does not match host name "HOST"
LOGIN_DETAILS = (
    (re.compile(r'server at "[^"]*"(?: \([^)]*\))?'), 'server at "<PGHOST>"'),
    (re.compile(r'host name "[^"]*"'), 'host name "<PGHOST>"'),
    (re.compile(r'certificate for "[^"]*"'), 'certificate for "<certificate name>"'),
    (re.compile(r"resolve host '[^']*'"), "resolve host '<PGHOST>'"),
    (re.compile(r"host: '[^']*'"), "host: '<PGHOST>'"),
    (re.compile(r"hostaddr: '[^']*'"), "hostaddr: '<address>'"),
    (re.compile(r'for host "[^"]*"'), 'for host "<address>"'),
    (re.compile(r'user "[^"]*"'), 'user "<user>"'),
    (
        re.compile(r'role "[^"]*"( does not exist| is not permitted to log in)'),
        r'role "<user>"\1',
    ),
    (re.compile(r'connections for role "[^"]*"'), 'connections for role "<user>"'),
)
_hidden: dict[str, str] = {}


def hide(name: str, value: str) -> None:
    """Hide ``value`` too from now on, shown as ``<name>``, such as the cluster endpoint."""
    _hidden[name] = value


def _values_to_hide(settings: tuple[str, ...] = REDACTED_SETTINGS) -> list[tuple[str, str]]:
    """Return ``(value, placeholder)`` for each of ``settings`` and each value given to ``hide``.

    Only a value with a dot or a colon counts: a host name, an address or an ARN. A plain word
    such as ``localhost`` names nothing outside this machine, and replacing it would change
    ordinary text. The longest value comes first, so a value inside another is not replaced on
    its own.
    """
    values = {name: os.environ.get(name, "") for name in settings} | _hidden
    pairs = [(value, f"<{name}>") for name, value in values.items() if re.search(r"[.:]", value)]
    return sorted(pairs, key=lambda pair: len(pair[0]), reverse=True)


def _replaced(text: str, hidden: list[tuple[str, str]]) -> str:
    for value, placeholder in hidden:
        text = text.replace(value, placeholder)
    return text


def _libpq_details_hidden(text: str) -> str:
    for pattern, replacement in LOGIN_DETAILS:
        text = pattern.sub(replacement, text)
    return text


def _scrubbed(value: Any, scrub: Callable[[str], str]) -> Any:
    """Return ``value`` with ``scrub`` applied to each string in it, inside dicts and lists too."""
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {key: _scrubbed(inner, scrub) for key, inner in value.items()}
    if isinstance(value, list):
        return [_scrubbed(inner, scrub) for inner in value]
    return value


def redacted(value: Any) -> Any:
    """Return ``value`` with the database's host, endpoint and ARNs replaced by their names.

    Strings inside dicts and lists are replaced too, so a tool call or a result can be shown
    as a whole. A host in an error message or an answer becomes ``<PGHOST>`` or
    ``<db_endpoint>``.
    """
    hidden = _values_to_hide()
    return _scrubbed(value, lambda text: _replaced(text, hidden))


def without_login_details(value: Any) -> Any:
    """Return ``value`` with the host, the endpoint, the addresses and the user hidden.

    For a start error or a missing prerequisite, such as an ``{"error", "fix"}`` dict: the
    participant may have to fix a value in it, so ARNs, which are not login details, stay. A
    malformed ``DB_CLUSTER_ARN`` shows as it is. The host and the endpoint become ``<PGHOST>``
    and ``<db_endpoint>``, and libpq's host, address and user are hidden as in
    ``redacted_error``.
    """
    hidden = _values_to_hide(LOGIN_SETTINGS)
    return _scrubbed(value, lambda text: _replaced(_libpq_details_hidden(text), hidden))


def redacted_so_far(text: str) -> str:
    """Return ``redacted(text)`` without an end that could be the start of a hidden value.

    An answer streams in pieces, so a host name can arrive over several of them. Until the rest
    arrives, the start of it is held back, and ``redacted`` of the whole answer shows the rest.
    Each result starts with the one before it, so a command line can print only what is new.
    """
    hidden = _values_to_hide()
    shown = _replaced(text, hidden)
    held = max(
        (
            size
            for value, _ in hidden
            for size in range(1, len(value))
            if shown.endswith(value[:size])
        ),
        default=0,
    )
    return shown[: len(shown) - held]


def redacted_error(error: object) -> str:
    """Return ``str(error)`` with the host, its addresses, the user and the ARNs hidden.

    libpq names the host, the address it tried and the user in a connection error, such as
    ``connection to server at "HOST" (10.0.1.23), port 5432 failed: FATAL:  password
    authentication failed for user "postgres"``. That becomes ``connection to server at
    "<PGHOST>", port 5432 failed: FATAL:  password authentication failed for user "<user>"``.
    The user is ``<user>``, not ``PGUSER``, because a server can report another login, such as
    the MCP server's ``mcp_reader``. The rest of the message, which says what went wrong, stays.
    """
    return redacted(_libpq_details_hidden(str(error)))


def without_connection_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Return a tool call's arguments without the connection values the MCP server needs."""
    return {key: value for key, value in arguments.items() if key not in CONNECTION_ARGUMENTS}
