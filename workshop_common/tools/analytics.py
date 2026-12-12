"""Lab 4: the PostgreSQL MCP server as a read-only tool provider for a Strands agent.

The AWS Labs PostgreSQL MCP server runs as its own process from its own locked project,
``04-mcp-data-agent/mcp-server``. It needs ``mcp`` 2, which the agents' environment (Strands
1.48.0, ``mcp`` 1.30.0) cannot hold, so the two never share an environment. The agent reaches it
over stdio and sees only ``run_query`` and ``get_table_schema``.

Read-only comes in layers: the ``mcp_reader`` database role (``setup_reader.py``), its
``default_transaction_read_only`` setting, a 10 second statement timeout, this tool allow-list,
``--privilege_check enforce`` and no ``--allow_write_query``.
"""

import logging
import math
import os
import re
import signal
import sys
import threading
import weakref
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any

import anyio
import boto3
import psycopg
from anyio.abc import ObjectReceiveStream, ObjectSendStream
from botocore.exceptions import BotoCoreError, ClientError
from mcp import StdioServerParameters, stdio_client
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCError, JSONRPCResponse
from psycopg.rows import namedtuple_row
from strands.tools.mcp import MCPClient
from strands.types.exceptions import MCPClientInitializationError, ToolProviderException

from workshop_common.lake import ANALYTICS_VIEWS, LAKE_VIEW
from workshop_common.restart import REFRESH_SETTINGS, restart_with

SERVER_DIR = Path(__file__).resolve().parents[2] / "04-mcp-data-agent" / "mcp-server"
SERVER_LAUNCHER = SERVER_DIR / "start_server.py"
ALLOWED_TOOLS = ("run_query", "get_table_schema")
DATABASE = "postgres"
STARTUP_TIMEOUT_SECONDS = 120
SERVER_LOG_LEVEL = "WARNING"
STRANDS_START_LOGGERS = ("strands.tools.mcp.mcp_client", "strands.tools.registry")
STRANDS_STOP_STATE = ("_background_thread", "_background_thread_event_loop", "_close_future")
STRANDS_START_FAILURES = (
    "client failed to initialize",
    "client initialization timed out",
    "failed to start MCP client",
    "failed to load tool",
)
STRANDS_ENDED_CALL = "tool execution failed"
CTRL_C_LINE = "Ctrl-C: stopping the MCP server and exiting."
CTRL_C_EXIT_STATUS = 130
CLUSTER_ARN = re.compile(
    r"^arn:aws[\w-]*:rds:(?P<region>[a-z0-9-]+):\d{12}:cluster:(?P<id>[\w-]+)$"
)
SETUP_FIX = (
    "The workshop stack creates the cluster and the read-only reader secret, and "
    "`workshop-refresh-env` writes their ARNs to ~/.workshop/pg-env.sh. "
    + restart_with(REFRESH_SETTINGS)
)

READER_ROLE = "mcp_reader"
# The only objects the reader may read are the six views in ANALYTICS_VIEWS. seed_orders.py
# creates them, and setup_reader.py and seed_orders.py grant SELECT on exactly these, whatever
# else the schema holds.
HISTORY_VIEW = f"analytics.{LAKE_VIEW}"
# The schemas of Lab 4's tables and views. The reader's effective rights on them are checked.
LAB_4_SCHEMAS = ("shop", "lake", "analytics")
READER_ATTRIBUTES = ("SUPERUSER", "CREATEDB", "CREATEROLE", "REPLICATION", "BYPASSRLS")
HISTORY_TIMEOUT = "5s"
NOT_SEEDED = "the analytics views do not exist, so the orders are not seeded"
SEED_FIX = (
    "Finish Lab 4, task 1: run `uv run python 04-mcp-data-agent/seed_orders.py`, then "
    "`uv run python 04-mcp-data-agent/setup_reader.py`."
)
NO_READER = f"the {READER_ROLE} role does not exist"
RESEED_FIX = (
    "Run `uv run python 04-mcp-data-agent/seed_orders.py` again and wait until it prints both "
    "counts, then run `uv run python 04-mcp-data-agent/setup_reader.py`."
)
GRANT_FIX = (
    "Run `uv run python 04-mcp-data-agent/setup_reader.py`. It grants the six analytics views "
    "again."
)
RIGHTS_FIX = (
    "Run `uv run python 04-mcp-data-agent/setup_reader.py`. It changes nothing and lists each "
    "right with the statement that removes it."
)
HISTORY_FIX = (
    "Run `uv run python 04-mcp-data-agent/seed_orders.py` again. It uploads the 2025 history to "
    "Amazon S3 and attaches it, then prints the count Aurora reads from lake.order_lines."
)
HISTORY_TIMEOUT_FIX = (
    "Run this check again. The first read of the 2025 files in Amazon S3 can be slow. If it "
    "still takes too long, run `uv run python 04-mcp-data-agent/seed_orders.py` again."
)
# The creator of a role holds ADMIN OPTION on it, which lets it make itself a member, and only a
# member may REASSIGN OWNED BY that role. REASSIGN OWNED moves no default privileges, so DROP
# OWNED removes them; it also revokes the connected user's own grants to the role, which
# setup_reader.py makes again.
TAKE_OVER = (
    "GRANT {reader} TO {admin}; REASSIGN OWNED BY {reader} TO {admin}; DROP OWNED BY {reader};"
)
OWNER_FIX = TAKE_OVER + " REVOKE {reader} FROM {admin};"
DROP_READER_FIX = TAKE_OVER + " DROP ROLE {reader};"
RUN_AS = "Run the next line as {role}:"
VIEW_NAMES_SQL = """
    SELECT v.name, EXISTS (
        SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'analytics' AND c.relname = v.name AND c.relkind = 'v')
    FROM unnest(%s::text[]) WITH ORDINALITY AS v(name, position)
    ORDER BY v.position
"""
UNREADABLE_VIEWS_SQL = """
    SELECT 'analytics.' || v.name
    FROM unnest(%(views)s::text[]) WITH ORDINALITY AS v(name, position)
    WHERE NOT has_schema_privilege(%(role)s, 'analytics', 'USAGE')
       OR NOT has_table_privilege(%(role)s, 'analytics.' || quote_ident(v.name), 'SELECT')
    ORDER BY v.position
"""
# The reader's attributes, then the connected user's, in READER_ATTRIBUTES order.
ATTRIBUTES_SQL = """
    SELECT r.rolsuper, r.rolcreatedb, r.rolcreaterole, r.rolreplication, r.rolbypassrls,
        me.rolsuper, me.rolcreatedb, me.rolcreaterole, me.rolreplication, me.rolbypassrls
    FROM pg_roles r, pg_roles me WHERE r.rolname = %s AND me.rolname = current_user
"""


def _acting_columns(grantor: str) -> str:
    """Return SQL for whether the connected user (``me``) can act as ``grantor`` for a REVOKE.

    ``can_set`` is true when it can SET ROLE to the grantor now. ``can_take`` is true when it
    can make itself a member first: that takes ADMIN OPTION held directly, as the creator of a
    role holds it, on a role that is not a superuser (only a superuser grants one of those) and
    not a member of the connected user (a membership cannot go round in a circle).
    """
    return f"""pg_has_role(me.oid, {grantor}, 'SET') AS can_set,
        EXISTS (SELECT 1 FROM pg_auth_members a JOIN pg_roles r ON r.oid = a.roleid
                WHERE a.roleid = {grantor} AND a.member = me.oid AND a.admin_option
                  AND NOT r.rolsuper AND NOT pg_has_role({grantor}, me.oid, 'MEMBER'))
            AS can_take"""


def _option_only_from_me(grantor: str, types: str, acl: str, owner: str) -> str:
    """Return SQL that is true when only the connected user gave ``grantor`` its GRANT OPTION.

    It must hold for each privilege in the array ``types`` on the object whose ACL is ``acl``.
    REVOKE GRANT OPTION ... CASCADE removes the grantor's own grants only when the grantor then
    holds the option from nobody else, neither directly nor through a role whose privileges it
    has, and the rights of the object's ``owner`` cannot be taken away.
    """
    from_me = f"(o.grantor = me.oid OR (me.rolsuper AND o.grantor = {owner}))"
    return f"""NOT pg_has_role({grantor}, {owner}, 'USAGE') AND NOT EXISTS (
            SELECT 1 FROM unnest({types}) AS wanted(privilege)
            WHERE NOT EXISTS (
                    SELECT 1 FROM aclexplode({acl}) o
                    WHERE o.grantee = {grantor} AND o.is_grantable
                      AND o.privilege_type = wanted.privilege AND {from_me})
               OR EXISTS (
                    SELECT 1 FROM aclexplode({acl}) o
                    WHERE o.is_grantable AND o.privilege_type = wanted.privilege
                      AND pg_has_role({grantor}, o.grantee, 'USAGE')
                      AND NOT (o.grantee = {grantor} AND {from_me})))"""


# One row per role the reader is a member of and per grantor of that membership: the role, the
# grantor, whether the connected user made the grant, whether it has the grantor's rights (so it
# may name it in GRANTED BY), whether it can act as the grantor, and whether the grantor's ADMIN
# OPTION came from the connected user alone. REVOKE ADMIN OPTION ... CASCADE goes on to the
# grantor's grants only when no other grant of the role to the grantor carries ADMIN OPTION.
MEMBERSHIPS_SQL = (
    """
    WITH me AS (SELECT oid FROM pg_roles WHERE rolname = current_user)
    SELECT quote_ident(granted.rolname), quote_ident(pg_get_userbyid(m.grantor)),
        m.grantor = me.oid, pg_has_role(me.oid, m.grantor, 'USAGE'),
        """
    + _acting_columns("m.grantor")
    + """,
        EXISTS (SELECT 1 FROM pg_auth_members o
                WHERE o.roleid = m.roleid AND o.member = m.grantor AND o.admin_option
                  AND o.grantor = me.oid)
          AND NOT EXISTS (SELECT 1 FROM pg_auth_members o
                WHERE o.roleid = m.roleid AND o.member = m.grantor AND o.admin_option
                  AND o.grantor <> me.oid)
    FROM pg_auth_members m
    JOIN pg_roles granted ON granted.oid = m.roleid
    JOIN pg_roles reader ON reader.oid = m.member
    CROSS JOIN me
    WHERE reader.rolname = %s
    ORDER BY 1, 2
"""
)
# Every object in this database or on the cluster whose privileges name the reader, or that it
# owns (pg_shdepend), except USAGE on analytics and SELECT on the six views. One row per object
# and grantor, because only the grantor of a privilege can revoke it (a superuser's REVOKE acts
# as the object's owner): what it is, whether the reader owns it, the grantor, the reader's
# privileges from that grantor, their names, whether any carries GRANT OPTION, whether the
# connected user can revoke them itself, whether it has the owner's rights (for default
# privileges), whether it can act as the grantor, whether the grantor's GRANT OPTION for all of
# them came from the connected user alone, the object as REVOKE names it, the column of a column
# grant, and for default privileges the statement that removes them. Parameters are owned by
# the bootstrap superuser, OID 10.
DIRECT_RIGHTS_SQL = (
    """
    WITH reader AS (SELECT oid, rolname FROM pg_roles WHERE rolname = %(role)s),
    me AS (SELECT oid, rolsuper FROM pg_roles WHERE rolname = current_user),
    lab AS (
        SELECT 'pg_class'::regclass AS classid, c.oid AS objid, 'SELECT' AS privileges
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'analytics' AND c.relkind = 'v' AND c.relname = ANY(%(views)s)
        UNION ALL
        SELECT 'pg_namespace'::regclass, n.oid, 'USAGE'
        FROM pg_namespace n WHERE n.nspname = 'analytics'
    ),
    held AS (
        SELECT d.classid, d.objid, d.objsubid, d.deptype, r.oid AS reader, r.rolname,
            CASE
                WHEN d.classid = 'pg_class'::regclass AND d.objsubid = 0
                    THEN (SELECT relacl FROM pg_class WHERE oid = d.objid)
                WHEN d.classid = 'pg_class'::regclass
                    THEN (SELECT attacl FROM pg_attribute
                          WHERE attrelid = d.objid AND attnum = d.objsubid)
                WHEN d.classid = 'pg_namespace'::regclass
                    THEN (SELECT nspacl FROM pg_namespace WHERE oid = d.objid)
                WHEN d.classid = 'pg_database'::regclass
                    THEN (SELECT datacl FROM pg_database WHERE oid = d.objid)
                WHEN d.classid = 'pg_default_acl'::regclass
                    THEN (SELECT defaclacl FROM pg_default_acl WHERE oid = d.objid)
                WHEN d.classid = 'pg_proc'::regclass
                    THEN (SELECT proacl FROM pg_proc WHERE oid = d.objid)
                WHEN d.classid = 'pg_type'::regclass
                    THEN (SELECT typacl FROM pg_type WHERE oid = d.objid)
                WHEN d.classid = 'pg_language'::regclass
                    THEN (SELECT lanacl FROM pg_language WHERE oid = d.objid)
                WHEN d.classid = 'pg_foreign_data_wrapper'::regclass
                    THEN (SELECT fdwacl FROM pg_foreign_data_wrapper WHERE oid = d.objid)
                WHEN d.classid = 'pg_foreign_server'::regclass
                    THEN (SELECT srvacl FROM pg_foreign_server WHERE oid = d.objid)
                WHEN d.classid = 'pg_tablespace'::regclass
                    THEN (SELECT spcacl FROM pg_tablespace WHERE oid = d.objid)
                WHEN d.classid = 'pg_largeobject'::regclass
                    THEN (SELECT lomacl FROM pg_largeobject_metadata WHERE oid = d.objid)
                WHEN d.classid = 'pg_parameter_acl'::regclass
                    THEN (SELECT paracl FROM pg_parameter_acl WHERE oid = d.objid)
            END AS entries,
            CASE
                WHEN d.classid = 'pg_class'::regclass
                    THEN (SELECT relowner FROM pg_class WHERE oid = d.objid)
                WHEN d.classid = 'pg_namespace'::regclass
                    THEN (SELECT nspowner FROM pg_namespace WHERE oid = d.objid)
                WHEN d.classid = 'pg_database'::regclass
                    THEN (SELECT datdba FROM pg_database WHERE oid = d.objid)
                WHEN d.classid = 'pg_default_acl'::regclass
                    THEN (SELECT defaclrole FROM pg_default_acl WHERE oid = d.objid)
                WHEN d.classid = 'pg_proc'::regclass
                    THEN (SELECT proowner FROM pg_proc WHERE oid = d.objid)
                WHEN d.classid = 'pg_type'::regclass
                    THEN (SELECT typowner FROM pg_type WHERE oid = d.objid)
                WHEN d.classid = 'pg_language'::regclass
                    THEN (SELECT lanowner FROM pg_language WHERE oid = d.objid)
                WHEN d.classid = 'pg_foreign_data_wrapper'::regclass
                    THEN (SELECT fdwowner FROM pg_foreign_data_wrapper WHERE oid = d.objid)
                WHEN d.classid = 'pg_foreign_server'::regclass
                    THEN (SELECT srvowner FROM pg_foreign_server WHERE oid = d.objid)
                WHEN d.classid = 'pg_tablespace'::regclass
                    THEN (SELECT spcowner FROM pg_tablespace WHERE oid = d.objid)
                WHEN d.classid = 'pg_largeobject'::regclass
                    THEN (SELECT lomowner FROM pg_largeobject_metadata WHERE oid = d.objid)
                WHEN d.classid = 'pg_parameter_acl'::regclass THEN 10::oid
            END AS owner
        FROM pg_shdepend d JOIN reader r ON d.refobjid = r.oid
        WHERE d.refclassid = 'pg_authid'::regclass AND d.deptype IN ('o', 'a')
          AND d.dbid IN (0, (SELECT oid FROM pg_database WHERE datname = current_database()))
    ),
    grants AS (
        SELECT h.classid, h.objid, h.objsubid, h.deptype, e.grantor,
            string_agg(e.privilege_type
                       || CASE WHEN e.is_grantable THEN ' WITH GRANT OPTION' ELSE '' END,
                       ', ' ORDER BY e.privilege_type) AS privileges,
            array_agg(e.privilege_type ORDER BY e.privilege_type) AS types,
            coalesce(bool_or(e.is_grantable), false) AS grantable
        FROM held h
        LEFT JOIN LATERAL aclexplode(CASE WHEN h.deptype = 'a' THEN h.entries END) e
            ON e.grantee = h.reader
        GROUP BY h.classid, h.objid, h.objsubid, h.deptype, e.grantor
    )
    SELECT pg_describe_object(g.classid, g.objid, g.objsubid) AS what, g.deptype = 'o' AS owned,
        quote_ident(pg_get_userbyid(g.grantor)) AS grantor, g.privileges,
        array_to_string(g.types, ', ') AS types, g.grantable,
        g.grantor = me.oid OR (me.rolsuper AND g.grantor = h.owner) AS mine,
        pg_has_role(me.oid, h.owner, 'USAGE') AS owner_rights,
        """
    + _acting_columns("g.grantor")
    + """,
        g.grantor IS NOT NULL AND g.objsubid = 0 AND g.classid <> 'pg_default_acl'::regclass
          AND """
    + _option_only_from_me("g.grantor", "g.types", "h.entries", "h.owner")
    + """ AS option_from_me,
        CASE
            WHEN g.classid = 'pg_class'::regclass THEN (
                SELECT format('%%s %%I.%%I',
                              CASE c.relkind WHEN 'S' THEN 'SEQUENCE' ELSE 'TABLE' END,
                              n.nspname, c.relname)
                FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.oid = g.objid)
            WHEN g.classid = 'pg_namespace'::regclass THEN (
                SELECT format('SCHEMA %%I', nspname) FROM pg_namespace WHERE oid = g.objid)
            WHEN g.classid = 'pg_database'::regclass THEN (
                SELECT format('DATABASE %%I', datname) FROM pg_database WHERE oid = g.objid)
            WHEN g.classid = 'pg_proc'::regclass THEN format('ROUTINE %%s', g.objid::regprocedure)
            WHEN g.classid = 'pg_type'::regclass THEN format('TYPE %%s', g.objid::regtype)
            WHEN g.classid = 'pg_language'::regclass THEN (
                SELECT format('LANGUAGE %%I', lanname) FROM pg_language WHERE oid = g.objid)
            WHEN g.classid = 'pg_foreign_data_wrapper'::regclass THEN (
                SELECT format('FOREIGN DATA WRAPPER %%I', fdwname)
                FROM pg_foreign_data_wrapper WHERE oid = g.objid)
            WHEN g.classid = 'pg_foreign_server'::regclass THEN (
                SELECT format('FOREIGN SERVER %%I', srvname)
                FROM pg_foreign_server WHERE oid = g.objid)
            WHEN g.classid = 'pg_tablespace'::regclass THEN (
                SELECT format('TABLESPACE %%I', spcname) FROM pg_tablespace WHERE oid = g.objid)
            WHEN g.classid = 'pg_largeobject'::regclass THEN format('LARGE OBJECT %%s', g.objid)
            WHEN g.classid = 'pg_parameter_acl'::regclass THEN (
                SELECT format('PARAMETER %%I', parname)
                FROM pg_parameter_acl WHERE oid = g.objid)
        END AS target,
        CASE WHEN g.classid = 'pg_class'::regclass AND g.objsubid <> 0 THEN (
            SELECT quote_ident(attname) FROM pg_attribute
            WHERE attrelid = g.objid AND attnum = g.objsubid)
        END AS column_name,
        CASE WHEN g.classid = 'pg_default_acl'::regclass THEN (
            SELECT format(
                'ALTER DEFAULT PRIVILEGES FOR ROLE %%I%%s REVOKE ALL ON %%s FROM %%I;',
                pg_get_userbyid(a.defaclrole),
                (SELECT format(' IN SCHEMA %%I', nspname)
                 FROM pg_namespace WHERE oid = a.defaclnamespace),
                CASE a.defaclobjtype WHEN 'r' THEN 'TABLES' WHEN 'S' THEN 'SEQUENCES'
                    WHEN 'f' THEN 'FUNCTIONS' WHEN 'T' THEN 'TYPES' WHEN 'n' THEN 'SCHEMAS'
                    WHEN 'L' THEN 'LARGE OBJECTS' END,
                h.rolname)
            FROM pg_default_acl a WHERE a.oid = g.objid)
        END AS defaults
    FROM grants g
    JOIN held h USING (classid, objid, objsubid, deptype)
    CROSS JOIN me
    WHERE NOT (g.deptype = 'a' AND g.objsubid = 0
               AND (g.classid, g.objid, g.privileges) IN (SELECT * FROM lab))
    ORDER BY 1, 3
"""
)
# The reader's effective rights on Lab 4's tables and views that come through a grant to PUBLIC
# or a role membership, not a grant to the reader itself (DIRECT_RIGHTS_SQL lists those). Only
# SELECT on the six views is expected. For each table or view: its name, whether PUBLIC holds
# the rights, and the rights.
INHERITED_RIGHTS_SQL = """
    WITH reader AS (SELECT oid FROM pg_roles WHERE rolname = %(role)s),
    targets AS (
        SELECT c.oid, n.nspname, c.relname, c.relowner, c.relacl,
            (n.nspname = 'analytics' AND c.relkind = 'v' AND c.relname = ANY(%(views)s))
                AS lab_view
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f')
          AND (n.nspname = ANY(%(schemas)s) OR (n.nspname, c.relname) = ('public', 'products'))
    ),
    held AS (
        SELECT t.nspname, t.relname, p.name,
            CASE WHEN p.by_column THEN has_any_column_privilege('public', t.oid, p.name)
                 ELSE has_table_privilege('public', t.oid, p.name) END AS via_public,
            t.relowner = r.oid
              OR EXISTS (SELECT 1 FROM aclexplode(t.relacl) e
                         WHERE e.grantee = r.oid AND e.privilege_type = p.name)
              OR EXISTS (SELECT 1 FROM pg_attribute a, aclexplode(a.attacl) e
                         WHERE a.attrelid = t.oid AND e.grantee = r.oid
                           AND e.privilege_type = p.name) AS direct
        FROM targets t
        CROSS JOIN reader r
        CROSS JOIN (VALUES ('SELECT', true), ('INSERT', true), ('UPDATE', true),
                           ('DELETE', false), ('TRUNCATE', false), ('REFERENCES', true),
                           ('TRIGGER', false), ('MAINTAIN', false)) AS p(name, by_column)
        WHERE CASE WHEN p.by_column THEN has_any_column_privilege(r.oid, t.oid, p.name)
                   ELSE has_table_privilege(r.oid, t.oid, p.name) END
          AND NOT (t.lab_view AND p.name = 'SELECT')
    )
    SELECT format('%%I.%%I', nspname, relname), via_public, string_agg(name, ', ' ORDER BY name)
    FROM held
    WHERE via_public OR NOT direct
    GROUP BY nspname, relname, via_public
    ORDER BY 1, 2 DESC
"""
# Who granted PUBLIC its rights on one table, per grantor: the grantor, whether the connected
# user can revoke them itself, the privilege names, whether it can act as the grantor, and whether
# the grantor's GRANT OPTION for all of them came from the connected user alone. Column grants
# count, but only a table grant can be taken back through the grantor's GRANT OPTION here.
PUBLIC_GRANTORS_SQL = (
    """
    WITH me AS (SELECT oid, rolsuper FROM pg_roles WHERE rolname = current_user),
    target AS (SELECT oid, relowner, relacl FROM pg_class WHERE oid = %s::regclass),
    entries AS (
        SELECT e.grantor, e.privilege_type, true AS whole_table
        FROM target t, aclexplode(t.relacl) e WHERE e.grantee = 0
        UNION ALL
        SELECT e.grantor, e.privilege_type, false
        FROM target t JOIN pg_attribute a ON a.attrelid = t.oid, aclexplode(a.attacl) e
        WHERE e.grantee = 0
    ),
    grantors AS (
        SELECT grantor, array_agg(DISTINCT privilege_type) AS types,
            bool_and(whole_table) AS whole_table
        FROM entries GROUP BY grantor
    )
    SELECT quote_ident(pg_get_userbyid(g.grantor)),
        g.grantor = me.oid OR (me.rolsuper AND g.grantor = t.relowner),
        array_to_string(g.types, ', '),
        """
    + _acting_columns("g.grantor")
    + """,
        g.whole_table AND """
    + _option_only_from_me("g.grantor", "g.types", "t.relacl", "t.relowner")
    + """
    FROM grantors g CROSS JOIN me CROSS JOIN target t
    ORDER BY 1
"""
)
HISTORY_READ_SQL = f"SELECT 1 FROM {HISTORY_VIEW} LIMIT 1"


def cluster_region(cluster_arn: str) -> str | None:
    """Return the Region in an Aurora cluster ARN, or None when it is not a cluster ARN."""
    match = CLUSTER_ARN.match(cluster_arn)
    return match["region"] if match else None


def server_arguments(cluster_arn: str, secret_arn: str, region: str) -> list[str]:
    """Return the server's command-line arguments: Data API, read-only, privilege check on.

    There is no ``--allow_write_query``, so the server refuses any statement that writes, and
    ``--privilege_check enforce`` makes it refuse to start as a superuser.
    """
    return [
        "--connection_method", "RDS_API",
        "--db_type", "APG",
        "--db_cluster_arn", cluster_arn,
        "--secret_arn", secret_arn,
        "--database", DATABASE,
        "--region", region,
        "--privilege_check", "enforce",
    ]  # fmt: skip


def server_command(arguments: list[str]) -> list[str]:
    """Return the launch command: the server from its locked project, never a fetched ``latest``.

    ``SERVER_LAUNCHER`` runs the server's own ``main`` after it sets the Python log level (see
    ``server_environment``).
    """
    return [
        "uv", "run",
        "--project", str(SERVER_DIR),
        "--locked", "--quiet",
        "python", str(SERVER_LAUNCHER), *arguments,
    ]  # fmt: skip


def server_environment() -> dict[str, str]:
    """Return the environment of the server process: the AWS settings and a quiet log level.

    The MCP SDK passes almost nothing to the child process, so the ``AWS_*`` variables are
    copied. The server logs with loguru, which defaults to DEBUG and prints the server
    configuration, the cluster description and every SQL statement; ``LOGURU_LEVEL`` keeps
    warnings and errors, such as the line that says why the server refused to start. Botocore
    and the MCP SDK log through Python's logging, which mcp 2 sets to INFO; ``SERVER_LAUNCHER``
    sets it to ``MCP_SERVER_LOG_LEVEL``, so "Found credentials" and the like stay out.
    """
    environment = {name: value for name, value in os.environ.items() if name.startswith("AWS_")}
    environment["LOGURU_LEVEL"] = SERVER_LOG_LEVEL
    environment["MCP_SERVER_LOG_LEVEL"] = SERVER_LOG_LEVEL
    return environment


class McpServerNotStarted(Exception):
    """The PostgreSQL MCP server process did not start or did not answer its first request."""


class _MessageFilter(logging.Filter):
    """Drop log records whose message contains any of ``texts``."""

    def __init__(self, texts: tuple[str, ...]) -> None:
        super().__init__()
        self.texts = texts

    def filter(self, record: logging.LogRecord) -> bool:
        return not any(text in record.getMessage() for text in self.texts)


_START_FAILURE_LOGS = _MessageFilter(STRANDS_START_FAILURES)
_CTRL_C_LOGS = _MessageFilter((*STRANDS_START_FAILURES, STRANDS_ENDED_CALL))


class _PlainStopClient(MCPClient):
    """An ``MCPClient`` whose ``stop`` never leaves a coroutine that does not run.

    Strands 1.48.0 ``MCPClient.stop`` tells the background thread to close by handing its event
    loop a new ``_set_close_event`` coroutine. ``start`` calls ``stop`` itself when the server
    refuses to start, and by then that loop has ended or is in its last pass, so the coroutine
    never runs. Which of the two depends on how the threads race. If the loop has ended, closing
    the loop drops the coroutine and Python prints "coroutine ... was never awaited" at once, as
    on GitHub's Ubuntu runner. If the loop is in its last pass, the coroutine becomes a pending
    task that garbage collection frees later, with the same warning and "Task was destroyed but
    it is pending", as on macOS. Lab code cannot skip that ``stop`` call, so this ``stop`` sends
    the same signal as a plain function, which nothing warns about when it does not run. It then
    waits for the thread, closes the loop and leaves the rest of the cleanup to Strands.

    The client opens the server's stdio itself, so ``stop`` can also end a start that is still
    waiting for the server's answer, as the start-up deadline would (see ``_AnswerDeadline``).
    ``stop`` runs once at a time: a Ctrl-C stops the client on the main thread while a failed
    start stops it on Strands' worker thread, and only one of them may close the loop. The lock
    is reentrant because a Ctrl-C can also land while the main thread is itself inside
    ``stop``, and the handler then stops the client again on that thread.
    """

    def __init__(self, parameters: StdioServerParameters, seconds: float, **settings: Any) -> None:
        """Build the client and check that Strands still has the state ``stop`` uses.

        Args:
            parameters: The command that starts the server, and its environment.
            seconds: How long the server has to answer ``initialize`` before it is ended.
            **settings: The other ``MCPClient`` settings.

        Raises:
            RuntimeError: This Strands version lacks one of ``STRANDS_STOP_STATE``.
        """
        self._parameters, self._seconds = parameters, seconds
        self._answers: _AnswerDeadline | None = None
        self._stop_requested = False
        self._stopping = threading.RLock()
        super().__init__(self._open_stdio, startup_timeout=seconds, **settings)
        missing = [name for name in STRANDS_STOP_STATE if not hasattr(self, name)]
        if missing:
            raise RuntimeError(
                f"Strands' MCPClient has no {', '.join(missing)}, which _PlainStopClient in "
                "workshop_common/tools/analytics.py needs to stop it. Update _PlainStopClient "
                "for this Strands version, or delete it if MCPClient.stop no longer leaves "
                "_set_close_event unawaited."
            )
        _CLIENTS.add(self)

    @asynccontextmanager
    async def _open_stdio(
        self,
    ) -> AsyncIterator[tuple["_AnswerDeadline", ObjectSendStream[SessionMessage]]]:
        """Start the server over stdio; its messages end if it has not answered in time.

        Raises:
            RuntimeError: ``stop`` came before the server was launched, so it never is.
        """
        if self._stop_requested:
            raise RuntimeError("The MCP client was stopped before its server started.")
        deadline = anyio.current_time() + self._seconds
        async with stdio_client(self._parameters) as (read_stream, write_stream):
            self._answers = _AnswerDeadline(read_stream, deadline)
            if self._stop_requested:
                self._answers.give_up()
            yield self._answers, write_stream

    def stop(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """End a pending start or close the session, end the thread, then reset for reuse.

        Strands skips the cleanup while the interpreter exits, and so does this method. A call
        from another thread waits for one in progress, then finds the client stopped. A call
        from the Ctrl-C handler on the thread that is already stopping finishes the stop itself,
        so the loop is forgotten before it is closed and that call never uses a closed loop.

        Args:
            exc_type: The exception type, when a ``with`` block exits with an exception.
            exc_val: The exception, when a ``with`` block exits with an exception.
            exc_tb: The traceback, when a ``with`` block exits with an exception.

        Raises:
            RuntimeError: The connection to the server failed after it started (from Strands),
                or ``join`` refused a thread that Strands had not started yet. The stop flag
                is reset either way, so the next ``start`` is not ended at once.
        """
        with self._stopping:
            thread = self._background_thread
            if thread is not None and not sys.is_finalizing():
                self._stop_requested = True
                try:
                    self._end_the_thread(thread)
                finally:
                    self._answers, self._stop_requested = None, False
            super().stop(exc_type, exc_val, exc_tb)

    def _end_the_thread(self, thread: threading.Thread) -> None:
        loop = self._background_thread_event_loop
        if loop is not None:
            loop.call_soon_threadsafe(self._end_start_or_session)
        thread.join()
        loop, self._background_thread_event_loop = self._background_thread_event_loop, None
        if loop is not None:
            loop.close()

    def _end_start_or_session(self) -> None:
        """Release the background thread's wait; runs on that thread's event loop.

        A start still waiting for the server's answer ends as at the deadline, and a session
        ends when ``_close_future`` is resolved. If the thread has not opened stdio yet, or has
        not even made its loop when ``stop`` looks, ``_open_stdio`` sees ``_stop_requested``,
        which ``stop`` sets first, and ends the start instead: without launching the server
        if the flag is set by then, and before the server's first answer otherwise.
        """
        if self._answers is not None:
            self._answers.give_up()
        if self._close_future is not None and not self._close_future.done():
            self._close_future.set_result(None)


def _caused_by_failed_start(error: BaseException) -> bool:
    """Return True when ``error`` or a cause is the exception Strands raises for a failed start.

    ``Agent`` wraps it in a ``ValueError("Failed to load tool ...")``.
    """
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, (ToolProviderException, MCPClientInitializationError)):
            return True
        current = current.__cause__
    return False


def server_start_problem() -> dict[str, str]:
    """Return the ``{"error", "fix"}`` message shown when the MCP server does not start."""
    return _problem(
        "The PostgreSQL MCP server did not start. The server's error line in the terminal, if "
        "there is one, gives the reason.",
        "The usual causes:\n"
        "- MCP_READER_SECRET_ARN points at an admin secret: the server refuses roles in "
        "rds_superuser, so use the mcp_reader secret (the McpReaderSecretArn output).\n"
        "- The secret cannot be read: check MCP_READER_SECRET_ARN and your Secrets Manager "
        "permissions.\n"
        "- DB_CLUSTER_ARN is wrong: check it in ~/.workshop/pg-env.sh.\n"
        "- The server was still installing its packages on a first start, so it did not answer "
        f"within {STARTUP_TIMEOUT_SECONDS} seconds and printed no error line: run `uv sync "
        "--locked --project 04-mcp-data-agent/mcp-server`, then start the agent again. On the "
        "workshop's Code Editor, setup already ran that command, so look at the next cause.\n"
        "- The server's AWS calls had not finished by then. Before it answers, it reads the "
        "reader secret from Secrets Manager, looks up the cluster and runs a query through the "
        "RDS Data API, so starting the agent again may not help. Run `workshop-refresh-env`: "
        "it calls Amazon RDS and Secrets Manager from this terminal and says which call failed "
        "and why. It does not read the reader secret or use the Data API. If it reports nothing "
        "wrong, run a query the way the server does: `aws rds-data execute-statement "
        '--resource-arn "$DB_CLUSTER_ARN" --secret-arn "$MCP_READER_SECRET_ARN" '
        f'--database {DATABASE} --sql "SELECT 1" '
        '--region "$(echo "$DB_CLUSTER_ARN" | cut -d: -f4)" '
        "--cli-connect-timeout 10 --cli-read-timeout 30`. When the query works, it prints JSON "
        'with `"longValue": 1`. An error says what failed, such as a missing permission or a '
        'secret it cannot read. "Connect timeout on endpoint URL" or "Read timeout on endpoint '
        'URL" means the Data API did not answer this host in time. Fix what either command '
        "reports. " + restart_with(REFRESH_SETTINGS),
    )


@contextmanager
def reporting_a_failed_start() -> Iterator[None]:
    """Raise ``McpServerNotStarted`` for a failed MCP server start, and drop Strands' logs of it.

    Wrap the code that starts the client (building the ``Agent`` starts it). When the server
    exits at startup, the MCP SDK raises an exception group from its background thread and
    Strands logs it twice with ``logger.exception``, then raises ``ToolProviderException``.
    This block raises ``McpServerNotStarted`` from that exception, which keeps the original as
    its cause; the callers catch it and show ``server_start_problem`` instead of a traceback.
    Only the start-failure log records, which would print the traceback, are dropped, and only
    inside this block; the server's own stderr line and every other log record still reach the
    terminal. Any other exception leaves the block unchanged.
    """
    loggers = [logging.getLogger(name) for name in STRANDS_START_LOGGERS]
    for logger in loggers:
        logger.addFilter(_START_FAILURE_LOGS)
    try:
        yield
    except Exception as error:
        if not _caused_by_failed_start(error):
            raise
        raise McpServerNotStarted(str(error)) from error
    finally:
        for logger in loggers:
            logger.removeFilter(_START_FAILURE_LOGS)


class _AnswerDeadline(ObjectReceiveStream[SessionMessage | Exception]):
    """The server's messages, ended at ``deadline`` unless the server has answered by then.

    Strands builds its ``ClientSession`` without a read timeout and ``MCPClient`` has no setting
    for one. So after Strands' own start-up timeout its background thread keeps waiting in
    ``session.initialize()`` until the server answers or exits, and ``stop`` waits for that
    thread. Ending this stream at the deadline is what the MCP SDK sees when a server exits:
    the pending request fails with "Connection closed", Strands reports a failed start, and
    ``stdio_client`` closes the server's stdin and then ends its process group. The first
    JSON-RPC response, the answer to ``initialize``, removes the deadline; a notification does
    not. One case outlives the start: under ``uv run``, a server that answers during the 2
    seconds the MCP SDK waits after closing its stdin, and ignores that close, keeps running,
    because ``uv`` then exits and the SDK ends nothing more; the real server exits when its
    stdin closes.
    """

    def __init__(
        self, stream: ObjectReceiveStream[SessionMessage | Exception], deadline: float
    ) -> None:
        self._stream = stream
        self._deadline: float | None = deadline
        self._scope: anyio.CancelScope | None = None

    async def receive(self) -> SessionMessage | Exception:
        """Return the server's next message, or end the stream once the deadline has passed."""
        if self._deadline is None:
            return await self._stream.receive()
        with anyio.CancelScope(deadline=self._deadline) as self._scope:
            message = await self._stream.receive()
            if _is_answer(message):
                self._deadline = None
            return message
        raise anyio.EndOfStream

    def give_up(self) -> None:
        """End the wait for an answer now, as the deadline would; call it on the loop's thread."""
        if self._deadline is not None:
            self._deadline = -math.inf
            if self._scope is not None:
                self._scope.cancel()

    async def aclose(self) -> None:
        await self._stream.aclose()


def _is_answer(message: SessionMessage | Exception) -> bool:
    return isinstance(message, SessionMessage) and isinstance(
        message.message.root, (JSONRPCResponse, JSONRPCError)
    )


_CLIENTS: weakref.WeakSet[_PlainStopClient] = weakref.WeakSet()


@contextmanager
def stopping_on_ctrl_c() -> Iterator[None]:
    """While the block runs, Ctrl-C stops lab 4's MCP servers, prints one line and exits 130.

    A ``KeyboardInterrupt`` would wait for the rest of the question: Strands runs each question
    and each client start on a worker thread, ``BedrockModel`` reads its stream on another, and
    Python joins both before it exits. So the handler prints ``CTRL_C_LINE``, stops every client
    through ``stop``, which ends a pending start or an in-flight tool call and then the server's
    process, and exits with ``os._exit`` without waiting for the model's current response. A
    second Ctrl-C is ignored while the servers stop, which takes a few seconds at most.
    """
    previous = signal.signal(signal.SIGINT, _stop_servers_and_exit)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _stop_servers_and_exit(signum: int, frame: FrameType | None) -> None:
    """Print ``CTRL_C_LINE``, stop every client and exit, even if printing fails.

    A print raises when nobody reads stderr (``BrokenPipeError``) or when the signal landed
    while the main thread was writing to the same stream. Nothing can report that, so the
    clients still stop and the process still exits with ``CTRL_C_EXIT_STATUS``.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        print(CTRL_C_LINE, file=sys.stderr, flush=True)
    finally:
        try:
            _stop_clients()
        finally:
            os._exit(CTRL_C_EXIT_STATUS)


def _stop_clients() -> None:
    for name in STRANDS_START_LOGGERS:
        logging.getLogger(name).addFilter(_CTRL_C_LOGS)
    failures = []
    for client in list(_CLIENTS):
        try:
            client.stop(None, None, None)
        except Exception as error:
            failures.append(error)
    for error in failures:
        print(f"The MCP client did not stop cleanly: {error}", file=sys.stderr, flush=True)
    sys.stdout.flush()


def launch_client(arguments: list[str]) -> MCPClient:
    """Return an MCP client that starts the server with ``arguments`` and keeps two tools.

    The server also offers ``create_cluster`` and ``connect_to_database``; the allow-list hides
    them from the agent. With no ``--db_type`` among the arguments the server starts without
    connecting to a database, which is how the tests list its tools offline. The client's
    ``stop`` leaves nothing behind that Python warns about (see ``_PlainStopClient``). A server
    that has not answered within ``STARTUP_TIMEOUT_SECONDS`` is ended, so a start that fails
    returns by then plus the MCP SDK's few seconds of shutdown (see ``_AnswerDeadline``).
    """
    command = server_command(arguments)
    parameters = StdioServerParameters(
        command=command[0], args=command[1:], env=server_environment()
    )
    return _PlainStopClient(
        parameters, STARTUP_TIMEOUT_SECONDS, tool_filters={"allowed": list(ALLOWED_TOOLS)}
    )


def _missing_variables() -> list[str]:
    names = ("DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN")
    return [name for name in names if not os.environ.get(name)]


def _problem(error: str, fix: str = SETUP_FIX) -> dict[str, str]:
    """Return ``{"error", "fix"}`` with the error ending in a full stop, whoever prints it."""
    return {"error": error if error.endswith(".") else f"{error}.", "fix": fix}


def settings_problem() -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when the MCP server's settings are missing, else None.

    The settings are ``DB_CLUSTER_ARN``, which must be an Aurora cluster ARN, and
    ``MCP_READER_SECRET_ARN``.
    """
    missing = _missing_variables()
    if missing:
        verb = "is" if len(missing) == 1 else "are"
        return _problem(
            f"{' and '.join(missing)} {verb} not set, so the MCP server has no cluster to use"
        )
    cluster_arn = os.environ["DB_CLUSTER_ARN"]
    if cluster_region(cluster_arn) is None:
        return _problem(
            f"DB_CLUSTER_ARN is not an Aurora cluster ARN: {cluster_arn!r}",
            "Check DB_CLUSTER_ARN in ~/.workshop/pg-env.sh. " + SETUP_FIX,
        )
    return None


def view_presence(conn: psycopg.Connection) -> dict[str, bool]:
    """Return whether each of the six ``ANALYTICS_VIEWS`` exists, keyed ``analytics.<view>``."""
    rows = conn.execute(VIEW_NAMES_SQL, (list(ANALYTICS_VIEWS),)).fetchall()
    return {f"analytics.{name}": exists for name, exists in rows}


def missing_views(conn: psycopg.Connection) -> list[str]:
    """Return the ``analytics.<view>`` names of the ``ANALYTICS_VIEWS`` that do not exist."""
    return [name for name, exists in view_presence(conn).items() if not exists]


def reader_exists(conn: psycopg.Connection) -> bool:
    """Return True when the cluster-wide ``mcp_reader`` role exists."""
    found = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (READER_ROLE,)).fetchone()
    return found is not None


def _attribute_names(names: list[str]) -> str:
    plural = "s" if len(names) > 1 else ""
    return f"{READER_ROLE} has the {' and '.join(names)} attribute{plural}."


def _right(problem: str, fix: str = "") -> str:
    """Return a right as printed: what it is, then on its own line the SQL that removes it.

    The SQL line holds nothing else, so it can be pasted into psql or run with ``psql -c``.
    """
    return f"{problem}\n{fix}" if fix else problem


def _can_remove(name: str, mine: dict[str, bool]) -> bool:
    """Return True when the connected user may remove the attribute from a role it administers.

    Since PostgreSQL 16 a role with CREATEROLE changes CREATEDB, REPLICATION or BYPASSRLS only
    when it has that attribute itself, and only a superuser changes SUPERUSER.
    """
    if mine["SUPERUSER"]:
        return True
    return mine["CREATEROLE"] and (name == "CREATEROLE" or mine[name])


def _attribute_problems(flags: tuple[bool, ...], admin: str) -> tuple[list[str], list[str]]:
    """Return the attribute rights to list first and the one to list last.

    A superuser reader that only a superuser can change gets one right that says so. Attributes
    the connected user can remove get ALTER ROLE. Others get a drop of the role, listed last
    because it fails while another grantor's grant to the reader remains.
    """
    count = len(READER_ATTRIBUTES)
    held = dict(zip(READER_ATTRIBUTES, flags[:count], strict=True))
    mine = dict(zip(READER_ATTRIBUTES, flags[count:], strict=True))
    names = [name for name in READER_ATTRIBUTES if held[name]]
    if not names:
        return [], []
    revoke = " ".join(f"NO{name}" for name in names)
    it = "them" if len(names) > 1 else "it"
    if held["SUPERUSER"] and not mine["SUPERUSER"]:
        return [
            _right(
                f"{_attribute_names(names)} Only a superuser can remove {it}, and the PG* user "
                "is not one. On Aurora only AWS has a superuser, so no participant role can "
                f"have SUPERUSER. {RUN_AS.format(role='a superuser')}",
                f"ALTER ROLE {READER_ROLE} {revoke};",
            )
        ], []
    removable = [name for name in names if _can_remove(name, mine)]
    kept = [name for name in names if name not in removable]
    first = [
        _right(
            _attribute_names(removable),
            f"ALTER ROLE {READER_ROLE} {' '.join(f'NO{name}' for name in removable)};",
        )
    ] if removable else []
    last = [
        _right(
            f"{_attribute_names(kept)} Only a superuser, or a role that has the same attribute, "
            f"can remove {'them' if len(kept) > 1 else 'it'}, and the PG* user cannot. The next "
            "line drops the role, after the other fixes, so that setup_reader.py can create it "
            "again.",
            DROP_READER_FIX.format(reader=READER_ROLE, admin=admin),
        )
    ] if kept else []
    return first, last


def _granted_by_another(granted: str, grantor: str, revoke: str, ways: tuple, admin: str) -> str:
    """Return a grant that only ``grantor`` can revoke, with the SQL line that removes it.

    The first way that applies wins. The connected user acts as the grantor for the one REVOKE,
    which removes only the grant to the reader. Or it takes back, with CASCADE, the right to
    grant that only it gave the grantor, which removes every grant of it the grantor made. Or
    the right names the grantor, who must run the REVOKE.

    Args:
        granted: The sentence that says what the reader holds and who granted it.
        grantor: The grantor, quoted as an identifier.
        revoke: The REVOKE the grantor runs.
        ways: Whether the connected user can SET ROLE to the grantor now, whether it can make
            itself a member first, and the take-back statement, or a false value when the
            connected user is not the only source of the grantor's right to grant.
        admin: The connected user, quoted as an identifier.
    """
    can_set, can_take, take_back = ways
    only = f"{granted} Only {grantor} can revoke it"
    if can_set or can_take:
        act = f"SET ROLE {grantor}; {revoke} RESET ROLE;"
        if not can_set:
            act = f"GRANT {grantor} TO {admin}; {act} REVOKE {grantor} FROM {admin};"
        return _right(f"{only}, so the next line acts as {grantor}.", act)
    if take_back:
        return _right(
            f"{only}, but only the PG* user gave {grantor} the right to grant it. Taking that "
            f"right back also removes every other grant of it that {grantor} made.",
            take_back,
        )
    return _right(f"{only}. {RUN_AS.format(role=grantor)}", revoke)


def _membership_problem(row: tuple, admin: str) -> str:
    role, grantor, mine, acts_for, can_set, can_take, option_from_me = row
    member = f"{READER_ROLE} is a member of {role}"
    revoke = f"REVOKE {role} FROM {READER_ROLE};"
    if mine:
        return _right(f"{member}, so it has that role's rights.", revoke)
    granted = f"{member}, granted by {grantor}, so it has that role's rights."
    if acts_for:
        return _right(granted, f"REVOKE {role} FROM {READER_ROLE} GRANTED BY {grantor};")
    take_back = option_from_me and f"REVOKE ADMIN OPTION FOR {role} FROM {grantor} CASCADE;"
    return _granted_by_another(granted, grantor, revoke, (can_set, can_take, take_back), admin)


def _direct_problem(row: Any, admin: str) -> str:
    """Return one grant to the reader (a ``DIRECT_RIGHTS_SQL`` row) with the SQL that removes it.

    A grant by another role names only the privileges that role granted, and a column grant
    names its column, so that role's REVOKE needs no right beyond the ones it granted.
    """
    held = f"{READER_ROLE} has {row.privileges or 'rights'} on {row.what}"
    if not (row.defaults or row.target):
        return f"{held}. This check has no REVOKE for that kind of object."
    cascade = " CASCADE" if row.grantable else ""
    revoke = row.defaults or f"REVOKE ALL ON {row.target} FROM {READER_ROLE}{cascade};"
    if row.grantor is None or row.mine or (row.defaults and row.owner_rights):
        return _right(f"{held}, granted to it directly.", revoke)
    if not row.defaults:
        granted = row.types
        if row.column_name:
            granted = ", ".join(f"{name} ({row.column_name})" for name in row.types.split(", "))
        revoke = f"REVOKE {granted} ON {row.target} FROM {READER_ROLE}{cascade};"
    take_back = row.option_from_me and (
        f"REVOKE GRANT OPTION FOR {row.types} ON {row.target} FROM {row.grantor} CASCADE;"
    )
    granted = f"{held}, granted by {row.grantor}."
    ways = (row.can_set, row.can_take, take_back)
    return _granted_by_another(granted, row.grantor, revoke, ways, admin)


def _direct_problems(conn: psycopg.Connection, names: dict, admin: str) -> list[str]:
    """Return what the reader owns, as one right, then each grant to it with its SQL line."""
    with conn.cursor(row_factory=namedtuple_row) as cursor:
        rows = cursor.execute(DIRECT_RIGHTS_SQL, names).fetchall()
    owned = [row.what for row in rows if row.owned]
    take_over = OWNER_FIX.format(reader=READER_ROLE, admin=admin)
    problems = [_right(f"{READER_ROLE} owns {', '.join(owned)}.", take_over)] if owned else []
    return problems + [_direct_problem(row, admin) for row in rows if not row.owned]


def _public_problems(conn: psycopg.Connection, table: str, admin: str) -> list[str]:
    """Return PUBLIC's rights on ``table``, one per grantor, each with the SQL that removes it."""
    problems = []
    for grantor, mine, types, can_set, can_take, option_from_me in conn.execute(
        PUBLIC_GRANTORS_SQL, (table,)
    ).fetchall():
        held = f"{READER_ROLE} has {types} on {table} through a grant to PUBLIC"
        if mine:
            revoke = f"REVOKE ALL ON TABLE {table} FROM PUBLIC;"
            problems.append(_right(f"{held}, which every role has.", revoke))
            continue
        take_back = option_from_me and (
            f"REVOKE GRANT OPTION FOR {types} ON TABLE {table} FROM {grantor} CASCADE;"
        )
        granted = f"{held} by {grantor}, which every role has."
        # Safe for column grants: a table-level REVOKE removes them, and only rights on this list.
        revoke = f"REVOKE {types} ON TABLE {table} FROM PUBLIC;"
        ways = (can_set, can_take, take_back)
        problems.append(_granted_by_another(granted, grantor, revoke, ways, admin))
    return list(dict.fromkeys(problems))


def _inherited_problems(conn: psycopg.Connection, row: tuple, admin: str) -> list[str]:
    table, via_public, privileges = row
    if via_public:
        return _public_problems(conn, table, admin)
    return [
        f"{READER_ROLE} has {privileges} on {table} through a role it is a member of. Revoking "
        "that membership, listed above, removes it."
    ]


def reader_rights_problems(conn: psycopg.Connection) -> list[str]:
    """Return each right ``mcp_reader`` holds beyond Lab 4's grants, with what removes it.

    Lab 4 gives the role ``USAGE`` on ``analytics`` and ``SELECT`` on the six ``ANALYTICS_VIEWS``.
    This reads the catalogs and changes nothing. It covers elevated attributes; role memberships,
    whose rights the role inherits; every grant to the role and every object it owns, in this
    database or on the cluster (``pg_shdepend``); and its effective rights on the tables and views
    in ``LAB_4_SCHEMAS`` and ``public.products`` that come through ``PUBLIC`` or a membership.
    Grants to ``PUBLIC`` elsewhere, such as the defaults on ``pg_catalog``, are every role's and
    are not listed.

    Each SQL line is one the connected user can run, such as Aurora's master user, who is not a
    superuser, unless the sentence before it names the role that must run it. A grant counts
    once per grantor, because only its grantor can revoke it: the connected user acts as that
    grantor when it can, or takes back, with CASCADE, the right to grant that only it gave the
    grantor (see ``_granted_by_another``).

    Returns:
        One entry per right, in the order to run them: a sentence that says what the right is,
        then, after a newline, the one SQL line that removes it. A right that a membership gives
        has no SQL line of its own. Empty when the role does not exist or holds only Lab 4's
        grants. A superuser gets only the attribute right, because every privilege check passes
        for one.
    """
    flags = conn.execute(ATTRIBUTES_SQL, (READER_ROLE,)).fetchone()
    if flags is None:
        return []
    admin = conn.execute("SELECT quote_ident(current_user)").fetchone()[0]
    problems, last = _attribute_problems(flags, admin)
    if flags[0]:
        return problems
    rows = conn.execute(MEMBERSHIPS_SQL, (READER_ROLE,)).fetchall()
    problems += [_membership_problem(row, admin) for row in rows]
    names = {"role": READER_ROLE, "views": list(ANALYTICS_VIEWS), "schemas": list(LAB_4_SCHEMAS)}
    problems += _direct_problems(conn, names, admin)
    for row in conn.execute(INHERITED_RIGHTS_SQL, names).fetchall():
        problems += _inherited_problems(conn, row, admin)
    return problems + last


def history_problem(conn: psycopg.Connection) -> tuple[str, str] | None:
    """Return why the history view cannot be read now and its fix, or None when it returns a row.

    It reads one row of ``HISTORY_VIEW`` as the connected user, who owns the view in the
    workshop, so the read uses the same rights as the reader's read through the view. The
    statement stops after ``HISTORY_TIMEOUT``. On Aurora the view reads Parquet files in
    Amazon S3 through ``aurora_analytics``; locally a test stands in a table or view. A read
    that runs out of time gets ``HISTORY_TIMEOUT_FIX``, because a first read from Amazon S3 can
    be slow; an error or no rows gets ``HISTORY_FIX``.
    """
    try:
        with conn.transaction():
            conn.execute(f"SET LOCAL statement_timeout = '{HISTORY_TIMEOUT}'")
            row = conn.execute(HISTORY_READ_SQL).fetchone()
    except psycopg.errors.QueryCanceled:
        slow = f"reading one row of {HISTORY_VIEW} took longer than {HISTORY_TIMEOUT}"
        return slow, HISTORY_TIMEOUT_FIX
    except psycopg.Error as error:
        detail = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        return f"{HISTORY_VIEW} cannot be read: {detail}", HISTORY_FIX
    return None if row else (f"{HISTORY_VIEW} returns no rows", HISTORY_FIX)


def seeded_problem(conn: psycopg.Connection) -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when Lab 4, task 1 is not complete here, else None.

    That task seeds the orders, which creates the six ``ANALYTICS_VIEWS``, and creates the
    read-only ``mcp_reader`` role with ``SELECT`` on them. The checks run in this order and the
    first problem is returned: no view at all (``NOT_SEEDED``, the task has not run), some
    views missing (an interrupted seed), no role, a view the role cannot read, rights beyond
    Lab 4's grants, and last a bounded read of the history (see ``history_problem``).
    """
    presence = view_presence(conn)
    if not any(presence.values()):
        return _problem(NOT_SEEDED, SEED_FIX)
    missing = [name for name, exists in presence.items() if not exists]
    if missing:
        return _problem(f"the seed did not finish: {', '.join(missing)} not created", RESEED_FIX)
    if not reader_exists(conn):
        return _problem(NO_READER, SEED_FIX)
    names = {"role": READER_ROLE, "views": list(ANALYTICS_VIEWS)}
    unreadable = [row[0] for row in conn.execute(UNREADABLE_VIEWS_SQL, names)]
    if unreadable:
        return _problem(f"{READER_ROLE} cannot read {', '.join(unreadable)}", GRANT_FIX)
    extra = reader_rights_problems(conn)
    if extra:
        count = f"{len(extra)} right" + ("s" if len(extra) > 1 else "")
        return _problem(f"{READER_ROLE} has {count} that Lab 4 does not give it", RIGHTS_FIX)
    history = history_problem(conn)
    if history:
        return _problem(*history)
    return None


def mcp_client() -> MCPClient | dict[str, str]:
    """Return the MCP client for the workshop cluster, built from the environment.

    The server's Region is the cluster's own, read from ``DB_CLUSTER_ARN``, not the Region of
    the Bedrock model.

    Returns:
        An ``MCPClient``, or ``{"error", "fix"}`` when ``DB_CLUSTER_ARN`` or
        ``MCP_READER_SECRET_ARN`` is unset or ``DB_CLUSTER_ARN`` is not an Aurora cluster ARN.
    """
    problem = settings_problem()
    if problem:
        return problem
    cluster_arn = os.environ["DB_CLUSTER_ARN"]
    region = cluster_region(cluster_arn)
    arguments = server_arguments(cluster_arn, os.environ["MCP_READER_SECRET_ARN"], region)
    return launch_client(arguments)


def connection_details(rds_client: Any = None) -> dict[str, str]:
    """Return the values every ``run_query`` and ``get_table_schema`` call must carry.

    The server keys its connection on the cluster's writer endpoint, which it reads from
    Amazon RDS at startup, so the agent has to repeat that endpoint in each call.

    Args:
        rds_client: An Amazon RDS client; built for the cluster's Region when omitted.

    Returns:
        ``connection_method``, ``cluster_identifier``, ``db_endpoint`` and ``database``, or
        ``{"error", "fix"}`` when the cluster ARN is missing or malformed or the cluster cannot
        be described.
    """
    cluster_arn = os.environ.get("DB_CLUSTER_ARN", "")
    match = CLUSTER_ARN.match(cluster_arn)
    if not match:
        return _problem(f"DB_CLUSTER_ARN is not set to an Aurora cluster ARN: {cluster_arn!r}")
    identifier = match["id"]
    client = rds_client or boto3.client("rds", region_name=match["region"])
    try:
        clusters = client.describe_db_clusters(DBClusterIdentifier=identifier)["DBClusters"]
    except (BotoCoreError, ClientError) as error:
        return _problem(
            f"could not describe the cluster {identifier}: {error}",
            "Check that DB_CLUSTER_ARN names this workshop's cluster and that your role has "
            "rds:DescribeDBClusters on it.",
        )
    return {
        "connection_method": "rdsapi",
        "cluster_identifier": identifier,
        "db_endpoint": clusters[0]["Endpoint"],
        "database": DATABASE,
    }
