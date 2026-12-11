"""Start the locked PostgreSQL MCP server with Python logging at the level the agent asks for.

The server builds mcp 2's ``MCPServer`` when its module is imported, and that sets the root
logger to INFO with a Rich handler. mcp 2 reads no environment setting for the level (mcp 1's
``FASTMCP_LOG_LEVEL`` is gone), so botocore's INFO records, such as "Found credentials from IAM
Role", reach the terminal of the agent that started the server. This script imports the server,
sets the root logger to ``MCP_SERVER_LOG_LEVEL`` (``workshop_common.tools.analytics`` passes
WARNING), then runs the server's own ``main`` with the same arguments. The server's own lines,
"Refusing to start" among them, go through loguru, which ``LOGURU_LEVEL`` sets.

Run it from the server's locked project, as the agent does:

    uv run --project 04-mcp-data-agent/mcp-server --locked --quiet \
        python 04-mcp-data-agent/mcp-server/start_server.py --connection_method RDS_API ...
"""

import logging
import os
import sys

from awslabs.postgres_mcp_server.server import main

logging.getLogger().setLevel(os.environ.get("MCP_SERVER_LOG_LEVEL", "WARNING"))
sys.exit(main())
