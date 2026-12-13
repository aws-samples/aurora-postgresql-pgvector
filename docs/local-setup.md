# Local setup details

These notes explain steps of [Set up once](../README.md#set-up-once) for your own machine.

## Python version

The labs pin an exact Python patch release, which the root README's
[Versions](../README.md#versions) table names. A package manager's older release of the same
minor version, such as Homebrew's, does not satisfy the exact pin, and the pinned uv cannot
download this patch release. Install it with the installer from python.org or with pyenv. uv
finds the interpreter through the `.python-version` file.

Option for a laptop only: if you cannot install 3.14.11, run `export UV_PYTHON=3.14` to make
uv use any 3.14.x interpreter. Results may differ from CI and the hosted environment, which
run 3.14.11. `UV_PYTHON` affects every uv project in that shell, so run `unset UV_PYTHON`
when you are done.

The option does not reach the Lab 4 MCP server. The labs start the server with your AWS settings
but without `UV_PYTHON`, so its `uv run` still looks for the pinned patch release, and the Lab 4
agent and the Lab 6 analytics specialist cannot start it without that interpreter.

## The MCP server's own lock file

The Lab 4 MCP server has its own project and lock file in `04-mcp-data-agent/mcp-server`,
because it needs a newer `mcp` package than Strands Agents does. That is why Set up once runs
`uv sync --locked` twice.

## The Region

The labs read `AWS_REGION` first, then the Region in your AWS configuration. With neither, they
stop and say how to set one.

## The .env file

`06-capstone-multi-agent/env.example` lists the settings for the three specialists. No lab reads `.env`
itself, so Set up once exports its values into your shell with `set -a`, `source ./.env` and `set +a`. A
line you leave blank exports an empty value, and the labs treat an empty value as not set.

Do not source `.env` in the workshop's Code Editor: its blank lines would replace the settings
that `~/.workshop/pg-env.sh` loaded.
