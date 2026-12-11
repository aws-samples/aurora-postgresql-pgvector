"""The words a fix uses when the shell that runs a lab needs a changed environment variable."""

# A running command or app keeps the environment it started with, so a changed variable takes
# effect only after a restart from the terminal that started it. Each fix says so in these words.
RESTART_WITH = (
    "in the terminal that started this command or app, stop it, run {command}, then start it again"
)
# workshop-refresh-env writes ~/.workshop/pg-env.sh; sourcing it loads the settings it wrote.
REFRESH_SETTINGS = "`workshop-refresh-env` and `source ~/.workshop/pg-env.sh`"


def restart_with(command: str) -> str:
    """Return the sentence that tells a participant to run ``command`` and start again.

    Args:
        command: The shell command, in backticks, that changes the environment.

    Returns:
        "In the terminal that started this command or app, stop it, run ``command``, then start
        it again."
    """
    clause = RESTART_WITH.format(command=command)
    return f"{clause[0].upper()}{clause[1:]}."
