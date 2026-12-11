"""The words a fix uses when the shell that runs a lab needs a changed environment variable."""

# A running command or app keeps the environment it started with, so a changed variable takes
# effect only after a restart from the terminal that started it. Each fix says so in these words.
RESTART_WITH = (
    "in the terminal that started this command or app, stop it, run {command}, then start it again"
)
