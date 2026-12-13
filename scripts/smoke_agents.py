"""Live smoke test: both Claude models answer through Strands and Titan returns 1024 floats.

Run from the repository root with AWS credentials and Bedrock access in ``AWS_REGION``:

    AWS_REGION=us-west-2 uv run python scripts/smoke_agents.py
"""

from strands import Agent

from workshop_common.bedrock import agent_model, embed
from workshop_common.pins import CLAUDE_HAIKU, CLAUDE_SONNET


def main() -> None:
    """Ask each pinned Claude model for one word, then embed one word."""
    for model_id in (CLAUDE_SONNET, CLAUDE_HAIKU):
        agent = Agent(model=agent_model(model_id), callback_handler=None)
        result = agent("Reply with the single word: ready")
        print(f"OK {model_id}: {str(result).strip()}")
    print(len(embed("ready")))


if __name__ == "__main__":
    main()
