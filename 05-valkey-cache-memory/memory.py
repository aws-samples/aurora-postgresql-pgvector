"""Agent memory in Valkey: a Strands ``SessionRepository`` that keeps conversations as JSON.

Pass it to ``RepositorySessionManager`` and a Strands agent saves every message as it happens
and restores the conversation when you build an agent with the same session ID.

Keys (every value is JSON, every key expires 24 hours after the conversation's last write):

    session:<id>                                  the session
    session:<id>:agent:<agent_id>                 the agent: its state and conversation manager
    session:<id>:agent:<agent_id>:message:<n>     message number n, counted from 0
    session:<id>:agent:<agent_id>:messages        sorted set of message numbers, for ordering

The keys hash to different slots, and ElastiCache Serverless is a cluster, so every command and
every command here names one key. Pipelines only batch such commands and are not transactions
(``transaction=False``): a transaction across slots fails with CROSSSLOT.
"""

import json
import re
from typing import Any

from strands.session import SessionRepository
from strands.types.exceptions import SessionException
from strands.types.session import Session, SessionAgent, SessionMessage

TTL_SECONDS = 24 * 60 * 60
VALID_ID = re.compile(r"[A-Za-z0-9_.-]+")


def _checked(kind: str, value: str) -> str:
    """Return ``value`` when it is safe inside a key, else raise.

    ``:`` separates the key parts and ``*`` or a space would match other sessions in a key
    pattern, so IDs may hold only letters, digits, ``_``, ``.`` and ``-``.
    """
    if not VALID_ID.fullmatch(value):
        raise ValueError(
            f"{kind}_id=<{value!r}> | use only letters, digits, '_', '.' and '-' in the {kind} ID"
        )
    return value


def session_key(session_id: str) -> str:
    """Return the key of a session."""
    return f"session:{_checked('session', session_id)}"


def agent_key(session_id: str, agent_id: str) -> str:
    """Return the key of an agent in a session."""
    return f"{session_key(session_id)}:agent:{_checked('agent', agent_id)}"


def message_key(session_id: str, agent_id: str, message_id: int) -> str:
    """Return the key of one message of an agent."""
    return f"{agent_key(session_id, agent_id)}:message:{int(message_id)}"


def index_key(session_id: str, agent_id: str) -> str:
    """Return the key of the sorted set that lists an agent's message numbers."""
    return f"{agent_key(session_id, agent_id)}:messages"


class ValkeySessionRepository(SessionRepository):
    """A Strands session repository whose storage is a Valkey (or Redis OSS) client.

    Args:
        client: A ``valkey.cluster.ValkeyCluster`` client. Values are read as bytes or text.
        ttl_seconds: How long a conversation lives after its last write.
    """

    def __init__(self, client: Any, *, ttl_seconds: int = TTL_SECONDS):
        self.client = client
        self.ttl_seconds = ttl_seconds

    def create_session(self, session: Session, **kwargs: Any) -> Session:
        """Store a new session; fail when one with the same ID exists."""
        key = session_key(session.session_id)
        if not self.client.set(key, json.dumps(session.to_dict()), nx=True, ex=self.ttl_seconds):
            raise SessionException(f"Session {session.session_id} already exists")
        return session

    def read_session(self, session_id: str, **kwargs: Any) -> Session | None:
        """Return the session, or None when it does not exist or has expired."""
        raw = self.client.get(session_key(session_id))
        return None if raw is None else Session.from_dict(json.loads(raw))

    def create_agent(self, session_id: str, session_agent: SessionAgent, **kwargs: Any) -> None:
        """Store a new agent in the session."""
        key = agent_key(session_id, session_agent.agent_id)
        self.client.set(key, json.dumps(session_agent.to_dict()), ex=self.ttl_seconds)
        self._renew(session_id, session_agent.agent_id)

    def read_agent(self, session_id: str, agent_id: str, **kwargs: Any) -> SessionAgent | None:
        """Return the agent, or None when it does not exist."""
        raw = self.client.get(agent_key(session_id, agent_id))
        return None if raw is None else SessionAgent.from_dict(json.loads(raw))

    def update_agent(self, session_id: str, session_agent: SessionAgent, **kwargs: Any) -> None:
        """Replace the stored agent, keeping its creation time."""
        previous = self.read_agent(session_id, session_agent.agent_id)
        if previous is None:
            raise SessionException(
                f"Agent {session_agent.agent_id} in session {session_id} does not exist"
            )
        session_agent.created_at = previous.created_at
        key = agent_key(session_id, session_agent.agent_id)
        self.client.set(key, json.dumps(session_agent.to_dict()), ex=self.ttl_seconds)
        self._renew(session_id, session_agent.agent_id)

    def create_message(
        self, session_id: str, agent_id: str, session_message: SessionMessage, **kwargs: Any
    ) -> None:
        """Store a message and add its number to the agent's ordered index."""
        number = session_message.message_id
        self.client.set(
            message_key(session_id, agent_id, number),
            json.dumps(session_message.to_dict()),
            ex=self.ttl_seconds,
        )
        self.client.zadd(index_key(session_id, agent_id), {str(number): number})
        self._renew(session_id, agent_id)

    def read_message(
        self, session_id: str, agent_id: str, message_id: int, **kwargs: Any
    ) -> SessionMessage | None:
        """Return one message, or None when it does not exist."""
        raw = self.client.get(message_key(session_id, agent_id, message_id))
        return None if raw is None else SessionMessage.from_dict(json.loads(raw))

    def update_message(
        self, session_id: str, agent_id: str, session_message: SessionMessage, **kwargs: Any
    ) -> None:
        """Replace a stored message (Strands does this to redact it), keeping its creation time."""
        number = session_message.message_id
        previous = self.read_message(session_id, agent_id, number)
        if previous is None:
            raise SessionException(f"Message {number} does not exist")
        session_message.created_at = previous.created_at
        key = message_key(session_id, agent_id, number)
        self.client.set(key, json.dumps(session_message.to_dict()), ex=self.ttl_seconds)
        self._renew(session_id, agent_id)

    def list_messages(
        self,
        session_id: str,
        agent_id: str,
        limit: int | None = None,
        offset: int = 0,
        **kwargs: Any,
    ) -> list[SessionMessage]:
        """Return an agent's messages in conversation order, ``limit`` of them from ``offset``."""
        if not self.client.exists(agent_key(session_id, agent_id)):
            raise SessionException(f"Agent {agent_id} in session {session_id} does not exist")
        if limit == 0:
            return []
        start = max(offset, 0)
        stop = -1 if limit is None else start + limit - 1
        numbers = self.client.zrange(index_key(session_id, agent_id), start, stop)
        if not numbers:
            return []
        pipeline = self.client.pipeline(transaction=False)
        for number in numbers:
            pipeline.get(message_key(session_id, agent_id, int(number)))
        messages = []
        for number, raw in zip(numbers, pipeline.execute(), strict=True):
            if raw is None:
                raise SessionException(
                    f"Message {int(number)} of agent {agent_id} in session {session_id} is "
                    "missing (expired or deleted); start a new conversation"
                )
            messages.append(SessionMessage.from_dict(json.loads(raw)))
        return messages

    def _renew(self, session_id: str, agent_id: str) -> None:
        """Restart the 24 hour expiry of the session, the agent, its index and every message."""
        index = index_key(session_id, agent_id)
        numbers = self.client.zrange(index, 0, -1)
        pipeline = self.client.pipeline(transaction=False)
        for key in (session_key(session_id), agent_key(session_id, agent_id), index):
            pipeline.expire(key, self.ttl_seconds)
        for number in numbers:
            pipeline.expire(message_key(session_id, agent_id, int(number)), self.ttl_seconds)
        pipeline.execute()
