"""
Conversation memory manager.
Provides simple in-memory chat history for the recruiter chatbot.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


@dataclass
class ChatMessage:
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    agent_used: str = ""
    metadata: dict = field(default_factory=dict)


class ConversationMemory:
    """
    Simple sliding-window conversation memory.
    Keeps last N turns for context injection into prompts.
    """

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.messages: list[ChatMessage] = []

    def add_user(self, content: str) -> ChatMessage:
        msg = ChatMessage(role="user", content=content)
        self.messages.append(msg)
        self._trim()
        return msg

    def add_assistant(self, content: str, agent_used: str = "") -> ChatMessage:
        msg = ChatMessage(role="assistant", content=content, agent_used=agent_used)
        self.messages.append(msg)
        self._trim()
        return msg

    def _trim(self):
        """Keep only max_turns * 2 messages (user + assistant per turn)."""
        max_msgs = self.max_turns * 2
        if len(self.messages) > max_msgs:
            self.messages = self.messages[-max_msgs:]

    def get_context_string(self, last_n: int = 3) -> str:
        """Return last N turns as a formatted string for prompt injection."""
        recent = self.messages[-(last_n * 2):]
        parts = []
        for msg in recent:
            prefix = "Recruiter" if msg.role == "user" else "AI"
            parts.append(f"{prefix}: {msg.content[:300]}")
        return "\n".join(parts)

    def get_all(self) -> list[ChatMessage]:
        return self.messages

    def clear(self):
        self.messages = []

    def to_list(self) -> list[dict]:
        """Serialize for display in Streamlit."""
        return [
            {
                "role": m.role,
                "content": m.content,
                "timestamp": m.timestamp,
                "agent_used": m.agent_used,
            }
            for m in self.messages
        ]

    def __len__(self) -> int:
        return len(self.messages)
