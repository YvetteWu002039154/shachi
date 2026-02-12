from typing import Set, List, Literal
import pydantic
from shachi import Message, Observation

Engagement = Literal["like", "reply", "both"]

class PostMessage(Message):
    content_id: int
    text: str  # max 140 chars
    likes: int
    topic: str
    subtopic: str
    timestamp: int  # round number

class EngagementMessage(Message):
    content_id: int
    engaged_user_id: int
    engagement_type: str  # "like" or "reply"
    timestamp: int  # round number
    replay_text: str | None = None  # only for replies

class PostResponse(pydantic.BaseModel):
    engagement_type: Engagement  # "like", "reply", or "both"
    reply_text: str | None = None  # only if engagement_type is "reply" or "both"

class PostObservation(Observation[PostMessage | EngagementMessage]):
    def format_as_prompt_text(self) -> str:
        lines = [
            "You can choose to reply, like, or both to the following post.",
            f"Post by User {self.messages[0].src_agent_id}: \"{self.messages[0].text}\"",
            f"Topic: {self.messages[0].topic} | Subtopic: {self.messages[0].subtopic}",
            f"Likes: {self.messages[0].likes} | Timestamp: {self.messages[0].timestamp}",
        ]
        for msg in self.messages[1:]:
            if isinstance(msg, EngagementMessage):
                if msg.engagement_type == "like":
                    lines.append(f"User {msg.engaged_user_id} liked the post at timestamp {msg.timestamp}.")
                elif msg.engagement_type == "reply":
                    lines.append(f"User {msg.engaged_user_id} replied to the post at timestamp {msg.timestamp}: \"{msg.replay_text}\"")
        return "\n".join(lines)