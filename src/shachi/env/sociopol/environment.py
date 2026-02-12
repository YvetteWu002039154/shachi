from shachi import Environment
from .observation import PostObservation, PostMessage, EngagementMessage, PostResponse
import random

class SociopolEnvironment(Environment):
    def __init__(self, num_agents: int):
        self._n = num_agents
        self.t = 0
        self.max_rounds = 15
        self.posts: list[PostMessage] = []
        self.engagements: list[EngagementMessage] = []

    def num_agents(self) -> int:
        return self._n

    def done(self) -> bool:
        return self.t >= self.max_rounds

    async def reset(self):
        self.t = 0
        self.posts = [
            PostMessage(
                content_id=i,
                text=f"Initial post {i}",
                likes=0,
                topic="general",
                subtopic="intro",
                timestamp=0,
                time=0,  # required by Message
                src_agent_id=i,  # author
                dst_agent_id=-1,  # broadcast/public
            )
            for i in range(self._n)
        ]
        self.engagements = []
        return self._obs()

    def _obs(self):
        # Each agent observes all posts and engagements so far
        obs = {}
        for i in range(self._n):
            messages = self.posts + self.engagements
            obs[i] = PostObservation(
                agent_id=i,
                messages=messages,
                reward=None,
                response_type=PostResponse,
            )
        return obs

    async def step(self, responses):
        self.t += 1
        # Each agent can reply, like, or both to a post (for simplicity, always the first post)
        for aid, resp in responses.items():
            if not isinstance(resp, PostResponse):
                continue
            # Like
            if resp.engagement_type in ("like", "both"):
                self.posts[0].likes += 1
                self.engagements.append(
                    EngagementMessage(
                        content_id=self.posts[0].content_id,
                        engaged_user_id=aid,
                        engagement_type="like",
                        timestamp=self.t,
                        replay_text=None,
                        time=self.t,  # required by Message
                        src_agent_id=aid,  # the agent taking the action
                        dst_agent_id=self.posts[0].src_agent_id,  # the post author
                    )
                )
            # Reply
            if resp.engagement_type in ("reply", "both") and resp.reply_text:
                self.engagements.append(
                    EngagementMessage(
                        content_id=self.posts[0].content_id,
                        engaged_user_id=aid,
                        engagement_type="reply",
                        timestamp=self.t,
                        replay_text=resp.reply_text,
                        time=self.t,  # required by Message
                        src_agent_id=aid,  # the agent taking the action
                        dst_agent_id=self.posts[0].src_agent_id,  # the post author
                    )
                )
        return self._obs()

    def get_result(self):
        # Return the post with the highest likes
        if not self.posts:
            return None
        best_post = max(self.posts, key=lambda p: p.likes)
        return {
            "content_id": best_post.content_id,
            "text": best_post.text,
            "likes": best_post.likes,
            "topic": best_post.topic,
            "subtopic": best_post.subtopic,
            "timestamp": best_post.timestamp,
        }