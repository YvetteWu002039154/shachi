import litellm
from shachi import Agent, Observation

from collections import deque
from shachi import BaseMemory

class SlidingWindowMemory(BaseMemory):
    def __init__(self, k: int = 20):
        self.k = k
        self.buf = deque(maxlen=k)

    def add_record(self, messages: list[dict[str, str]]):
        self.buf.extend(messages)

    def retrieve(self, query: str | None = None) -> str:
        # minimal: ignore query, just return joined texts
        return "\n".join(m["content"] for m in self.buf if "content" in m)

    def clear(self):
        self.buf.clear()

class MemoryAgent_using_StructuredOutput(Agent):
    def __init__(self, model: str = "openai/gpt-4o-mini", temperature: float = 1.4):
        self.model = model
        self.temperature = temperature
        self.memory : SlidingWindowMemory = SlidingWindowMemory(k=20)

    async def step(self, observation: Observation):
        messages = [{"role": "user", "content": observation.format_as_prompt_text()}]
        completion = await litellm.acompletion(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            response_format=observation.response_type,  # << Pydantic model
        )
        json_text = completion.choices[0].message.content
        self.memory.add_record([{"role": "assistant", "content": f"In step {len(self.memory.buf)}: you played{json_text}"}])
        return observation.response_type.model_validate_json(json_text)

def gen_persona_des(persona):
    """
    Describe persona in second person: "You are..."
    """
    # Start with basic demographics
    s = f"You are, as a social-network user, a {persona['age']}y {persona['race/ethnicity']} {persona['gender']} from {persona['native_country']}, "

    # Add work schedule and marital status
    s += f"{persona['work_schedule']}, {persona['marital_status'].lower()}, "
    
    # Add education and occupation context
    s += f"{persona['education']}, {persona['occupation']}, "
    
    # Add interests in a natural way
    s += f"interests:{persona['interests']}. "
    
    # Add close friends in a natural way
    s += f"You are close-friend with Users:{persona['close_friends']}. "
    
    return s
    
class NoMemoryAgent_using_StructuredOutput(Agent):
    def __init__(self, model: str = "openai/gpt-4o-mini", temperature: float = 1.4, persona: dict[str:str] = None):
        self.model = model
        self.temperature = temperature
        self.persona = gen_persona_des(persona)

    async def step(self, observation: Observation):
        messages = [{"role": "user", "content": self.persona }]
        messages.append({"role": "user", "content": observation.format_as_prompt_text()})
        
        completion = await litellm.acompletion(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            response_format=observation.response_type,  # << Pydantic model
        )
        json_text = completion.choices[0].message.content
        return observation.response_type.model_validate_json(json_text)