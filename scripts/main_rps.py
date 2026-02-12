from shachi.agent.rps_game_agent import MemoryAgent_using_StructuredOutput
from shachi.env.rps_game.environment import RPSEnvironment
import asyncio

N_EPISODES = 10

async def run():
    agents = [
        MemoryAgent_using_StructuredOutput(model="openai/gpt-4o-mini"),
        MemoryAgent_using_StructuredOutput(model="openai/gpt-4o"),
        MemoryAgent_using_StructuredOutput(model="openai/gpt-4o"),
    ]
    env = RPSEnvironment(len(agents))
    total = {i: 0.0 for i in range(len(agents))}

    for episode in range(N_EPISODES):
        print(f"Episode {episode+1}/{N_EPISODES}")
        observations = await env.reset()
        step_num = 0
        while not env.done():
            print(f"  Step {step_num}")
            # Agent actions
            for i, obs in observations.items():
                print(f"    Agent {i} action: {obs.format_as_prompt_text()}")
            futures = {i: agents[i].step(obs) for i, obs in observations.items()}
            responses = dict(zip(futures.keys(), await asyncio.gather(*futures.values())))
            print(f"    Actions taken: {responses}")
            # Alive status
            print(f"    Alive status: {env.alive}")
            observations = await env.step(responses)
            for i, obs in observations.items():
                if obs.reward is not None:
                    total[i] += obs.reward
            step_num += 1

    print("Total rewards:", total)

if __name__ == "__main__":
    asyncio.run(run())