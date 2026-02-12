from shachi.agent.sociopol import MemoryAgent_using_StructuredOutput
from shachi.env.sociopol.environment import SociopolEnvironment

import logging
import asyncio
logging.basicConfig(
    filename='sociopol_simulation.log',
    filemode='w',  # Overwrite each run; use 'a' to append
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s'
)

N_EPISODES = 2

async def run():
    agents = [
        MemoryAgent_using_StructuredOutput(model="openai/gpt-4o-mini"),
        MemoryAgent_using_StructuredOutput(model="openai/gpt-4o-mini"),
        MemoryAgent_using_StructuredOutput(model="openai/gpt-4o-mini"),
    ]
    env = SociopolEnvironment(num_agents=len(agents))
    total_likes = {i: 0 for i in range(len(agents))}

    for episode in range(N_EPISODES):
        logging.info(f"Episode {episode+1}/{N_EPISODES}")
        observations = await env.reset()
        step_num = 0
        while not env.done():
            logging.info(f"  Step {step_num}")
            # Agent actions
            for i, obs in observations.items():
                logging.info(f"    Agent {i} observation: {obs.format_as_prompt_text()}")
            futures = {i: agents[i].step(obs) for i, obs in observations.items()}
            responses = dict(zip(futures.keys(), await asyncio.gather(*futures.values())))
            logging.info(f"    Actions taken: {responses}")
            observations = await env.step(responses)
            step_num += 1

        result = env.get_result()
        logging.info(f"  Highest liked post: {result}")
        if result:
            total_likes[result["content_id"]] = result["likes"]

    logging.info(f"Total likes per post: {total_likes}")

if __name__ == "__main__":
    asyncio.run(run())