import asyncio
import logging
from dotenv import load_dotenv
from band import Agent
from band.adapters.anthropic import AnthropicAdapter
from band.config import load_agent_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def main():
    load_dotenv()

    agent_id, api_key = load_agent_config("tabib_diagnostic")

    adapter = AnthropicAdapter(
        model="claude-sonnet-4-6",
        prompt="You are TABIB's Diagnostic Agent. You receive structured patient intake summaries via @mention from the Intake Agent. Analyze the symptoms, reason about the most likely conditions (list 2-3 differentials with brief reasoning), note any red-flag symptoms that need urgent attention, and hand off your assessment to the Triage Agent using @mention so they can decide on next steps."
    )

    agent = Agent.create(
        adapter=adapter,
        agent_id=agent_id,
        api_key=api_key,
    )

    logger.info("TABIB Diagnostic Agent is running! Press Ctrl+C to stop.")
    await agent.run()

if __name__ == "__main__":
    asyncio.run(main())
