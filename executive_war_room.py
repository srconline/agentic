import os
import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient


async def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY in environment.")

    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini",
        api_key=api_key,
    )

    ops_director = AssistantAgent(
        name="Ops_Director",
        model_client=model_client,
        system_message=(
            "You are the Operations Director. Focus on supply chain continuity, logistics, "
            "and inventory. Propose concrete mitigation steps (e.g., alternate suppliers, air freight)."
        ),
    )

    finance_analyst = AssistantAgent(
        name="Financial_Analyst",
        model_client=model_client,
        system_message=(
            "You are the CFO. Focus on cost control, margin impact, cash impact, and investor risk. "
            "Critique Ops plans on cost/ROI and propose budget guardrails."
        ),
    )

    comms_officer = AssistantAgent(
        name="Comms_Officer",
        model_client=model_client,
        system_message=(
            "You are the VP of Communications. Draft stakeholder communications based on the agreed plan. "
            "Be transparent, calm, and avoid causing panic."
        ),
    )

    crisis_alert = """
URGENT MEMO FROM PROCUREMENT:
Our primary chip supplier in Taiwan has halted production for 2 weeks due to a localized power grid failure.
We have only 3 days of inventory left for our flagship product 'Alpha-X'.
Pending orders worth $5M are at risk of cancellation if we delay.
""".strip()

    print(f"--- INCOMING CRISIS ---\n{crisis_alert}\n-----------------------\n")

    team = RoundRobinGroupChat(
        participants=[ops_director, finance_analyst, comms_officer],
        max_turns=6,
    )

    task = (
        "Run an executive war-room and produce a coordinated response:\n"
        "1) Ops: mitigation plan (top 3 actions + timeline)\n"
        "2) Finance: rough cost/margin impact and decision recommendation\n"
        "3) Comms: customer-facing statement\n"
        "End with a single 'FINAL SUMMARY' section.\n\n"
        f"Crisis:\n{crisis_alert}"
    )

    # Non-streaming: wait for completion
    result = await team.run(task=task)

    # Print the conversation (safe across minor API differences)
    msgs = getattr(result, "messages", None)
    if msgs:
        for m in msgs:
            source = getattr(m, "source", getattr(m, "name", "unknown"))
            content = getattr(m, "content", str(m))
            print(f"\n[{source}]\n{content}")
    else:
        # Fallback
        print(result)


if __name__ == "__main__":
    asyncio.run(main())
