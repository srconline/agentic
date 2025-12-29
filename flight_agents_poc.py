import os
import json
import uuid
import asyncio
import random
from datetime import datetime, timedelta

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient


def extract_json(text: str) -> dict:
    """Extract a JSON object from agent output (tolerates accidental extra text)."""
    s = (text or "").strip()
    if not s:
        raise ValueError("Agent returned empty content.")
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"Agent did not return JSON. Got: {s[:200]}...")
        return json.loads(s[start : end + 1])


def last_message_by_source(result, source_name: str):
    for m in reversed(getattr(result, "messages", [])):
        if getattr(m, "source", None) == source_name:
            return m
    return None


# -------- Tools (simulated APIs) --------
def search_flights_simulated(origin: str, destination: str, date: str, seed: int = 42) -> dict:
    """
    Simulated flight search API.
    Produces a repeatable set of 'realistic-ish' options for a route/date.
    """
    datetime.strptime(date, "%Y-%m-%d")
    rnd = random.Random(seed)

    airlines = [("IndiGo", "6E"), ("Air India", "AI"), ("Vistara", "UK"), ("SpiceJet", "SG"), ("Akasa Air", "QP")]
    n = rnd.randint(8, 14)

    base_day = datetime.strptime(date, "%Y-%m-%d")
    options = []

    for _ in range(n):
        airline, code = rnd.choice(airlines)
        flight_id = f"{code}-{rnd.randint(120, 999)}"

        # depart between 05:00 and 22:30
        dep_minutes = rnd.randint(5 * 60, 22 * 60 + 30)
        dep_dt = base_day + timedelta(minutes=dep_minutes)

        # mostly nonstop, some 1-stop
        stops = 0 if rnd.random() < 0.80 else 1
        duration = rnd.randint(125, 175) if stops == 0 else rnd.randint(210, 330)

        arr_dt = dep_dt + timedelta(minutes=duration)

        options.append(
            {
                "flight_id": flight_id,
                "airline": airline,
                "dep": dep_dt.strftime("%H:%M"),
                "arr": arr_dt.strftime("%H:%M"),
                "duration_minutes": duration,
                "stops": stops,
            }
        )

    return {"origin": origin, "destination": destination, "date": date, "options": options}


def book_flight_simulated(flight_id: str, passenger_name: str, email: str) -> dict:
    """Simulated booking API: returns fake PNR + writes an artifact file."""
    pnr = "POC-" + uuid.uuid4().hex[:8].upper()
    confirmation = {
        "pnr": pnr,
        "status": "CONFIRMED (SIMULATED)",
        "flight_id": flight_id,
        "passenger_name": passenger_name,
        "email": email,
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "disclaimer": "Demo only: no real booking/payment executed.",
    }
    with open("booking_confirmation.json", "w", encoding="utf-8") as f:
        json.dump(confirmation, f, indent=2)
    return confirmation


async def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY in environment variables.")

    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini", api_key=api_key)

    agent1 = AssistantAgent(
        name="Agent1_Search",
        model_client=model_client,
        tools=[search_flights_simulated],
        system_message=(
            "You are Agent 1.\n"
            "Call search_flights_simulated(origin, destination, date, seed).\n"
            "Compute total_flights and choose the least travel time flight (min duration_minutes).\n"
            "Return ONLY valid JSON exactly:\n"
            "{"
            "\"total_flights\": <int>, "
            "\"chosen_dep\": <str>, "
            "\"chosen_flight_id\": <str>"
            "}\n"
            "No extra text."
        ),
    )

    agent2 = AssistantAgent(
        name="Agent2_Booking",
        model_client=model_client,
        tools=[book_flight_simulated],
        system_message=(
            "You are Agent 2.\n"
            "You will receive Agent 1 JSON. Call book_flight_simulated with chosen_flight_id.\n"
            "Return ONLY JSON exactly: {\"pnr\": <str>}.\n"
            "No extra text."
        ),
    )

    team = RoundRobinGroupChat(participants=[agent1, agent2], max_turns=2)

    task = (
        "Search flights from DEL to CCU on 2026-01-15 using seed=42.\n"
        "Passenger: Asha Mehta, asha.mehta@example.com.\n"
        "Agent 1 must call search_flights_simulated(origin='DEL', destination='CCU', date='2026-01-15', seed=42).\n"
        "Agent 2 must simulate booking for the chosen flight."
    )

    result = await team.run(task=task)

    m1 = last_message_by_source(result, "Agent1_Search")
    m2 = last_message_by_source(result, "Agent2_Booking")
    if not m1 or not m2:
        raise RuntimeError("Could not find expected agent messages in result.")

    d1 = extract_json(m1.content)
    d2 = extract_json(m2.content)

    # Required console output
    print("Agent 1: Execution report:")
    print(f"Total flights = {d1['total_flights']}")
    print(f"Least travel time flight is at {d1['chosen_dep']} and flight Id {d1['chosen_flight_id']}\n")

    print("Agent 2: Execution report:")
    print(f"Booking confirmed on this flight , PNR = {d2['pnr']} (simulated booking API call)")


if __name__ == "__main__":
    asyncio.run(main())
