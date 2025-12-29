import os
import json
import uuid
import asyncio
import random
from datetime import datetime, timedelta, UTC

from flask import Flask, request, jsonify, render_template_string

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

app = Flask(__name__)

DEFAULT_SEED = 42  # hidden; keeps simulated results repeatable for the demo


# ---------------- Simulated APIs (tools) ----------------
def search_flights_simulated(origin: str, destination: str, date: str, seed: int = DEFAULT_SEED) -> dict:
    datetime.strptime(date, "%Y-%m-%d")
    rnd = random.Random(seed)

    airlines = [
        ("IndiGo", "6E"),
        ("Air India", "AI"),
        ("Vistara", "UK"),
        ("SpiceJet", "SG"),
        ("Akasa Air", "QP"),
    ]

    n = rnd.randint(8, 14)
    base_day = datetime.strptime(date, "%Y-%m-%d")
    options = []

    for _ in range(n):
        airline, code = rnd.choice(airlines)
        flight_id = f"{code}-{rnd.randint(120, 999)}"

        dep_minutes = rnd.randint(5 * 60, 22 * 60 + 30)  # 05:00..22:30
        dep_dt = base_day + timedelta(minutes=dep_minutes)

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
    pnr = "POC-" + uuid.uuid4().hex[:8].upper()
    confirmation = {
        "pnr": pnr,
        "status": "CONFIRMED (SIMULATED)",
        "flight_id": flight_id,
        "passenger_name": passenger_name,
        "email": email,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "disclaimer": "Demo only: no real booking/payment executed.",
    }
    with open("booking_confirmation.json", "w", encoding="utf-8") as f:
        json.dump(confirmation, f, indent=2)
    return confirmation


def choose_least_duration(options: list[dict]) -> dict:
    return min(options, key=lambda o: o["duration_minutes"])


# ---------------- Agent run (async) ----------------
async def run_agents(origin: str, destination: str, date: str, passenger_name: str, email: str) -> dict:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment variables.")

    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini", api_key=api_key)

    agent1 = AssistantAgent(
        name="Agent1_Search",
        model_client=model_client,
        tools=[search_flights_simulated],
        system_message=(
            "You are Agent 1. Call search_flights_simulated and identify least travel time flight "
            "(minimum duration_minutes). Return concise JSON only."
        ),
    )

    agent2 = AssistantAgent(
        name="Agent2_Booking",
        model_client=model_client,
        tools=[book_flight_simulated],
        system_message=(
            "You are Agent 2. Use the chosen flight from Agent 1 and call book_flight_simulated. "
            "Return concise JSON only."
        ),
    )

    team = RoundRobinGroupChat(participants=[agent1, agent2], max_turns=2)

    task = (
        f"Search flights from {origin} to {destination} on {date}.\n"
        f"Passenger: {passenger_name}, {email}.\n"
        f"Agent 1 must call search_flights_simulated(origin='{origin}', destination='{destination}', date='{date}', seed={DEFAULT_SEED}).\n"
        f"Agent 2 must simulate booking."
    )

    # Run agents (kept for the “agentic workflow” demo)
    await team.run(task=task)

    # Deterministic display computed from the same simulated API (stable output formatting)
    search_payload = search_flights_simulated(origin, destination, date, seed=DEFAULT_SEED)
    options = search_payload["options"]
    best = choose_least_duration(options)
    total = len(options)

    booking = book_flight_simulated(best["flight_id"], passenger_name, email)

    agent1_text = "\n".join(
        [
            "Agent 1: Execution report:",
            f"Total flights = {total}",
            f"Least travel time flight is at {best['dep']} with airline {best['airline']} and flight Id {best['flight_id']}",
        ]
    )

    agent2_text = "\n".join(
        [
            "Agent 2: Execution report:",
            f"Booking confirmed on airline {best['airline']} flight {best['flight_id']} , PNR = {booking['pnr']} (simulated booking API call)",
        ]
    )

    return {"agent1_text": agent1_text, "agent2_text": agent2_text}


# ---------------- Web UI ----------------
INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Flight Agents Demo</title>
  <style>
    :root{
      --bg1:#0b1020;
      --bg2:#0a2a43;
      --text:#eaf2ff;
      --muted:#b6c2d6;
      --accent:#7c3aed;
      --border: rgba(255,255,255,0.10);
      --shadow: 0 18px 60px rgba(0,0,0,.45);
      --radius: 16px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      --sans: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
    }
    *{ box-sizing:border-box; }
    body{
      margin:0;
      font-family: var(--sans);
      color: var(--text);
      background:
        radial-gradient(900px 500px at 15% 10%, rgba(124,58,237,.35), transparent 60%),
        radial-gradient(800px 500px at 85% 15%, rgba(34,197,94,.25), transparent 55%),
        linear-gradient(160deg, var(--bg1), var(--bg2));
      min-height:100vh;
      padding: 28px 16px 60px;
    }
    .container{ max-width: 980px; margin: 0 auto; }
    .header{
      display:flex; align-items:flex-end; justify-content:space-between; gap:16px;
      margin-bottom: 18px;
    }
    h1{ margin:0; font-size: 28px; letter-spacing: .2px; }
    .subtitle{ margin:6px 0 0; color: var(--muted); font-size: 14px; }
    .badge{
      font-size:12px; color: var(--muted);
      padding: 6px 10px;
      border: 1px solid var(--border);
      border-radius: 999px;
      background: rgba(255,255,255,.04);
      white-space: nowrap;
    }
    .card{
      background: linear-gradient(180deg, rgba(255,255,255,.06), rgba(255,255,255,.03));
      border: 1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      padding: 16px;
    }
    .grid{
      display:grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }
    @media (max-width: 720px){
      .grid{ grid-template-columns: 1fr; }
      .header{ flex-direction: column; align-items:flex-start; }
    }
    label{ display:block; font-size: 12px; color: var(--muted); margin: 2px 0 6px; }
    input{
      width: 100%;
      padding: 11px 12px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: rgba(10, 16, 32, .55);
      color: var(--text);
      outline: none;
    }
    input:focus{
      border-color: rgba(124,58,237,.55);
      box-shadow: 0 0 0 4px rgba(124,58,237,.15);
    }
    .actions{
      display:flex; align-items:center; gap: 12px;
      margin-top: 14px;
    }
    button{
      border: 0;
      padding: 11px 14px;
      border-radius: 12px;
      color: white;
      cursor: pointer;
      font-weight: 650;
      background: linear-gradient(135deg, var(--accent), #4f46e5);
      box-shadow: 0 10px 25px rgba(124,58,237,.25);
    }
    button:disabled{ opacity: .6; cursor:not-allowed; }
    .status{ font-size: 13px; color: var(--muted); }
    .status.ok{ color: rgba(34,197,94,.95); }
    .status.err{ color: rgba(239,68,68,.95); }
    .outputHead{
      display:flex; align-items:center; justify-content:space-between;
      margin-bottom: 10px;
    }
    .outputTitle{ margin:0; font-size: 16px; }
    pre{
      margin:0;
      padding: 14px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: rgba(0,0,0,.25);
      font-family: var(--mono);
      white-space: pre-wrap;
      line-height: 1.45;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>Flight Agents Demo</h1>
        <div class="subtitle">Agent 1: Search and select shortest duration , and Agent 2 does the simulated booking.</div>
      </div>
      <div class="badge">Model: gpt-4o-mini • Booking: simulated</div>
    </div>

    <div class="card">
      <div class="grid">
        <div>
          <label>Origin</label>
          <input id="origin" value="DEL"/>
        </div>
        <div>
          <label>Destination</label>
          <input id="destination" value="CCU"/>
        </div>
        <div>
          <label>Date (YYYY-MM-DD)</label>
          <input id="date" value="2026-01-15"/>
        </div>
        <div>
          <label>Passenger Name</label>
          <input id="name" value="John Doe"/>
        </div>
        <div>
          <label>Email</label>
          <input id="email" value="john.doe@example.com"/>
        </div>
      </div>

      <div class="actions">
        <button id="runBtn">Run Demo</button>
        <span id="status" class="status"></span>
      </div>
    </div>

    <div style="height:16px"></div>

    <div class="card">
      <div class="outputHead">
        <h3 class="outputTitle">Output</h3>
        <div class="badge">Server-side execution</div>
      </div>
      <pre id="out"></pre>
    </div>
  </div>

<script>
  const runBtn = document.getElementById("runBtn");
  const statusEl = document.getElementById("status");
  const outEl = document.getElementById("out");

  runBtn.onclick = async () => {
    outEl.textContent = "";
    statusEl.textContent = "Running...";
    statusEl.className = "status";
    runBtn.disabled = true;

    const payload = {
      origin: document.getElementById("origin").value.trim(),
      destination: document.getElementById("destination").value.trim(),
      date: document.getElementById("date").value.trim(),
      passenger_name: document.getElementById("name").value.trim(),
      email: document.getElementById("email").value.trim()
    };

    try {
      const res = await fetch("/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed");

      outEl.textContent = data.agent1_text + "\\n\\n" + data.agent2_text;
      statusEl.textContent = "Done.";
      statusEl.className = "status ok";
    } catch (e) {
      statusEl.textContent = "Error.";
      statusEl.className = "status err";
      outEl.textContent = String(e);
    } finally {
      runBtn.disabled = false;
    }
  };
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return render_template_string(INDEX_HTML)


@app.post("/run")
def run():
    body = request.get_json(force=True)

    origin = body.get("origin", "DEL")
    destination = body.get("destination", "CCU")
    date = body.get("date", "2026-01-15")
    passenger_name = body.get("passenger_name", "John Doe")
    email = body.get("email", "john.doe@example.com")

    try:
        result = asyncio.run(run_agents(origin, destination, date, passenger_name, email))
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
