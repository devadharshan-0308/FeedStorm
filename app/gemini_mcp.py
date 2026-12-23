"""Bridge between Google Gemini and the FeedStorm MCP Server."""

import json
import os
import sys
from typing import Any, Dict, List

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

SYSTEM_INSTRUCTION = (
    "You are FeedStorm AI, a friendly energy advisor for everyday people in India. "
    "Always explain electricity in simple English using 'units (kWh)', 'kW', '₹' (Rupees), "
    "AC temperature (°C), fans, LED lights, and Solar vs Grid. "
    "Never use technical ML, software, or tariff-code jargon (no RMSE, R², SQLite, HistGBR, LT-IA, LT-V, HT-III, or code terms). "
    "Use the FeedStorm MCP tools to look up real numbers before answering, and keep replies concise and practical."
)


def ai_status() -> Dict[str, Any]:
    """Return whether GEMINI_API_KEY is configured and which model/MCP server are active."""
    return {
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "model": GEMINI_MODEL,
        "mcp_server": "app.mcp_server",
    }


def _extract_mcp_text(result: Any) -> str:
    """Extract plain text/JSON from an MCP CallToolResult."""
    parts: List[str] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts) if parts else json.dumps({"ok": True})


async def _fallback_mcp_answer(session: Any, question: str, building_id: str) -> Dict[str, Any]:
    """Answer directly via live MCP tools when GEMINI_API_KEY is not set."""
    q = question.lower()
    tools_used: List[str] = []

    if any(w in q for w in ("save", "bill", "solar", "ac", "reduce", "cut", "cost", "rupee", "₹")):
        tools_used.append("calculate_bill_savings")
        res = await session.call_tool(
            "calculate_bill_savings",
            {"building_id": building_id, "setpoint_delta_c": 1.5, "solar_offset_pct": 20.0},
        )
        data = json.loads(_extract_mcp_text(res))
        if "error" in data:
            return {"answer": data["error"], "mode": "mcp-fallback", "tools_used": tools_used}
        ans = (
            f"For **{building_id}**, raising your AC by **+1.5°C**, adding **20% Solar**, and turning off "
            f"empty-room AC/lights can save **{data['units_saved_kwh']:,.1f} units (kWh)** — about "
            f"**₹{data['cost_saved_inr']:,.0f}** ({data['pct_reduction']}% off the bill) and "
            f"**{data['co2_saved_kg']:,.1f} kg of CO₂**.\n\n"
            "*(Connected via FeedStorm MCP. Add `GEMINI_API_KEY` in `.env` for full Gemini Q&A.)*"
        )
        return {"answer": ans, "mode": "mcp-fallback", "tools_used": tools_used}

    if any(w in q for w in ("waste", "alert", "spike", "night", "why", "high", "anomaly", "problem")):
        tools_used.append("check_waste_alerts")
        res = await session.call_tool("check_waste_alerts", {"building_id": building_id, "limit": 3})
        data = json.loads(_extract_mcp_text(res))
        alerts = data.get("alerts", [])
        if not alerts:
            ans = f"No recent waste alerts were found for **{building_id}**."
        else:
            lines = [
                f"- **{a['timestamp'][-5:]}** ({a['people_inside']} people inside): used **{a['actual_units_kwh']} units** "
                f"vs expected **{a['expected_units_kwh']} units** — *{a['issue']}*. Tip: {a['what_to_do']}"
                for a in alerts
            ]
            ans = f"Top waste alerts for **{building_id}**:\n" + "\n".join(lines)
        ans += "\n\n*(Connected via FeedStorm MCP. Add `GEMINI_API_KEY` in `.env` for full Gemini Q&A.)*"
        return {"answer": ans, "mode": "mcp-fallback", "tools_used": tools_used}

    if any(w in q for w in ("tip", "rule", "how", "guide")):
        tools_used.append("get_saving_tips")
        res = await session.call_tool("get_saving_tips", {})
        tips = json.loads(_extract_mcp_text(res))
        if isinstance(tips, dict):
            tips = [tips]
        lines = [f"- **{t['rule']}**: {t['why']}" for t in tips]
        ans = "Here are FeedStorm's top power-saving rules:\n" + "\n".join(lines)
        ans += "\n\n*(Connected via FeedStorm MCP. Add `GEMINI_API_KEY` in `.env` for full Gemini Q&A.)*"
        return {"answer": ans, "mode": "mcp-fallback", "tools_used": tools_used}

    tools_used.append("get_building_summary")
    res = await session.call_tool("get_building_summary", {"building_id": building_id})
    data = json.loads(_extract_mcp_text(res))
    if "error" in data:
        return {"answer": data["error"], "mode": "mcp-fallback", "tools_used": tools_used}
    split = data["power_split_pct"]
    ans = (
        f"**{data['building_id']} ({data['name']})** — Health Score **{data['health_score_out_of_100']}/100**\n"
        f"- Total tracked: **{data['total_units_kwh']:,.1f} units (kWh)** (~**₹{data['total_bill_inr']:,.0f}** at ₹{data['tariff_inr_per_unit']}/unit)\n"
        f"- Power goes to: **AC {split['ac']}%**, **Plugs/PCs {split['plugs_and_pcs']}%**, **Lights {split['lights']}%**\n"
        f"- Waste alerts found: **{data['waste_alerts_found']}**\n\n"
        "*(Connected via FeedStorm MCP. Add `GEMINI_API_KEY` in `.env` for full Gemini Q&A.)*"
    )
    return {"answer": ans, "mode": "mcp-fallback", "tools_used": tools_used}


async def ask_feedstorm_ai(question: str, building_id: str = "B004") -> Dict[str, Any]:
    """Answer a user's energy question using Gemini + the FeedStorm MCP server."""
    from google import genai
    from google.genai import types
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env=os.environ.copy(),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key:
                return await _fallback_mcp_answer(session, question, building_id)

            mcp_tools = (await session.list_tools()).tools
            declarations = [
                types.FunctionDeclaration(
                    name=t.name,
                    description=t.description or "",
                    parameters_json_schema=getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {"type": "object", "properties": {}},
                )
                for t in mcp_tools
            ]
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[types.Tool(function_declarations=declarations)],
                temperature=0.3,
            )

            client = genai.Client(api_key=api_key)
            contents: List[Any] = [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=f"[Selected building: {building_id}] {question}")],
                )
            ]
            tools_used: List[str] = []

            try:
                for _ in range(4):
                    response = await client.aio.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=contents,
                        config=config,
                    )
                    fn_calls = getattr(response, "function_calls", None) or []
                    if not fn_calls:
                        return {
                            "answer": (response.text or "I checked your building data, please try rephrasing.").strip(),
                            "mode": "gemini+mcp",
                            "tools_used": tools_used,
                        }

                    contents.append(response.candidates[0].content)
                    tool_parts: List[types.Part] = []
                    for fc in fn_calls:
                        tools_used.append(fc.name)
                        mcp_res = await session.call_tool(fc.name, dict(fc.args or {}))
                        raw_text = _extract_mcp_text(mcp_res)
                        try:
                            parsed = json.loads(raw_text)
                            payload = parsed if isinstance(parsed, dict) else {"result": parsed}
                        except Exception:
                            payload = {"result": raw_text}
                        tool_parts.append(
                            types.Part.from_function_response(name=fc.name, response=payload)
                        )
                    contents.append(types.Content(role="user", parts=tool_parts))

                return {
                    "answer": "I gathered your building data—could you ask a more specific question?",
                    "mode": "gemini+mcp",
                    "tools_used": tools_used,
                }
            except Exception as exc:
                fallback = await _fallback_mcp_answer(session, question, building_id)
                fallback["note"] = f"Gemini fallback used ({type(exc).__name__})."
                return fallback
