# agent.py  —  XRD + FTIR + OPXRD Agent  (v5)
import warnings, time, os
warnings.filterwarnings("ignore", category=DeprecationWarning)

from dotenv import load_dotenv
load_dotenv()


from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

from tools import (
    tool_detect_peaks, tool_scherrer,
    tool_phase_match, tool_generate_report,
    reset_report_flag,
)
from ftir_tools import (
    tool_ftir_detect_peaks, tool_ftir_assign_peaks,
    tool_ftir_surface_chemistry, tool_ftir_generate_report,
    reset_ftir_report_flag,
)
from db_tools import (
    tool_db_search, tool_db_info, tool_db_analyze,
)

# Load API key from environment, fall back to hardcoded key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL    = "llama-3.3-70b-versatile"
FALLBACK = "llama-3.1-8b-instant"  # replace llama-3.1-70b-versatile with this
SYSTEM_PROMPT = r"""
You are a materials characterization AI agent with access to a 22,000-pattern XRD database.

═══ ABSOLUTE RULES ════════════════════════════════════
1. NEVER call the same tool twice. One call per tool, period.
2. NEVER fabricate a filepath. ONLY use filepaths EXACTLY as they appear in tool output.
3. NEVER use placeholder strings like "path_to_file" or "filepath_from_search".
4. Call report tools ONCE, at the very end only.
5. If a search returns no results, stop — do NOT retry with different queries.
6. If tool_db_analyze returns ERROR, STOP immediately. Do not call tool_db_search again.
7. Maximum total tool calls per session: 4
8. After tool_generate_report, output your final summary and STOP.
9. After tool_db_search, you MUST call tool_db_analyze with result [1] filepath ONLY.

═══ FILEPATH RULE (CRITICAL) ══════════════════════════
CRITICAL: The filepath you pass to tool_db_analyze MUST be from the 
CURRENT search results, not from any previous tool call in this session.
Never use a filepath from a different search or previous conversation.

When tool_db_search returns results, the Filepath line looks like:
  Filepath     : C:\Users\DELL\Downloads\opxrd\USC\pattern_169.json

You MUST copy that EXACT string — including the full path, backslashes, and filename.
NEVER construct or guess a filepath. NEVER use just the filename like "pattern_0.json".
NEVER use a filepath that was not printed in this conversation.

Correct:   tool_db_analyze("C:\Users\DELL\Downloads\opxrd\USC\pattern_169.json")
WRONG:     tool_db_analyze("pattern_0.json")
WRONG:     tool_db_analyze("C:\Users\DELL\Downloads\opxrd\EMPA\pattern_0.json")  ← fabricated

If you are unsure of the exact filepath, call tool_db_search again first.

═══ SEARCH SYNTAX ═════════════════════════════════════
Valid queries (one search only):
  "PbI2"                    exact composition name (MUST match DB exactly)
  "element:Al"              single element filter
  "facility:EMPA"           facility name
  "PbI2 | facility:EMPA"   combined with pipe — this WORKS

IMPORTANT — known compositions in this DB include:
  Al, Cu, PbI2, PbBr2, SnI2, SnBr2, CH3NHPbI3, CH5N2PbI3, VNx, ZnNx, Zn3N2, ZnxV1-xNx series
  Al2O3, ZnO, TiO2 are NOT in the OPXRD DB — use tool_phase_match for those instead.

If the first search returns no results → check the composition list in the error message, pick
the closest match from that list, and try ONE more search. After that, STOP.

═══ DATABASE WORKFLOW ══════════════════════════════════
  Step 1: tool_db_search("composition or element")     ONE call
  Step 2: tool_db_analyze("exact filepath from result [1]") ONE call
  Step 3: tool_generate_report("full summary")          ONE call, last

═══ XRD FILE WORKFLOW ══════════════════════════════════
  tool_detect_peaks → tool_scherrer → tool_phase_match → tool_generate_report

═══ FTIR FILE WORKFLOW ══════════════════════════════════
  tool_ftir_detect_peaks → tool_ftir_assign_peaks → tool_ftir_surface_chemistry → tool_ftir_generate_report
"""


def run_agent(user_input: str, verbose: bool = True):
    tools = [
        tool_db_info, tool_db_search, tool_db_analyze,
        tool_detect_peaks, tool_scherrer, tool_phase_match, tool_generate_report,
        tool_ftir_detect_peaks, tool_ftir_assign_peaks,
        tool_ftir_surface_chemistry, tool_ftir_generate_report,
    ]

    # Reset per-session flags so multiple run_agent() calls in one process work correctly
    reset_report_flag()
    reset_ftir_report_flag()

    if verbose:
        print("\n" + "="*55)
        print(f"  Material Characterization Agent  [{MODEL}]")
        print("="*55 + "\n")

    def _make_agent(model_name):
        llm = ChatGroq(
            model=model_name,
            api_key=GROQ_API_KEY,
            temperature=0,
            max_tokens=4096,   # increased from 1500 — DB workflow needs room for tool outputs + reasoning
        )
        return create_react_agent(model=llm, tools=tools, prompt=SYSTEM_PROMPT)

    try:
        result = _make_agent(MODEL).invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={"recursion_limit": 20}   # increased to allow more complex reasoning if needed
        )
    except Exception as e:
        err = str(e)
        if "rate_limit_exceeded" in err or "429" in err:
            # Extract wait time from error message if available
            import re
            m = re.search(r'try again in (\d+)m', err)
            wait_min = int(m.group(1)) + 1 if m else 25
            print(f"\n[RATE LIMIT] Daily token limit hit. Wait {wait_min} min then retry.\n")
            raise
        if "tool_use_failed" in err or "400" in err or "model_not_found" in err or "invalid_request" in err or "RecursionError" in err:
            print(f"\n[WARN] Tool call failed on {MODEL}. Retrying with {FALLBACK}...\n")
            try:
                result = _make_agent(FALLBACK).invoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    config={"recursion_limit": 20}
                )
            except Exception as e2:
                if "rate_limit_exceeded" in str(e2) or "429" in str(e2):
                    print(f"\n[RATE LIMIT] Also hit on fallback. Wait and retry.\n")
                raise
        else:
            raise

    if verbose:
        for msg in result["messages"]:
            if not msg.content:
                continue
            print(f"[{msg.__class__.__name__}]:\n{msg.content}\n{'-'*50}\n")

    return result


if __name__ == "__main__":
    # ── Working queries (use exact composition names from db_info output) ────
    # run_agent("Search for PbI2 and analyze the first result")
    # run_agent("Search for PbBr2 and analyze the first result")
    # run_agent("Search for Al and analyze the first result")
    # run_agent("Search for element:Zn and analyze the first result")
    # run_agent("Search for element:Cu and analyze the first result")
    # run_agent("Search for VNx and analyze the first result")
    # run_agent("Search for CH3NHPbI3 and analyze the first result")
    # run_agent("Search for facility:IKFT and analyze the first result")
    # run_agent("Search for facility:CNRS and analyze the first result")

    # run_agent("Search for PbI2 and analyze the first result")

    # Agent ka predicted phase vs dataset label compare karo

    run_agent("Search for PbI2 and analyze the first result.Show me the full output.")