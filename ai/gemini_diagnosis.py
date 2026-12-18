import os
import json
from google import genai


# =========================================
# GEMINI CLIENT
# =========================================

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)


# =========================================
# GEMINI DIAGNOSIS
# =========================================

def diagnose_network(
    problem,
    symptoms,
    command_output,
    rule_findings,
    similar_cases
):
    """
    Sends the current network case, Python rule findings,
    and similar historical cases to Gemini.

    Root cause and Fix from the historical cases are
    intentionally NOT sent to Gemini.
    """

    # -----------------------------------------
    # Build reference cases
    # -----------------------------------------

    reference_text = ""

    for _, case in similar_cases.iterrows():

        reference_text += f"""
Case ID: {case['Case_ID']}
Category: {case['Category']}
Problem: {case['Problem']}
Symptoms: {case['Symptoms']}
Command Output: {case['Command_Output']}
OSI Layer: {case['OSI_Layer']}
Severity: {case['Severity']}
---
"""

    # -----------------------------------------
    # Build Python findings
    # -----------------------------------------

    if rule_findings:

        findings_text = "\n".join(
            f"- {finding}"
            for finding in rule_findings
        )

    else:

        findings_text = "No specific rule-based finding."


    # -----------------------------------------
    # Gemini Prompt
    # -----------------------------------------

    prompt = f"""
You are NetSageAI, an AI-assisted network
troubleshooting system.

Your job is to diagnose the CURRENT network case.

IMPORTANT:
- Do not blindly copy a similar historical case.
- Use the CURRENT case as the primary evidence.
- Similar cases are only supporting context.
- Do not assume a root cause without evidence.
- If evidence is insufficient, give a lower confidence.
- Recommend a next command ONLY when additional
  evidence is actually needed.
- If no additional command is needed, return
  "Not Required".

=========================================
CURRENT NETWORK CASE
=========================================

Problem:
{problem}

Symptoms:
{symptoms if symptoms else "Not provided"}

Command Output:
{command_output if command_output else "Not provided"}

=========================================
PYTHON RULE FINDINGS
=========================================

{findings_text}

=========================================
SIMILAR HISTORICAL CASES
=========================================

{reference_text}

IMPORTANT:
The historical cases above do NOT contain their
Root Cause or Fix intentionally.

You must independently determine the diagnosis.

=========================================
RETURN JSON ONLY
=========================================

Return exactly this structure:

{{
    "root_cause": "",
    "confidence": 0,
    "evidence": "",
    "fix": "",
    "osi_layer": "",
    "next_command": ""
}}

Rules:
- confidence must be a number from 0 to 100.
- evidence must explain why you reached the diagnosis.
- fix must describe the recommended corrective action.
- osi_layer should identify the relevant OSI layer.
- next_command should be a useful diagnostic command
  only when more evidence is required.
- Otherwise use "Not Required".
- Do not add markdown.
- Do not add explanations outside the JSON.
"""

    # -----------------------------------------
    # Call Gemini
    # -----------------------------------------

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )

    # -----------------------------------------
    # Parse JSON
    # -----------------------------------------

    text = response.text.strip()

    # Remove accidental markdown fences
    if text.startswith("```json"):
        text = text[7:]

    if text.startswith("```"):
        text = text[3:]

    if text.endswith("```"):
        text = text[:-3]

    text = text.strip()

    try:

        diagnosis = json.loads(text)

    except json.JSONDecodeError:

        raise ValueError(
            "Gemini did not return valid JSON.\n\n"
            f"Gemini response:\n{text}"
        )

    return diagnosis