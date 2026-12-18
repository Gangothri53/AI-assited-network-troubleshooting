import os
import json
import re
from google import genai


# =========================================================
# GEMINI CONFIGURATION
# =========================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is not configured."
    )

client = genai.Client(
    api_key=GEMINI_API_KEY
)


# =========================================================
# PYTHON RULE CHECKER
# =========================================================

def run_rule_checker(problem):
    """
    Analyze ONLY the user's actual problem.

    Reference cases are NOT used here because they are
    historical evidence and should not create false findings.
    """

    text = str(problem).lower()

    findings = []

    # -----------------------------------------------------
    # DHCP / APIPA
    # -----------------------------------------------------

    if re.search(r"169\.254\.\d+\.\d+", text) or "apipa" in text:

        findings.append({
            "type": "DHCP",
            "message": (
                "169.254.x.x APIPA address detected, "
                "indicating possible DHCP failure."
            ),
            "strength": 35
        })

    # -----------------------------------------------------
    # DNS
    # -----------------------------------------------------

    if (
        "dns request timed out" in text
        or "dns timeout" in text
        or "nslookup" in text
        or "dns failure" in text
        or "dns not working" in text
    ):

        findings.append({
            "type": "DNS",
            "message": (
                "DNS-related failure evidence detected."
            ),
            "strength": 30
        })

    # -----------------------------------------------------
    # DEFAULT GATEWAY
    # -----------------------------------------------------

    if (
        "default gateway" in text
        and (
            "missing" in text
            or "none" in text
            or "blank" in text
            or "not configured" in text
        )
    ):

        findings.append({
            "type": "GATEWAY",
            "message": (
                "Default gateway appears to be missing."
            ),
            "strength": 30
        })

    # -----------------------------------------------------
    # PING FAILURE
    # -----------------------------------------------------

    if (
        "request timed out" in text
        or "destination host unreachable" in text
        or "ping fails" in text
        or "ping failed" in text
    ):

        findings.append({
            "type": "PING",
            "message": (
                "Ping connectivity failure detected."
            ),
            "strength": 20
        })

    # -----------------------------------------------------
    # PACKET LOSS
    # -----------------------------------------------------

    if re.search(
        r"\d+\s*%\s*(packet\s*)?loss",
        text
    ):

        findings.append({
            "type": "PACKET_LOSS",
            "message": (
                "Packet loss detected."
            ),
            "strength": 20
        })

    # -----------------------------------------------------
    # OSPF
    # -----------------------------------------------------

    if (
        "ospf" in text
        and (
            "neighbor" in text
            or "adjacency" in text
        )
    ):

        findings.append({
            "type": "OSPF",
            "message": (
                "OSPF neighbor or adjacency "
                "information detected."
            ),
            "strength": 30
        })

    # -----------------------------------------------------
    # VLAN / TRUNK
    # -----------------------------------------------------

    if (
        "vlan" in text
        and (
            "cannot communicate" in text
            or "ping fails" in text
            or "not working" in text
        )
    ):

        findings.append({
            "type": "VLAN",
            "message": (
                "Possible VLAN connectivity problem detected."
            ),
            "strength": 25
        })

    # -----------------------------------------------------
    # TRUNK
    # -----------------------------------------------------

    if (
        "trunk" in text
        and (
            "down" in text
            or "not working" in text
            or "not trunking" in text
            or "not-trunking" in text
        )
    ):

        findings.append({
            "type": "TRUNK",
            "message": (
                "Possible switch trunking problem detected."
            ),
            "strength": 30
        })

    return findings


# =========================================================
# PYTHON CONFIDENCE CALCULATOR
# =========================================================

def calculate_confidence(
    problem,
    reference_evidence,
    findings
):
    """
    Calculate confidence deterministically using Python.

    Gemini NEVER calculates or modifies this value.
    """

    text = str(problem).lower().strip()

    score = 0

    # -----------------------------------------------------
    # RULE FINDINGS
    # -----------------------------------------------------

    if findings:

        strongest = max(
            finding["strength"]
            for finding in findings
        )

        score += strongest

        # Multiple independent findings increase confidence
        if len(findings) >= 2:
            score += 15

    # -----------------------------------------------------
    # COMMAND EVIDENCE IN USER INPUT
    # -----------------------------------------------------

    command_indicators = [
        "ipconfig",
        "ipconfig /all",
        "ipconfig /renew",
        "nslookup",
        "ping ",
        "show ip ospf",
        "show ip ospf neighbor",
        "show interfaces trunk",
        "show vlan",
        "tracert",
        "traceroute",
        "route print"
    ]

    if any(
        command in text
        for command in command_indicators
    ):

        score += 20

    # -----------------------------------------------------
    # SPECIFIC NETWORKING EVIDENCE
    # -----------------------------------------------------

    specific_symptoms = [
        "169.254.",
        "apipa",
        "dns request timed out",
        "dns timeout",
        "destination host unreachable",
        "request timed out",
        "packet loss",
        "missing default gateway",
        "default gateway is missing",
        "ospf neighbor",
        "ospf adjacency",
        "vlan",
        "trunk"
    ]

    symptom_matches = sum(
        1
        for symptom in specific_symptoms
        if symptom in text
    )

    if symptom_matches >= 3:
        score += 20

    elif symptom_matches == 2:
        score += 15

    elif symptom_matches == 1:
        score += 10

    # -----------------------------------------------------
    # REFERENCE EVIDENCE
    # -----------------------------------------------------

    if reference_evidence and reference_evidence.strip():

        score += 10

    # -----------------------------------------------------
    # GENERIC PROBLEM
    # -----------------------------------------------------

    generic_problems = [
        "internet is not working",
        "internet not working",
        "no internet",
        "network is not working",
        "network not working",
        "network problem",
        "connection problem",
        "wifi not working",
        "wifi problem"
    ]

    if text in generic_problems and not findings:

        score -= 20

    # -----------------------------------------------------
    # VERY LITTLE INFORMATION
    # -----------------------------------------------------

    if len(text.split()) <= 3 and not findings:

        score -= 10

    # -----------------------------------------------------
    # NO DIRECT EVIDENCE
    # -----------------------------------------------------

    if not findings:

        # Reference evidence alone should not produce
        # high confidence.
        score = min(score, 45)

    # -----------------------------------------------------
    # LIMIT
    # -----------------------------------------------------

    score = max(
        0,
        min(score, 100)
    )

    return score


# =========================================================
# BUILD RULE EVIDENCE
# =========================================================

def build_rule_evidence(findings):

    if not findings:

        return (
            "No direct Python rule-checker findings "
            "were detected in the user's problem."
        )

    return "\n".join(
        f"- {finding['message']}"
        for finding in findings
    )


# =========================================================
# CLEAN GEMINI RESPONSE
# =========================================================

def clean_gemini_response(text):

    if not text:

        raise ValueError(
            "Gemini returned an empty response."
        )

    text = text.strip()

    # Remove Markdown JSON fences
    text = re.sub(
        r"^```json\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"^```\s*",
        "",
        text
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    return text.strip()


# =========================================================
# PARSE GEMINI JSON
# =========================================================

def parse_gemini_json(text):

    text = clean_gemini_response(text)

    try:

        return json.loads(text)

    except json.JSONDecodeError:

        # Try extracting JSON object
        match = re.search(
            r"\{.*\}",
            text,
            re.DOTALL
        )

        if not match:

            raise ValueError(
                "Gemini returned invalid JSON."
            )

        try:

            return json.loads(
                match.group(0)
            )

        except json.JSONDecodeError:

            raise ValueError(
                "Unable to parse Gemini JSON response."
            )


# =========================================================
# ENSURE RESULT STRUCTURE
# =========================================================

def ensure_result_fields(
    result,
    confidence
):

    if not isinstance(result, dict):

        result = {}

    # -----------------------------------------------------
    # ROOT CAUSE
    # -----------------------------------------------------

    result.setdefault(
        "root_cause",
        "Not determined"
    )

    # -----------------------------------------------------
    # EVIDENCE
    # -----------------------------------------------------

    result.setdefault(
        "evidence",
        "Insufficient evidence."
    )

    # -----------------------------------------------------
    # FIX
    # -----------------------------------------------------

    result.setdefault(
        "fix",
        "Further investigation required."
    )

    # -----------------------------------------------------
    # OSI
    # -----------------------------------------------------

    result.setdefault(
        "osi_layer",
        "Unknown"
    )

    # -----------------------------------------------------
    # NEXT COMMAND
    # -----------------------------------------------------

    result.setdefault(
        "next_command",
        "Not Required"
    )

    # -----------------------------------------------------
    # CONFIDENCE
    # -----------------------------------------------------

    # VERY IMPORTANT:
    # Python owns the confidence value.
    result["confidence"] = confidence

    return result


# =========================================================
# COMPLETE DIAGNOSIS PIPELINE
# =========================================================

def diagnose_case(
    problem,
    reference_evidence
):
    """
    Main NetSageAI diagnosis function.

    Flow:

    User Problem
          ↓
    Python Rule Checker
          ↓
    Python Confidence
          ↓
    Historical Evidence
          ↓
    Gemini Diagnosis
          ↓
    Python adds confidence
          ↓
    Final JSON/dict
    """

    # -----------------------------------------------------
    # VALIDATE INPUT
    # -----------------------------------------------------

    if not problem or not str(problem).strip():

        raise ValueError(
            "Network problem cannot be empty."
        )

    problem = str(problem).strip()

    reference_evidence = str(
        reference_evidence or ""
    )

    # -----------------------------------------------------
    # PYTHON RULE CHECKER
    # -----------------------------------------------------

    rule_findings = run_rule_checker(
        problem
    )

    # -----------------------------------------------------
    # PYTHON CONFIDENCE
    # -----------------------------------------------------

    confidence = calculate_confidence(
        problem,
        reference_evidence,
        rule_findings
    )

    # -----------------------------------------------------
    # RULE EVIDENCE
    # -----------------------------------------------------

    rule_evidence = build_rule_evidence(
        rule_findings
    )

    # -----------------------------------------------------
    # GEMINI PROMPT
    # -----------------------------------------------------

    prompt = f"""
You are NetSageAI, an AI-assisted network
troubleshooting system.

Diagnose the user's network problem using ONLY
the information supplied below.

USER PROBLEM:
{problem}

PYTHON RULE-CHECKER FINDINGS:
{rule_evidence}

HISTORICAL REFERENCE EVIDENCE:
{reference_evidence}

IMPORTANT RULES:

1. The user's actual problem is the primary input.

2. Historical reference cases are ONLY supporting
   evidence.

3. Do NOT blindly copy a historical diagnosis.

4. Do NOT invent command output.

5. Do NOT claim that a command was executed.

6. If there is insufficient information, clearly say
   that the root cause cannot yet be confirmed.

7. When evidence is insufficient, recommend an
   appropriate diagnostic command.

8. Python has already calculated the confidence.
   DO NOT calculate confidence.

9. DO NOT return a confidence field.

10. Focus on:
   - root cause
   - evidence
   - recommended fix
   - OSI layer
   - next diagnostic command

11. Return ONLY valid JSON.

12. Do NOT use Markdown.

Return exactly:

{{
    "root_cause": "Most likely root cause or Insufficient evidence",
    "evidence": "Evidence supporting the diagnosis",
    "fix": "Recommended fix or Further investigation required",
    "osi_layer": "Relevant OSI layer or Unknown",
    "next_command": "Recommended diagnostic command or Not Required"
}}
"""

    # -----------------------------------------------------
    # CALL GEMINI
    # -----------------------------------------------------

    try:

        response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt
        )

    except Exception as e:

        error_text = str(e)

        # -------------------------------------------------
        # GEMINI QUOTA ERROR
        # -------------------------------------------------

        if (
            "429" in error_text
            or "RESOURCE_EXHAUSTED" in error_text
            or "quota" in error_text.lower()
        ):

            raise RuntimeError(
                "Gemini API quota has been exhausted. "
                "Please wait for the quota to reset or "
                "use an API key/project with available quota."
            )

        # -------------------------------------------------
        # OTHER GEMINI ERROR
        # -------------------------------------------------

        raise RuntimeError(
            f"Gemini API error: {error_text}"
        )

    # -----------------------------------------------------
    # VALIDATE RESPONSE
    # -----------------------------------------------------

    if not response:

        raise ValueError(
            "Gemini did not return a response."
        )

    if not hasattr(response, "text"):

        raise ValueError(
            "Gemini response does not contain text."
        )

    response_text = response.text.strip()

    if not response_text:

        raise ValueError(
            "Gemini returned an empty response."
        )

    # -----------------------------------------------------
    # PARSE JSON
    # -----------------------------------------------------

    result = parse_gemini_json(
        response_text
    )

    # -----------------------------------------------------
    # ADD PYTHON CONFIDENCE
    # -----------------------------------------------------

    result = ensure_result_fields(
        result,
        confidence
    )

    # -----------------------------------------------------
    # RETURN FINAL RESULT
    # -----------------------------------------------------

    return result