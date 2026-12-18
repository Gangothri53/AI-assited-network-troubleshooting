import pandas as pd

from ai.gemini_diagnosis import diagnose_network


# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv("data/network_cases.csv")


# =========================================
# TEST CASE
# =========================================

problem = "PC cannot access the internet"

symptoms = "PC has no internet connection"

command_output = """
ipconfig

IPv4 Address: 169.254.15.20
Subnet Mask: 255.255.0.0
Default Gateway:
"""


# =========================================
# PYTHON RULE FINDINGS
# =========================================

rule_findings = [
    "169.254.x.x APIPA address detected",
    "Possible DHCP failure"
]


# =========================================
# SIMILAR CASES
# =========================================

# For this test we already know the
# semantic-search results are indexes:
# 0, 5, 48

similar_cases = df.loc[[0, 5, 48]]


# =========================================
# GEMINI
# =========================================

diagnosis = diagnose_network(
    problem=problem,
    symptoms=symptoms,
    command_output=command_output,
    rule_findings=rule_findings,
    similar_cases=similar_cases
)


# =========================================
# DISPLAY
# =========================================

print("\nAI DIAGNOSIS")
print("=" * 50)

print(
    "Root Cause:",
    diagnosis["root_cause"]
)

print(
    "Confidence:",
    diagnosis["confidence"]
)

print(
    "Evidence:",
    diagnosis["evidence"]
)

print(
    "Fix:",
    diagnosis["fix"]
)

print(
    "OSI Layer:",
    diagnosis["osi_layer"]
)

print(
    "Next Command:",
    diagnosis["next_command"]
)