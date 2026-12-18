from backend.diagnosis_pipeline import diagnose_case


problem = "PC cannot access the internet"

symptoms = "PC has no internet connection"

command_output = """
ipconfig

IPv4 Address: 169.254.15.20
Subnet Mask: 255.255.0.0
Default Gateway:
"""


result = diagnose_case(
    problem=problem,
    symptoms=symptoms,
    command_output=command_output
)


print("\n========================================")
print("PYTHON RULE FINDINGS")
print("========================================")

for finding in result["rule_findings"]:
    print("-", finding)


print("\n========================================")
print("SIMILAR CASES")
print("========================================")

print(
    result["similar_cases"][
        [
            "Case_ID",
            "Category",
            "Problem",
            "Symptoms",
            "Command_Output",
            "OSI_Layer",
            "Severity",
            "similarity"
        ]
    ].to_string(index=False)
)


print("\n========================================")
print("AI DIAGNOSIS")
print("========================================")

diagnosis = result["diagnosis"]

print("Root Cause:", diagnosis["root_cause"])
print("Confidence:", diagnosis["confidence"])
print("Evidence:", diagnosis["evidence"])
print("Fix:", diagnosis["fix"])
print("OSI Layer:", diagnosis["osi_layer"])
print("Next Command:", diagnosis["next_command"])