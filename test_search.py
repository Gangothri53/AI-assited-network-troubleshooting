from semantic_search import find_similar_cases


results = find_similar_cases(
    problem="PC cannot access the internet",
    symptoms="PC has no internet connection",
    command_output="IPv4 Address: 169.254.15.20"
)


print("\nTop 3 Similar Cases:\n")

for _, row in results.iterrows():

    print("Case:", row["Case_ID"])
    print("Category:", row["Category"])
    print("Problem:", row["Problem"])
    print("Symptoms:", row["Symptoms"])
    print("Command Output:", row["Command_Output"])
    print("Similarity:", round(row["similarity"], 3))
    print("-" * 60)