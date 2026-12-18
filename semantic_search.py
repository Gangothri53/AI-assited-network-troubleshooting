import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================
# LOAD DATASET
# =========================================

DATASET_PATH = "data/network_cases.csv"

df = pd.read_csv(DATASET_PATH)

print(f"Loaded {len(df)} network cases.")


# =========================================
# LOAD SENTENCE TRANSFORMER
# =========================================

model = SentenceTransformer("all-MiniLM-L6-v2")


# =========================================
# CREATE TEXT FOR SEMANTIC SEARCH
# =========================================

df["search_text"] = (
    df["Problem"].fillna("").astype(str) + " " +
    df["Symptoms"].fillna("").astype(str) + " " +
    df["Command_Output"].fillna("").astype(str)
)


# =========================================
# CREATE EMBEDDINGS
# =========================================

case_embeddings = model.encode(
    df["search_text"].tolist(),
    convert_to_numpy=True
)


# =========================================
# FIND SIMILAR CASES
# =========================================

def find_similar_cases(
    problem,
    symptoms,
    command_output,
    top_k=3
):

    user_text = (
        str(problem) + " " +
        str(symptoms) + " " +
        str(command_output)
    )

    user_embedding = model.encode(
        [user_text],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        user_embedding,
        case_embeddings
    )[0]

    # Get indexes of highest similarity
    top_indices = similarities.argsort()[-top_k:][::-1]

    results = df.iloc[top_indices].copy()

    results["similarity"] = similarities[top_indices]

    return results


# =========================================
# TEST
# =========================================

# =========================================
# TEST
# =========================================

if __name__ == "__main__":

    results = find_similar_cases(
        problem="PC cannot access the internet",
        symptoms="PC has no internet connection",
        command_output="IPv4 Address: 169.254.15.20"
    )

    print("\nNumber of results:", len(results))
    print("\nResult indexes:", results.index.tolist())
    print("\nResult columns:", results.columns.tolist())

    print("\nFULL RESULTS:")
    print(results.to_string(index=False))