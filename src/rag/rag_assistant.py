import pandas as pd  # Used to read the cleaned dataset
import numpy as np  # Used to load the saved embeddings array
from sentence_transformers import SentenceTransformer  # Used to embed the user's question
from qdrant_client import QdrantClient  # Qdrant client for vector storage and search
from qdrant_client.models import Distance, VectorParams, PointStruct  # Qdrant data models


def main():
    # ---------------------------------------------------------
    # Load the cleaned customer support tickets dataset
    # ---------------------------------------------------------
    data_path = "data/processed/customer_support_tickets_clean.csv"
    df = pd.read_csv(data_path)

    # ---------------------------------------------------------
    # Load the previously generated issue embeddings
    # ---------------------------------------------------------
    embeddings_path = "data/embeddings/issue_embeddings.npy"
    embeddings = np.load(embeddings_path)

    # ---------------------------------------------------------
    # Determine the vector dimension from the embeddings array
    # ---------------------------------------------------------
    vector_dimension = embeddings.shape[1]

    # ---------------------------------------------------------
    # Create an in-memory Qdrant client (no external server, no API key)
    # ---------------------------------------------------------
    client = QdrantClient(":memory:")

    # ---------------------------------------------------------
    # Create a collection configured for cosine distance
    # ---------------------------------------------------------
    collection_name = "customer_support_tickets"
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_dimension, distance=Distance.COSINE),
    )

    # ---------------------------------------------------------
    # Build a list of points, each containing:
    # - a unique id
    # - the embedding vector
    # - a payload with the ticket's metadata fields
    # ---------------------------------------------------------
    points = []
    for i, row in df.iterrows():
        point = PointStruct(
            id=i,
            vector=embeddings[i].tolist(),
            payload={
                "ticket_id": row["ticket_id"],
                "customer_name": row["customer_name"],
                "issue": row["issue"],
                "priority": row["priority"],
                "status": row["status"],
            },
        )
        points.append(point)

    # ---------------------------------------------------------
    # Upload (upsert) all points into the Qdrant collection
    # ---------------------------------------------------------
    client.upsert(collection_name=collection_name, points=points)

    # ---------------------------------------------------------
    # Load the sentence embedding model used to embed the user question
    # (no API key or paid service required, runs fully locally)
    # ---------------------------------------------------------
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # ---------------------------------------------------------
    # Ask the user to enter a customer support question
    # ---------------------------------------------------------
    user_question = input("Enter a customer support question: ")

    # ---------------------------------------------------------
    # Convert the user's question into an embedding vector
    # ---------------------------------------------------------
    query_embedding = model.encode(user_question).tolist()

    # ---------------------------------------------------------
    # Retrieve the top 3 most similar tickets using query_points
    # (the newer Qdrant API method, replacing client.search)
    # ---------------------------------------------------------
    search_result = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=3,
    )
    retrieved_points = search_result.points

    # ---------------------------------------------------------
    # Use the single most similar ticket to ground the generated answer
    # ---------------------------------------------------------
    top_match = retrieved_points[0].payload

    # ---------------------------------------------------------
    # Build a simple grounded answer from the top match's fields
    # No language model is used, the "answer" is derived directly
    # from the retrieved historical ticket's metadata
    # ---------------------------------------------------------
    suggested_category = top_match["issue"]
    suggested_priority = top_match["priority"]

    # Map the retrieved ticket's status to a recommended next action
    status_to_action = {
        "Open": "Escalate the ticket to an agent for initial review.",
        "In Progress": "Continue monitoring, as similar issues are actively being worked on.",
        "Resolved": "Apply the same resolution steps used for the similar resolved ticket.",
        "Closed": "Reference the closed ticket's resolution as a self-service answer.",
    }
    suggested_action = status_to_action.get(
        top_match["status"], "Review the ticket manually to determine next steps."
    )

    # ---------------------------------------------------------
    # Print the grounded answer
    # ---------------------------------------------------------
    print("\n--- Grounded Answer ---")
    print("This response is based on similar historical tickets, not a live agent.")
    print(f"Suggested issue category: {suggested_category}")
    print(f"Suggested priority: {suggested_priority}")
    print(f"Suggested action: {suggested_action}")

    # ---------------------------------------------------------
    # Print the Sources section listing all 3 retrieved tickets
    # ---------------------------------------------------------
    print("\n--- Sources ---")
    for point in retrieved_points:
        payload = point.payload
        print(f"ticket_id: {payload['ticket_id']} | issue: {payload['issue']}")


# ---------------------------------------------------------
# Entry point: run main() only when this script is executed directly
# ---------------------------------------------------------
if __name__ == "__main__":
    main()