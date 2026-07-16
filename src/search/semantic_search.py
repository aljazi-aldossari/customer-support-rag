import pandas as pd  # Used to read the cleaned dataset
import numpy as np  # Used to load the saved embeddings array
from sentence_transformers import SentenceTransformer  # Used to embed the user's query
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
    # Create an in-memory Qdrant client
    # ---------------------------------------------------------
    client = QdrantClient(":memory:")

    # ---------------------------------------------------------
    # Create a collection configured for cosine distance
    # ---------------------------------------------------------
    collection_name = "customer_support_tickets"
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_dimension,
            distance=Distance.COSINE,
        ),
    )

    # ---------------------------------------------------------
    # Build the points that will be stored in Qdrant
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
    # Store all ticket vectors in the Qdrant collection
    # ---------------------------------------------------------
    client.upsert(
        collection_name=collection_name,
        points=points,
    )

    # ---------------------------------------------------------
    # Load the same embedding model used for the ticket issues
    # ---------------------------------------------------------
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # ---------------------------------------------------------
    # Ask the user to enter a support issue
    # ---------------------------------------------------------
    user_query = input("Enter a support issue to search for: ").strip()

    if not user_query:
        print("Error: The search query cannot be empty.")
        return

    # ---------------------------------------------------------
    # Convert the user's query into an embedding vector
    # ---------------------------------------------------------
    query_embedding = model.encode(user_query).tolist()

    # ---------------------------------------------------------
    # Search Qdrant for the top 3 most similar tickets
    # ---------------------------------------------------------
    search_response = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=3,
    )

    search_results = search_response.points

    # ---------------------------------------------------------
    # Print the matching tickets and their similarity scores
    # ---------------------------------------------------------
    print("\nTop 3 most similar tickets:\n")

    for result in search_results:
        payload = result.payload or {}

        print(f"ticket_id: {payload.get('ticket_id')}")
        print(f"customer_name: {payload.get('customer_name')}")
        print(f"issue: {payload.get('issue')}")
        print(f"priority: {payload.get('priority')}")
        print(f"status: {payload.get('status')}")
        print(f"similarity score: {result.score:.4f}")
        print("-" * 40)


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------
if __name__ == "__main__":
    main()