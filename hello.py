
from src.rag.vector_store import VectorStore


hr_store = VectorStore("test_hr_agent")

procurement_store = VectorStore(
    "test_procurement_agent"
)


def test_retrieval(store, question, top_k=3):

    print(f"\nQuestion: {question}")

    results = store.search_documents(
        question,
        top_k=top_k
    )

    for result in results:

        print("\nSource:", result["source"])
        print("Page:", result["page"])
        print("Row:", result["row"])
        print("Distance:", round(result["distance"], 4))
        print("Text:", result["text"])


test_retrieval(
    hr_store,
    "How many days of annual leave do employees get?"
)

test_retrieval(
    procurement_store,
    "What is the price of an oil filter?"
)

test_retrieval(
    procurement_store,
    "How many days of annual leave do employees get?"
)
