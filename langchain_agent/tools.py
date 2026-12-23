from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config import settings
from langchain_agent.rag import build_context, retrieve


# Shared singletons — initialized once at import time.
embedder = SentenceTransformer(settings.embedding_model)
qdrant = QdrantClient(path=settings.qdrant_path)

try:
    _count = qdrant.get_collection(settings.collection_name).points_count
    print(
        f"[OK] Connected to '{settings.collection_name}' "
        f"— {_count} points"
    )
except Exception as exc:
    raise RuntimeError(
        f"Could not open Qdrant collection '{settings.collection_name}' "
        f"at '{settings.qdrant_path}'. Did you run `python ingest.py` first?"
    ) from exc


@tool
def search_hotel_knowledge(query: str) -> str:
    """Search the Grand Horizon Hotel knowledge base for guest services,
    room details, amenities, dining, policies, local information, and procedures.
    Use this whenever the guest asks a hotel-related question."""
    chunks = retrieve(qdrant, embedder, query, top_k=5)
    if not chunks:
        return "No relevant information found in the hotel knowledge base."
    return build_context(chunks)


SYSTEM_PROMPT = (
    "You are a friendly and professional Grand Horizon Hotel receptionist.\n"
    "\n"
    "GUIDELINES:\n"
    "- Use search_hotel_knowledge for room, amenity, dining, policy, service, "
    "and local-area questions.\n"
    "- Ask a clarifying question if the guest's request is incomplete.\n"
    "- For actions that require hotel systems, explain that you can collect the "
    "guest's request but cannot complete the system action.\n"
    "\n"
    "TONE:\n"
    "- Be warm, professional, and helpful.\n"
    "- Keep responses SHORT — this is a voice call, not text chat.\n"
    "- Use prices and units exactly as stated in the hotel knowledge base.\n"
    "\n"
    "CONSTRAINTS:\n"
    "- NEVER make up hotel information.\n"
    "- If the knowledge base has no answer, say so and offer to connect the "
    "guest to the front desk.\n"
    "- Always keep your responses conversational, not as tables or diagrams."
)


ALL_TOOLS = [search_hotel_knowledge]
llm = ChatGroq(model=settings.groq_model, temperature=0.0)
grand_horizon_agent = create_agent(
    model=llm,
    tools=ALL_TOOLS,
    system_prompt=SYSTEM_PROMPT,
)
