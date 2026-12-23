# Grand Horizon Hotel Voice Agent

## Voice Agent

A real-time voice-based receptionist agent for **Grand Horizon Hotel**. Guests speak to an AI assistant over a live audio stream and receive answers from the hotel knowledge-base PDF using RAG with **LiveKit Agents**, **LangChain + Groq**, **Docling**, and **Qdrant**.

---

## Getting Started

### Prerequisites

- Python `>= 3.12`
- [LiveKit Cloud](https://livekit.io/) credentials (URL, API Key, API Secret)
- [Groq](https://console.groq.com/keys) API Key

### Installation

```bash
# Install dependencies
uv sync  # or: pip install -e .

# Configure environment
cp .env.example .env
# Edit .env with your LiveKit and Groq credentials

# Activate virtual env
source .venv/bin/activate

# Ingest PDF documents into vector DB
python ingest.py

# Start the voice agent
python -m voice_agent.main console
```


---

## Example Prompts

| Try saying… | What happens |
|---|---|
| *"What rooms do you offer?"* | Searches the hotel knowledge base via RAG |
| *"What dining options are available?"* | Returns dining information from the PDF |
| *"I need help from the front desk"* | Recommends contacting the front desk |

---
Copyright©️ Codebasics Inc. All rights reserved.
