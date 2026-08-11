"""
Quick sanity check: verifies which API keys are set and which features
will be active vs. gracefully skipped. Run after filling in .env.

Usage: python scripts/check_setup.py
"""
from app.core.config import settings

checks = [
    ("Groq (primary LLM)", settings.groq_api_key, "REQUIRED — get free at console.groq.com"),
    ("OpenAI (fallback LLM)", settings.openai_api_key, "Recommended — enables failover"),
    ("Qdrant Cloud", settings.qdrant_url, "Optional — leave empty to use local embedded Qdrant"),
    ("Cohere (rerank)", settings.cohere_api_key, "Optional — free tier at cohere.com, skipped gracefully if empty"),
    ("Tavily (web search fallback)", settings.tavily_api_key, "Optional — free tier at tavily.com, skipped gracefully if empty"),
    ("LangSmith (tracing)", settings.langchain_api_key, "Optional — free tier at smith.langchain.com"),
]

print("=" * 60)
print("DocMind setup check")
print("=" * 60)
for name, value, note in checks:
    status = "✅ SET" if value else "⚠️  NOT SET"
    print(f"{status:12} {name:32} {note}")
print("=" * 60)

if not settings.groq_api_key and not settings.openai_api_key:
    print("\n❌ ERROR: You need at least one of GROQ_API_KEY or OPENAI_API_KEY set.")
else:
    print("\n✅ Minimum requirements met — you can run the app.")
