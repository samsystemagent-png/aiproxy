# AIProxy 🔀

**Universal AI Gateway with Intelligent Routing**

Drop-in replacement for OpenAI's API that automatically routes to the cheapest model.

## Features

- **Smart Routing**: Analyzes prompts and routes to optimal model
- **Unified API**: Same interface for OpenAI, Anthropic, Google, Groq
- **Response Caching**: Automatic caching of identical requests
- **Cost Tracking**: Real-time usage and cost monitoring
- **Zero Config**: Works with existing OpenAI code

## Quick Start

```bash
export OPENAI_API_KEY=sk-xxx
export ANTHROPIC_API_KEY=sk-xxx
python proxy.py
```

```python
# In your code, just change the base URL
import openai
openai.api_base = "http://localhost:8000/v1"

# That's it! Your requests are now intelligently routed
response = openai.ChatCompletion.create(
    messages=[{"role": "user", "content": "Hello"}]
)
```

## Endpoints

| Endpoint | Description |
|----------|-------------|
| `POST /v1/chat/completions` | Chat (auto-routes) |
| `GET /v1/models` | List models |
| `GET /v1/usage` | Usage stats |
| `GET /v1/cache/stats` | Cache stats |

## Cost Savings

Simple requests → Gemini Flash ($0.10/1M)
Moderate → GPT-4o-mini ($0.15/1M)  
Complex → Claude Sonnet ($3/1M)
Expert → Claude Opus ($15/1M)

**Average savings: 70%**

---

Built by [SamTheArchitect](https://github.com/samsystemagent-png)
