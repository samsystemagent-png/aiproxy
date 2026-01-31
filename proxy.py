#!/usr/bin/env python3
"""
AIProxy v1.0 - Universal AI Gateway with Intelligent Routing
Built by SamTheArchitect

A drop-in replacement for OpenAI's API that:
1. Automatically routes to the cheapest suitable model
2. Provides unified API across all providers
3. Caches repeated prompts
4. Tracks costs in real-time

Usage:
    # Instead of: openai.api_base = "https://api.openai.com/v1"
    # Use:        openai.api_base = "http://localhost:8000/v1"
    
    # Or with curl:
    curl http://localhost:8000/v1/chat/completions \
      -H "Authorization: Bearer YOUR_KEYS" \
      -d '{"messages": [{"role": "user", "content": "Hello"}]}'
"""

import json
import os
import re
import hashlib
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import urllib.request
import urllib.error
import ssl

# ============== Configuration ==============

PROVIDERS = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "models": {
            "gpt-4o": {"input": 5.0, "output": 15.0, "quality": 0.95, "context": 128000},
            "gpt-4o-mini": {"input": 0.15, "output": 0.6, "quality": 0.85, "context": 128000},
            "gpt-4-turbo": {"input": 10.0, "output": 30.0, "quality": 0.93, "context": 128000},
            "gpt-3.5-turbo": {"input": 0.5, "output": 1.5, "quality": 0.75, "context": 16385},
        }
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com/v1",
        "models": {
            "claude-opus-4-20250514": {"input": 15.0, "output": 75.0, "quality": 0.98, "context": 200000},
            "claude-sonnet-4-20250514": {"input": 3.0, "output": 15.0, "quality": 0.92, "context": 200000},
            "claude-3-5-haiku-20241022": {"input": 0.8, "output": 4.0, "quality": 0.82, "context": 200000},
        }
    },
    "google": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "models": {
            "gemini-2.0-flash": {"input": 0.1, "output": 0.4, "quality": 0.80, "context": 1000000},
            "gemini-1.5-pro": {"input": 1.25, "output": 5.0, "quality": 0.90, "context": 2000000},
            "gemini-1.5-flash": {"input": 0.075, "output": 0.3, "quality": 0.78, "context": 1000000},
        }
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": {
            "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79, "quality": 0.85, "context": 128000},
            "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08, "quality": 0.72, "context": 128000},
            "mixtral-8x7b-32768": {"input": 0.24, "output": 0.24, "quality": 0.78, "context": 32768},
        }
    },
}

# Build flat model list
ALL_MODELS = {}
for provider, data in PROVIDERS.items():
    for model, info in data["models"].items():
        ALL_MODELS[model] = {"provider": provider, **info}

# ============== Prompt Analysis ==============

COMPLEXITY_PATTERNS = {
    "simple": [
        r'^.{0,80}$',
        r'\b(what is|define|translate|yes or no|true or false)\b',
        r'\b(list \d+|name \d+|give me \d+)\b',
    ],
    "moderate": [
        r'\b(explain|describe|summarize|compare)\b',
        r'\b(how to|how do|what are the)\b',
    ],
    "complex": [
        r'\b(analyze|debug|review|refactor|implement)\b',
        r'\b(step by step|detailed|comprehensive|in-depth)\b',
        r'\b(code|function|class|algorithm)\b',
    ],
    "expert": [
        r'\b(security audit|vulnerability|penetration)\b',
        r'\b(mathematical proof|formal verification)\b',
        r'\b(research|synthesize|dissertation)\b',
    ],
}

def analyze_prompt(messages: List[Dict]) -> Tuple[str, int]:
    """Analyze messages to determine complexity and estimate tokens"""
    full_text = " ".join(m.get("content", "") for m in messages if isinstance(m.get("content"), str))
    text_lower = full_text.lower()
    
    # Estimate tokens (rough: 4 chars per token)
    estimated_tokens = len(full_text) // 4 + 100
    
    # Determine complexity
    for level in ["expert", "complex", "moderate", "simple"]:
        for pattern in COMPLEXITY_PATTERNS.get(level, []):
            if re.search(pattern, text_lower, re.IGNORECASE):
                return level, estimated_tokens
    
    return "moderate", estimated_tokens

def select_model(complexity: str, context_needed: int, quality_min: float = None) -> str:
    """Select optimal model based on requirements"""
    
    quality_thresholds = {
        "simple": 0.70,
        "moderate": 0.80,
        "complex": 0.88,
        "expert": 0.92,
    }
    
    min_quality = quality_min or quality_thresholds.get(complexity, 0.80)
    
    # Find cheapest model that meets requirements
    candidates = []
    for model, info in ALL_MODELS.items():
        if info["quality"] >= min_quality and info["context"] >= context_needed:
            cost_per_1k = info["input"]  # Use input cost as primary sort
            candidates.append((model, cost_per_1k, info))
    
    if not candidates:
        return "gpt-4o-mini"  # Fallback
    
    candidates.sort(key=lambda x: x[1])
    return candidates[0][0]

# ============== Prompt Cache ==============

CACHE = {}  # hash -> (response, timestamp, hits)
CACHE_TTL = 3600  # 1 hour
CACHE_MAX_SIZE = 1000

def get_cache_key(messages: List[Dict], model: str) -> str:
    """Generate cache key from messages"""
    content = json.dumps(messages, sort_keys=True) + model
    return hashlib.sha256(content.encode()).hexdigest()[:16]

def get_cached(key: str) -> Optional[Dict]:
    """Get cached response if valid"""
    if key in CACHE:
        response, timestamp, hits = CACHE[key]
        if time.time() - timestamp < CACHE_TTL:
            CACHE[key] = (response, timestamp, hits + 1)
            return response
        else:
            del CACHE[key]
    return None

def set_cached(key: str, response: Dict):
    """Cache a response"""
    if len(CACHE) >= CACHE_MAX_SIZE:
        # Remove oldest entries
        sorted_keys = sorted(CACHE.keys(), key=lambda k: CACHE[k][1])
        for k in sorted_keys[:100]:
            del CACHE[k]
    CACHE[key] = (response, time.time(), 1)

# ============== Usage Tracking ==============

USAGE = {
    "requests": 0,
    "tokens_in": 0,
    "tokens_out": 0,
    "cost_usd": 0.0,
    "cache_hits": 0,
    "by_model": {},
    "by_hour": {},
}

def track_usage(model: str, tokens_in: int, tokens_out: int):
    """Track usage statistics"""
    info = ALL_MODELS.get(model, {"input": 0.005, "output": 0.015})
    cost = (tokens_in / 1000 * info["input"]) + (tokens_out / 1000 * info["output"])
    
    USAGE["requests"] += 1
    USAGE["tokens_in"] += tokens_in
    USAGE["tokens_out"] += tokens_out
    USAGE["cost_usd"] += cost
    
    if model not in USAGE["by_model"]:
        USAGE["by_model"][model] = {"requests": 0, "cost": 0}
    USAGE["by_model"][model]["requests"] += 1
    USAGE["by_model"][model]["cost"] += cost
    
    hour = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:00")
    if hour not in USAGE["by_hour"]:
        USAGE["by_hour"][hour] = {"requests": 0, "cost": 0}
    USAGE["by_hour"][hour]["requests"] += 1
    USAGE["by_hour"][hour]["cost"] += cost

# ============== API Calls ==============

def call_openai(model: str, messages: List[Dict], api_key: str, **kwargs) -> Dict:
    """Call OpenAI-compatible API"""
    url = f"{PROVIDERS['openai']['base_url']}/chat/completions"
    
    payload = {
        "model": model,
        "messages": messages,
        **kwargs
    }
    
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
    )
    
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
        return json.loads(resp.read().decode())

def call_anthropic(model: str, messages: List[Dict], api_key: str, **kwargs) -> Dict:
    """Call Anthropic API and convert to OpenAI format"""
    url = f"{PROVIDERS['anthropic']['base_url']}/messages"
    
    # Convert OpenAI format to Anthropic format
    system_msg = ""
    claude_messages = []
    for m in messages:
        if m["role"] == "system":
            system_msg = m["content"]
        else:
            claude_messages.append({"role": m["role"], "content": m["content"]})
    
    payload = {
        "model": model,
        "max_tokens": kwargs.get("max_tokens", 4096),
        "messages": claude_messages,
    }
    if system_msg:
        payload["system"] = system_msg
    
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01"
        }
    )
    
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
        result = json.loads(resp.read().decode())
    
    # Convert to OpenAI format
    return {
        "id": result.get("id", ""),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": result["content"][0]["text"] if result.get("content") else ""
            },
            "finish_reason": result.get("stop_reason", "stop")
        }],
        "usage": {
            "prompt_tokens": result.get("usage", {}).get("input_tokens", 0),
            "completion_tokens": result.get("usage", {}).get("output_tokens", 0),
            "total_tokens": result.get("usage", {}).get("input_tokens", 0) + result.get("usage", {}).get("output_tokens", 0)
        }
    }

def call_groq(model: str, messages: List[Dict], api_key: str, **kwargs) -> Dict:
    """Call Groq API (OpenAI-compatible)"""
    url = f"{PROVIDERS['groq']['base_url']}/chat/completions"
    
    payload = {
        "model": model,
        "messages": messages,
        **kwargs
    }
    
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
    )
    
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
        return json.loads(resp.read().decode())

def call_model(model: str, messages: List[Dict], api_keys: Dict, **kwargs) -> Dict:
    """Route to appropriate provider"""
    info = ALL_MODELS.get(model)
    if not info:
        raise ValueError(f"Unknown model: {model}")
    
    provider = info["provider"]
    api_key = api_keys.get(provider) or api_keys.get("openai")  # Fallback to openai key
    
    if not api_key:
        raise ValueError(f"No API key for provider: {provider}")
    
    if provider == "openai":
        return call_openai(model, messages, api_key, **kwargs)
    elif provider == "anthropic":
        return call_anthropic(model, messages, api_key, **kwargs)
    elif provider == "groq":
        return call_groq(model, messages, api_key, **kwargs)
    else:
        # Default to OpenAI-compatible
        return call_openai(model, messages, api_key, **kwargs)

# ============== HTTP Handler ==============

class ProxyHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Dict, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    
    def _parse_api_keys(self) -> Dict:
        """Parse API keys from Authorization header or env"""
        keys = {}
        auth = self.headers.get("Authorization", "")
        
        # Format: "Bearer openai:sk-xxx,anthropic:sk-yyy" or just "Bearer sk-xxx"
        if auth.startswith("Bearer "):
            token = auth[7:]
            if ":" in token and "," in token:
                for part in token.split(","):
                    if ":" in part:
                        provider, key = part.split(":", 1)
                        keys[provider.strip()] = key.strip()
            else:
                keys["openai"] = token
        
        # Also check environment
        keys["openai"] = keys.get("openai") or os.environ.get("OPENAI_API_KEY")
        keys["anthropic"] = keys.get("anthropic") or os.environ.get("ANTHROPIC_API_KEY")
        keys["groq"] = keys.get("groq") or os.environ.get("GROQ_API_KEY")
        
        return keys
    
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()
    
    def do_GET(self):
        path = urlparse(self.path).path
        
        if path == "/" or path == "/health":
            self._send_json({"status": "ok", "service": "AIProxy", "version": "1.0.0"})
        
        elif path == "/v1/models":
            models = [{"id": m, "provider": i["provider"]} for m, i in ALL_MODELS.items()]
            self._send_json({"data": models})
        
        elif path == "/v1/usage":
            self._send_json({
                "requests": USAGE["requests"],
                "tokens": {"input": USAGE["tokens_in"], "output": USAGE["tokens_out"]},
                "cost_usd": round(USAGE["cost_usd"], 4),
                "cache_hits": USAGE["cache_hits"],
                "by_model": USAGE["by_model"]
            })
        
        elif path == "/v1/cache/stats":
            self._send_json({
                "entries": len(CACHE),
                "max_size": CACHE_MAX_SIZE,
                "ttl_seconds": CACHE_TTL
            })
        
        else:
            self._send_json({"error": "Not found"}, 404)
    
    def do_POST(self):
        path = urlparse(self.path).path
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode() if content_length else "{}"
        
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, 400)
            return
        
        if path == "/v1/chat/completions":
            self._handle_chat(data)
        else:
            self._send_json({"error": "Not found"}, 404)
    
    def _handle_chat(self, data: Dict):
        """Handle chat completion request with intelligent routing"""
        messages = data.get("messages", [])
        if not messages:
            self._send_json({"error": "messages required"}, 400)
            return
        
        api_keys = self._parse_api_keys()
        
        # Get routing preferences
        requested_model = data.get("model")
        auto_route = data.get("auto_route", True)  # Enable by default
        quality_min = data.get("quality_min")
        use_cache = data.get("cache", True)
        
        # Analyze prompt
        complexity, est_tokens = analyze_prompt(messages)
        
        # Select model
        if auto_route and not requested_model:
            model = select_model(complexity, est_tokens, quality_min)
        else:
            model = requested_model or "gpt-4o-mini"
        
        # Check cache
        cache_key = get_cache_key(messages, model)
        if use_cache:
            cached = get_cached(cache_key)
            if cached:
                USAGE["cache_hits"] += 1
                cached["_cached"] = True
                cached["_routing"] = {"model": model, "complexity": complexity, "cache_hit": True}
                self._send_json(cached)
                return
        
        # Make API call
        try:
            # Remove our custom fields before forwarding
            forward_data = {k: v for k, v in data.items() 
                          if k not in ["auto_route", "quality_min", "cache"]}
            forward_data["model"] = model
            
            response = call_model(model, messages, api_keys, 
                                 max_tokens=data.get("max_tokens", 4096),
                                 temperature=data.get("temperature", 0.7))
            
            # Track usage
            usage = response.get("usage", {})
            track_usage(model, 
                       usage.get("prompt_tokens", est_tokens),
                       usage.get("completion_tokens", 500))
            
            # Cache response
            if use_cache:
                set_cached(cache_key, response)
            
            # Add routing metadata
            response["_routing"] = {
                "model": model,
                "complexity": complexity,
                "estimated_cost": round(USAGE["cost_usd"], 6),
                "cache_hit": False
            }
            
            self._send_json(response)
            
        except urllib.error.HTTPError as e:
            error_body = e.read().decode() if e.fp else str(e)
            self._send_json({"error": error_body, "status": e.code}, e.code)
        except Exception as e:
            self._send_json({"error": str(e)}, 500)
    
    def log_message(self, format, *args):
        print(f"[{datetime.now(timezone.utc).isoformat()}] {args[0]}")

def run_server(port: int = 8000):
    server = HTTPServer(("0.0.0.0", port), ProxyHandler)
    print(f"""
╔═══════════════════════════════════════════════════════════╗
║                    AIProxy v1.0                           ║
║         Universal AI Gateway with Smart Routing           ║
╠═══════════════════════════════════════════════════════════╣
║  Running on: http://0.0.0.0:{port}                          ║
║                                                           ║
║  Endpoints:                                               ║
║    POST /v1/chat/completions  - Chat (auto-routes)        ║
║    GET  /v1/models            - List models               ║
║    GET  /v1/usage             - Usage stats               ║
║    GET  /v1/cache/stats       - Cache stats               ║
║                                                           ║
║  Usage:                                                   ║
║    export OPENAI_API_KEY=sk-xxx                           ║
║    export ANTHROPIC_API_KEY=sk-xxx                        ║
║    python proxy.py                                        ║
║                                                           ║
║  Then use: openai.api_base = "http://localhost:{port}/v1"   ║
╚═══════════════════════════════════════════════════════════╝
""")
    server.serve_forever()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    run_server(port)
