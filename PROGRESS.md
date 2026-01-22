# Tool Calling Implementation Progress

## Current Status: Testing prompt-based tool calling

We're testing whether PersonaPlex can emit tool calls via prompting alone (no training needed).

## What's Been Done

### 1. Repo Setup
- Forked NVIDIA/personaplex to `nolanneff/personaplex`
- Created branch: `feature/tool-calling`
- Created comprehensive implementation plan: `TOOL_CALLING_IMPLEMENTATION_PLAN.md`

### 2. Test Files Created

**Tool calling prompt** (`test_prompts/tool_calling_prompt.txt`):
```
You are a helpful assistant. When you need real-time information that you don't have (like current weather, live sports scores, current time, stock prices, or recent news), output a tool call in this exact format: <tool:name>{"param": "value"}</tool>

Available tools:
- weather: Get current weather. Parameters: {"location": "city name"}
- search: Search the web. Parameters: {"query": "search terms"}
- time: Get current time. Parameters: {"timezone": "timezone name"}

After outputting a tool call, wait for the result before continuing your response. If you know the answer from your training, respond directly without a tool call.
```

**Test audio files** (generated with pocket-tts):
- `test_prompts/weather_query.wav` - "What's the weather like in Tokyo right now?"
- `test_prompts/search_query.wav` - "Can you search for the latest news about artificial intelligence?"
- `test_prompts/no_tool_query.wav` - "Tell me a joke about programming."

### 3. What Blocked Us on Windows
- Triton (required for torch.compile on CUDA) doesn't work on Windows
- Need Linux for GPU inference

## Next Steps on Linux

### 1. Set up environment
```bash
cd personaplex
python -m venv .venv
source .venv/bin/activate
pip install -e moshi/.
```

### 2. Set HuggingFace token
```bash
export HF_TOKEN=your_huggingface_token_here
```

### 3. Run the test
```bash
python -m moshi.offline \
  --input-wav "test_prompts/weather_query.wav" \
  --output-wav "test_prompts/weather_response.wav" \
  --output-text "test_prompts/weather_response.json" \
  --text-prompt "$(cat test_prompts/tool_calling_prompt.txt)" \
  --voice-prompt "NATM1.pt" \
  --seed 42424242
```

### 4. Check results
- Look at `test_prompts/weather_response.json` for text output
- Check if it contains `<tool:weather>{"location": "Tokyo"}</tool>`

## Design Decision Made

**Tool definition approach:** JSON config (generic, not hardcoded tools)

**Tool detection approach:** Testing prompt-based first (let the model emit tool calls naturally). If that doesn't work reliably, fall back to keyword-based classifier.

## Files to Reference
- `TOOL_CALLING_IMPLEMENTATION_PLAN.md` - Full implementation plan with code templates
- `test_prompts/` - Test audio and prompts
- `moshi/moshi/models/lm.py` - Main model code (LMGen.step() is the hook point)
- `moshi/moshi/server.py` - WebSocket server to modify for real-time tool calling
