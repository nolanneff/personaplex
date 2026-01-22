# PersonaPlex Tool Calling Implementation Plan

## Executive Summary

This document outlines a comprehensive plan to add real-time tool calling capabilities to PersonaPlex (NVIDIA's full-duplex speech model based on Moshi). The goal is to enable the model to recognize when it needs external information (weather, search, reminders, etc.), pause generation, execute tools, and seamlessly incorporate results into the conversation.

**Estimated Timeline:** 4-6 weeks for MVP
**Estimated Cost:** $100-500 (compute + TTS for synthetic data)
**Difficulty:** Research-frontier (no existing implementations to reference)

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Key Files and Components](#2-key-files-and-components)
3. [Implementation Approaches](#3-implementation-approaches)
4. [Recommended Approach: Hybrid Classifier + Fine-Tuning](#4-recommended-approach-hybrid-classifier--fine-tuning)
5. [Phase 1: Inference-Time Tool Detection](#5-phase-1-inference-time-tool-detection)
6. [Phase 2: Fine-Tuning for Natural Pauses](#6-phase-2-fine-tuning-for-natural-pauses)
7. [Phase 3: Full Integration](#7-phase-3-full-integration)
8. [Data Generation Pipeline](#8-data-generation-pipeline)
9. [Training Infrastructure](#9-training-infrastructure)
10. [Testing and Evaluation](#10-testing-and-evaluation)
11. [Appendix: Code Templates](#11-appendix-code-templates)

---

## 1. Architecture Overview

### PersonaPlex/Moshi Architecture

PersonaPlex is built on the Moshi architecture with the following key components:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          PersonaPlex Architecture                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  [User Audio] ──► [Mimi Encoder] ──► [User Audio Codes: 8 codebooks]        │
│                         │                                                    │
│                         ▼                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                    Temporal Transformer (7B)                         │    │
│  │  - Input: User codes + Moshi codes + Text tokens (delayed)          │    │
│  │  - Output: Transformer hidden states                                 │    │
│  │  - Based on Helium (Llama-style architecture)                       │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                         │                                                    │
│          ┌──────────────┼──────────────┐                                    │
│          ▼              ▼              ▼                                    │
│  [Text Logits]   [Depth Transformer]                                        │
│       │                 │                                                    │
│       ▼                 ▼                                                    │
│  [Text Token]    [Audio Logits x8]                                          │
│  (Inner Mono.)         │                                                    │
│       │                 ▼                                                    │
│       │          [Audio Tokens]                                             │
│       │                 │                                                    │
│       │                 ▼                                                    │
│       │          [Mimi Decoder] ──► [Output Audio]                          │
│       │                                                                      │
│       └──► ACCESSIBLE FOR TOOL DETECTION                                    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Key Insight: Text Tokens Are Accessible

From `lm.py`, the generation step returns:

```python
tokens_out = lm_gen.step(codes)
# tokens_out shape: [B, dep_q+1, 1]
# tokens_out[:, 0, :] = text token (inner monologue) ◄── WE CAN READ THIS
# tokens_out[:, 1:, :] = audio tokens (8 codebooks)
```

This means we can monitor the inner monologue in real-time during generation.

### Model Specifications

| Component | Details |
|-----------|---------|
| **Base Model** | Helium 7B (Llama-style) |
| **Parameters** | 7 billion |
| **Frame Rate** | 12.5 Hz (80ms per step) |
| **Sample Rate** | 24,000 Hz |
| **Audio Codebooks** | 8 (Moshi) + 8 (User) = 16 total |
| **Text Vocabulary** | 32,000 tokens (SentencePiece) |
| **Audio Vocabulary** | 2,048 tokens per codebook |
| **Context Length** | 3,000 tokens |

---

## 2. Key Files and Components

### Core Model Files

| File | Purpose | Modification Needed |
|------|---------|---------------------|
| `moshi/moshi/models/lm.py` | LMModel and LMGen classes | Add tool detection hooks |
| `moshi/moshi/models/loaders.py` | Model loading utilities | Add classifier loading |
| `moshi/moshi/server.py` | WebSocket server | Integrate tool execution |
| `moshi/moshi/offline.py` | Offline inference | Test tool calling |
| `moshi/moshi/utils/sampling.py` | Token sampling | No changes needed |

### Key Classes

#### `LMModel` (lm.py:218)
- Main transformer model
- `forward_codes()`: Embeds and processes input codes
- `forward_depformer()`: Generates audio tokens from text tokens
- `forward_train()`: Training forward pass

#### `LMGen` (lm.py:646)
- Generation wrapper for inference
- `step()`: Single generation step - **PRIMARY HOOK POINT**
- `process_transformer_output()`: Samples tokens from logits
- `depformer_step()`: Generates audio tokens

#### `ServerState` (server.py:89)
- Manages WebSocket connections
- `handle_chat()`: Main conversation loop - **TOOL EXECUTION POINT**

### Critical Code Paths

**Generation Step (lm.py:815-850):**
```python
def step(self, input_tokens, moshi_tokens, text_token, return_embeddings=False):
    # ... prepare input ...
    transformer_out, text_logits = state.graphed_main(input_)
    output = self.process_transformer_output(...)
    return output  # Contains text_token at [:, 0, :]
```

**Token Sampling (lm.py:881-890):**
```python
sampled_text_token = sample_token(
    text_logits.float(),
    self.use_sampling,
    self.temp_text,
    self.top_k_text,
)
```

---

## 3. Implementation Approaches

### Approach A: Inference-Time Classifier (No Training)

**Pros:**
- Fast to implement (~1 week)
- No training required
- Easy to iterate

**Cons:**
- Model won't naturally pause/filler
- Transitions may be jarring
- Limited to pattern matching on text tokens

### Approach B: Fine-Tune for Tool Tokens (LoRA)

**Pros:**
- Model learns natural pause behavior
- More seamless UX
- Extensible to new tools

**Cons:**
- Requires training data
- 2-4 weeks to implement
- Compute costs

### Approach C: Hybrid (Recommended)

**Pros:**
- Best of both worlds
- Iterative improvement path
- Production-viable

**Cons:**
- More complex system
- Requires both classifier and training

---

## 4. Recommended Approach: Hybrid Classifier + Fine-Tuning

### Overview

1. **Phase 1:** Build inference-time classifier to detect tool intent from text tokens
2. **Phase 2:** Fine-tune PersonaPlex to emit natural pauses/fillers when tools are needed
3. **Phase 3:** Combine both for production system

### System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       Tool-Calling PersonaPlex                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  [User Audio] ──► [Mimi Encoder] ──► [PersonaPlex Generation]               │
│                                              │                               │
│                                              ▼                               │
│                                    [Text Token Stream]                       │
│                                              │                               │
│                           ┌──────────────────┼──────────────────┐           │
│                           ▼                                     ▼           │
│                  [Tool Classifier]                    [Audio Generation]    │
│                           │                                     │           │
│                           ▼                                     ▼           │
│                  Tool Detected?  ──────────────────────► [Output Audio]     │
│                           │                                                  │
│                    Yes    │    No                                           │
│                           ▼                                                  │
│                  [Pause Audio Output]                                        │
│                           │                                                  │
│                           ▼                                                  │
│                  [Execute Tool]                                              │
│                           │                                                  │
│                           ▼                                                  │
│                  [Inject Result to Context]                                  │
│                           │                                                  │
│                           ▼                                                  │
│                  [Resume Generation]                                         │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Phase 1: Inference-Time Tool Detection

### Goal
Detect tool intent from the text token stream without any model training.

### Step 1.1: Create Tool Classifier

**File:** `moshi/moshi/tools/classifier.py`

```python
"""
Tool intent classifier that monitors PersonaPlex's inner monologue.
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from enum import Enum


class ToolType(Enum):
    NONE = 0
    WEATHER = 1
    SEARCH = 2
    REMINDER = 3
    CALENDAR = 4
    TIME = 5


@dataclass
class ToolDetection:
    tool_type: ToolType
    confidence: float
    parameters: Dict[str, str]
    trigger_tokens: List[str]


class KeywordToolClassifier:
    """
    Simple keyword-based classifier for MVP.
    Replace with learned classifier in production.
    """

    TOOL_PATTERNS = {
        ToolType.WEATHER: {
            "keywords": ["weather", "temperature", "forecast", "rain", "snow", "cold", "hot", "humid"],
            "question_words": ["what's", "how's", "is it", "will it"],
            "location_indicators": ["in", "at", "for"],
        },
        ToolType.SEARCH: {
            "keywords": ["search", "look up", "find", "google", "who is", "what is", "tell me about"],
            "question_words": ["what", "who", "when", "where", "how", "why"],
        },
        ToolType.REMINDER: {
            "keywords": ["remind", "reminder", "don't forget", "remember to", "alert me"],
            "time_indicators": ["at", "in", "tomorrow", "later", "morning", "evening"],
        },
        ToolType.CALENDAR: {
            "keywords": ["schedule", "calendar", "appointment", "meeting", "event", "book"],
            "time_indicators": ["on", "at", "for", "next"],
        },
        ToolType.TIME: {
            "keywords": ["time", "what time", "current time", "clock"],
            "location_indicators": ["in", "at"],
        },
    }

    def __init__(self, buffer_size: int = 30):
        self.buffer_size = buffer_size
        self.token_buffer: List[str] = []

    def add_token(self, token: str) -> Optional[ToolDetection]:
        """Add a token and check for tool patterns."""
        self.token_buffer.append(token.lower().strip())
        if len(self.token_buffer) > self.buffer_size:
            self.token_buffer.pop(0)

        return self._detect_tool()

    def _detect_tool(self) -> Optional[ToolDetection]:
        """Check buffer for tool patterns."""
        text = " ".join(self.token_buffer)

        for tool_type, patterns in self.TOOL_PATTERNS.items():
            if tool_type == ToolType.NONE:
                continue

            # Check for keyword matches
            keyword_match = any(kw in text for kw in patterns["keywords"])
            if not keyword_match:
                continue

            # Calculate confidence based on pattern matches
            confidence = self._calculate_confidence(text, patterns)

            if confidence > 0.6:  # Threshold
                params = self._extract_parameters(text, tool_type)
                return ToolDetection(
                    tool_type=tool_type,
                    confidence=confidence,
                    parameters=params,
                    trigger_tokens=self.token_buffer.copy()
                )

        return None

    def _calculate_confidence(self, text: str, patterns: dict) -> float:
        """Calculate confidence score based on pattern matches."""
        score = 0.0

        # Keyword match: +0.4
        if any(kw in text for kw in patterns["keywords"]):
            score += 0.4

        # Question word match: +0.2
        if "question_words" in patterns:
            if any(qw in text for qw in patterns["question_words"]):
                score += 0.2

        # Indicator match: +0.2
        for indicator_type in ["location_indicators", "time_indicators"]:
            if indicator_type in patterns:
                if any(ind in text for ind in patterns[indicator_type]):
                    score += 0.2

        # Recent tokens bonus: +0.2 if keywords in last 10 tokens
        recent = " ".join(self.token_buffer[-10:])
        if any(kw in recent for kw in patterns["keywords"]):
            score += 0.2

        return min(score, 1.0)

    def _extract_parameters(self, text: str, tool_type: ToolType) -> Dict[str, str]:
        """Extract tool parameters from text (basic implementation)."""
        params = {}

        if tool_type == ToolType.WEATHER:
            # Try to extract location
            for indicator in ["in ", "at ", "for "]:
                if indicator in text:
                    idx = text.rfind(indicator)
                    location = text[idx + len(indicator):].split()[0] if idx >= 0 else ""
                    if location:
                        params["location"] = location.strip("?.,!")
                        break

        elif tool_type == ToolType.SEARCH:
            # Extract search query
            for prefix in ["search for ", "look up ", "find ", "about "]:
                if prefix in text:
                    idx = text.find(prefix)
                    query = text[idx + len(prefix):].strip("?.,!")
                    params["query"] = query
                    break

        # Add more parameter extraction logic as needed
        return params

    def reset(self):
        """Clear the token buffer."""
        self.token_buffer = []


class LearnedToolClassifier(nn.Module):
    """
    Neural classifier trained on intent detection datasets.
    Use this for production after training on SLURP/SNIPS data.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        embed_dim: int = 256,
        hidden_dim: int = 128,
        num_tools: int = 6,  # Including NONE
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
            num_layers=2,
            dropout=0.1
        )
        self.attention = nn.MultiheadAttention(hidden_dim * 2, num_heads=4, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_tools)
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: [B, seq_len] tensor of token IDs
        Returns:
            logits: [B, num_tools] tensor of class logits
        """
        # Embed tokens
        x = self.embed(token_ids)  # [B, seq_len, embed_dim]

        # LSTM encoding
        lstm_out, (h, _) = self.lstm(x)  # [B, seq_len, hidden*2]

        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)

        # Pool over sequence (mean + max)
        mean_pool = attn_out.mean(dim=1)
        max_pool = attn_out.max(dim=1)[0]
        pooled = mean_pool + max_pool  # [B, hidden*2]

        # Classify
        return self.classifier(pooled)

    @torch.no_grad()
    def predict(self, token_ids: torch.Tensor) -> Tuple[ToolType, float]:
        """Predict tool type and confidence."""
        logits = self.forward(token_ids)
        probs = torch.softmax(logits, dim=-1)
        confidence, pred = probs.max(dim=-1)
        return ToolType(pred.item()), confidence.item()
```

### Step 1.2: Create Tool Executor

**File:** `moshi/moshi/tools/executor.py`

```python
"""
Tool execution layer for PersonaPlex.
"""

import aiohttp
import asyncio
from typing import Dict, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import json


@dataclass
class ToolResult:
    success: bool
    data: Dict[str, Any]
    formatted_response: str
    execution_time_ms: float


class ToolExecutor:
    """Executes tools and formats results for injection into PersonaPlex."""

    def __init__(self, api_keys: Optional[Dict[str, str]] = None):
        self.api_keys = api_keys or {}
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def execute(self, tool_type: str, parameters: Dict[str, str]) -> ToolResult:
        """Execute a tool and return formatted result."""
        start = datetime.now()

        try:
            if tool_type == "weather":
                result = await self._execute_weather(parameters)
            elif tool_type == "search":
                result = await self._execute_search(parameters)
            elif tool_type == "reminder":
                result = await self._execute_reminder(parameters)
            elif tool_type == "calendar":
                result = await self._execute_calendar(parameters)
            elif tool_type == "time":
                result = await self._execute_time(parameters)
            else:
                result = ToolResult(
                    success=False,
                    data={},
                    formatted_response=f"Unknown tool type: {tool_type}",
                    execution_time_ms=0
                )
        except Exception as e:
            result = ToolResult(
                success=False,
                data={"error": str(e)},
                formatted_response=f"Tool execution failed: {str(e)}",
                execution_time_ms=0
            )

        result.execution_time_ms = (datetime.now() - start).total_seconds() * 1000
        return result

    async def _execute_weather(self, params: Dict[str, str]) -> ToolResult:
        """Get weather information."""
        location = params.get("location", "")

        if not location:
            return ToolResult(
                success=False,
                data={},
                formatted_response="I need to know the location for weather.",
                execution_time_ms=0
            )

        # TODO: Replace with actual weather API (OpenWeatherMap, etc.)
        # For MVP, return mock data
        mock_data = {
            "location": location,
            "temperature": 12,
            "unit": "celsius",
            "condition": "cloudy",
            "humidity": 65,
        }

        formatted = (
            f"The weather in {location} is {mock_data['temperature']} degrees "
            f"{mock_data['unit']} and {mock_data['condition']}."
        )

        return ToolResult(
            success=True,
            data=mock_data,
            formatted_response=formatted,
            execution_time_ms=0
        )

    async def _execute_search(self, params: Dict[str, str]) -> ToolResult:
        """Perform a web search."""
        query = params.get("query", "")

        if not query:
            return ToolResult(
                success=False,
                data={},
                formatted_response="I need a search query.",
                execution_time_ms=0
            )

        # TODO: Replace with actual search API (Google, Brave, etc.)
        mock_data = {
            "query": query,
            "results": [
                {"title": "Example result", "snippet": "This is a sample search result."}
            ]
        }

        formatted = f"Here's what I found about {query}: {mock_data['results'][0]['snippet']}"

        return ToolResult(
            success=True,
            data=mock_data,
            formatted_response=formatted,
            execution_time_ms=0
        )

    async def _execute_reminder(self, params: Dict[str, str]) -> ToolResult:
        """Set a reminder."""
        task = params.get("task", "")
        time = params.get("time", "")

        # TODO: Integrate with actual reminder system
        formatted = f"I've set a reminder to {task}" + (f" at {time}" if time else "") + "."

        return ToolResult(
            success=True,
            data={"task": task, "time": time},
            formatted_response=formatted,
            execution_time_ms=0
        )

    async def _execute_calendar(self, params: Dict[str, str]) -> ToolResult:
        """Calendar operations."""
        # TODO: Integrate with calendar API
        return ToolResult(
            success=True,
            data={},
            formatted_response="I've checked your calendar.",
            execution_time_ms=0
        )

    async def _execute_time(self, params: Dict[str, str]) -> ToolResult:
        """Get current time."""
        location = params.get("location", "local")
        now = datetime.now()

        formatted = f"The current time is {now.strftime('%I:%M %p')}."

        return ToolResult(
            success=True,
            data={"time": now.isoformat(), "location": location},
            formatted_response=formatted,
            execution_time_ms=0
        )

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
```

### Step 1.3: Integrate with LMGen

**File:** `moshi/moshi/models/lm_with_tools.py`

```python
"""
LMGen wrapper with tool calling support.
"""

import torch
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass

from .lm import LMGen, LMModel, _LMGenState
from ..tools.classifier import KeywordToolClassifier, ToolDetection, ToolType
from ..tools.executor import ToolExecutor, ToolResult


@dataclass
class GenerationStepResult:
    tokens: Optional[torch.Tensor]
    text_token: Optional[str]
    tool_detection: Optional[ToolDetection]
    tool_result: Optional[ToolResult]


class LMGenWithTools(LMGen):
    """
    Extended LMGen with tool calling capabilities.
    """

    def __init__(
        self,
        lm_model: LMModel,
        text_tokenizer,  # SentencePieceProcessor
        device: str | torch.device,
        tool_executor: Optional[ToolExecutor] = None,
        **kwargs
    ):
        super().__init__(lm_model, device, **kwargs)
        self.text_tokenizer = text_tokenizer
        self.tool_classifier = KeywordToolClassifier(buffer_size=30)
        self.tool_executor = tool_executor or ToolExecutor()

        # Tool state
        self._tool_mode = False
        self._pending_tool: Optional[ToolDetection] = None
        self._tool_cooldown = 0  # Prevent repeated triggers

        # Filler audio for pauses (silence tokens)
        self._filler_tokens = torch.tensor(
            [[3], [948], [243], [1178], [546], [1736], [1030], [1978], [2008]],
            dtype=torch.long,
            device=device
        ).unsqueeze(0)  # Shape: [1, 9, 1]

    def step_with_tools(
        self,
        input_tokens: torch.Tensor = None,
        moshi_tokens: torch.Tensor = None,
        text_token: torch.Tensor = None,
    ) -> GenerationStepResult:
        """
        Enhanced step that monitors for tool calls.

        Returns GenerationStepResult with:
        - tokens: Generated tokens (or filler if in tool mode)
        - text_token: Decoded text token
        - tool_detection: If a tool was detected
        - tool_result: If a tool was executed
        """
        result = GenerationStepResult(
            tokens=None,
            text_token=None,
            tool_detection=None,
            tool_result=None
        )

        # Normal generation step
        tokens = self.step(input_tokens, moshi_tokens, text_token)

        if tokens is None:
            return result

        result.tokens = tokens

        # Decode text token
        text_token_id = tokens[0, 0, 0].item()
        if text_token_id not in (0, 3):  # Not padding tokens
            decoded_text = self.text_tokenizer.id_to_piece(text_token_id)
            decoded_text = decoded_text.replace("▁", " ")
            result.text_token = decoded_text

            # Check for tool intent (if not in cooldown)
            if self._tool_cooldown <= 0:
                detection = self.tool_classifier.add_token(decoded_text)
                if detection and detection.confidence > 0.7:
                    result.tool_detection = detection
                    self._tool_cooldown = 50  # ~4 seconds at 12.5 Hz

        # Decrement cooldown
        if self._tool_cooldown > 0:
            self._tool_cooldown -= 1

        return result

    async def execute_tool(self, detection: ToolDetection) -> ToolResult:
        """Execute the detected tool."""
        return await self.tool_executor.execute(
            detection.tool_type.name.lower(),
            detection.parameters
        )

    def get_filler_tokens(self) -> torch.Tensor:
        """Get filler/silence tokens for pausing during tool execution."""
        return self._filler_tokens.clone()

    def reset_tool_state(self):
        """Reset tool-related state."""
        self.tool_classifier.reset()
        self._tool_mode = False
        self._pending_tool = None
        self._tool_cooldown = 0
```

### Step 1.4: Modify Server to Use Tools

**Modifications to `server.py`:**

```python
# In handle_chat() method, replace the opus_loop with tool-aware version:

async def opus_loop_with_tools():
    all_pcm_data = None
    tool_executor = ToolExecutor()

    while True:
        if close:
            return
        await asyncio.sleep(0.001)
        pcm = opus_reader.read_pcm()
        if pcm.shape[-1] == 0:
            continue
        if all_pcm_data is None:
            all_pcm_data = pcm
        else:
            all_pcm_data = np.concatenate((all_pcm_data, pcm))

        while all_pcm_data.shape[-1] >= self.frame_size:
            chunk = all_pcm_data[: self.frame_size]
            all_pcm_data = all_pcm_data[self.frame_size:]
            chunk = torch.from_numpy(chunk)
            chunk = chunk.to(device=self.device)[None, None]
            codes = self.mimi.encode(chunk)
            _ = self.other_mimi.encode(chunk)

            for c in range(codes.shape[-1]):
                # Use tool-aware step
                step_result = self.lm_gen.step_with_tools(codes[:, :, c: c + 1])

                if step_result.tokens is None:
                    continue

                # Check for tool detection
                if step_result.tool_detection:
                    clog.log("info", f"Tool detected: {step_result.tool_detection.tool_type}")

                    # Execute tool
                    tool_result = await tool_executor.execute(
                        step_result.tool_detection.tool_type.name.lower(),
                        step_result.tool_detection.parameters
                    )

                    # Send tool result as text
                    if tool_result.success:
                        msg = b"\x02" + bytes(tool_result.formatted_response, encoding="utf8")
                        await ws.send_bytes(msg)

                # Normal audio processing
                tokens = step_result.tokens
                main_pcm = self.mimi.decode(tokens[:, 1:9])
                _ = self.other_mimi.decode(tokens[:, 1:9])
                main_pcm = main_pcm.cpu()
                opus_writer.append_pcm(main_pcm[0, 0].numpy())

                # Send text token
                text_token = tokens[0, 0, 0].item()
                if text_token not in (0, 3):
                    _text = self.text_tokenizer.id_to_piece(text_token)
                    _text = _text.replace("▁", " ")
                    msg = b"\x02" + bytes(_text, encoding="utf8")
                    await ws.send_bytes(msg)
```

---

## 6. Phase 2: Fine-Tuning for Natural Pauses

### Goal
Train PersonaPlex to naturally pause and say "let me check" when it needs to call a tool.

### Step 2.1: Training Data Format

PersonaPlex/Moshi expects **stereo audio** for training:
- **Left channel:** Model (PersonaPlex) audio
- **Right channel:** User audio

**Data structure:**
```
training_data/
├── audio/
│   ├── tool_call_001.wav  (stereo: left=model, right=user)
│   ├── tool_call_002.wav
│   └── ...
├── transcripts/
│   ├── tool_call_001.json
│   ├── tool_call_002.json
│   └── ...
└── manifest.json
```

**Transcript format (`tool_call_001.json`):**
```json
{
  "id": "tool_call_001",
  "duration_sec": 8.5,
  "tool_type": "weather",
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "speaker": "user",
      "text": "What's the weather like in Tokyo?"
    },
    {
      "start": 2.8,
      "end": 4.5,
      "speaker": "model",
      "text": "Let me check that for you.",
      "inner_monologue": "User wants weather in Tokyo. <tool:weather>{\"location\": \"Tokyo\"}</tool>"
    },
    {
      "start": 4.5,
      "end": 6.5,
      "speaker": "model",
      "text": "[PAUSE]",
      "is_pause": true
    },
    {
      "start": 6.5,
      "end": 8.5,
      "speaker": "model",
      "text": "It's twelve degrees and cloudy in Tokyo right now.",
      "inner_monologue": "Weather result: 12C, cloudy. Responding naturally."
    }
  ]
}
```

### Step 2.2: Synthetic Data Generation Pipeline

**File:** `tools/data_generation/generate_training_data.py`

```python
"""
Synthetic training data generator for PersonaPlex tool calling.
"""

import os
import json
import random
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
import soundfile as sf

# TTS imports (choose one)
# from TTS.api import TTS  # Coqui TTS
# import elevenlabs  # ElevenLabs
# from openai import OpenAI  # OpenAI TTS


@dataclass
class Segment:
    start: float
    end: float
    speaker: str
    text: str
    inner_monologue: str = ""
    is_pause: bool = False


@dataclass
class TrainingExample:
    id: str
    duration_sec: float
    tool_type: str
    segments: List[Segment]


# Tool call templates
TOOL_TEMPLATES = {
    "weather": {
        "user_queries": [
            "What's the weather like in {location}?",
            "How's the weather in {location}?",
            "Is it going to rain in {location}?",
            "What's the temperature in {location}?",
            "Tell me the weather forecast for {location}.",
            "Will it be cold in {location} today?",
            "What should I wear in {location}?",
        ],
        "pause_responses": [
            "Let me check that for you.",
            "One moment, checking the weather.",
            "Let me look that up.",
            "Sure, let me get that information.",
        ],
        "result_templates": [
            "It's {temp} degrees and {condition} in {location}.",
            "The weather in {location} is {temp} degrees {unit}, {condition}.",
            "Right now in {location} it's {condition} with a temperature of {temp} degrees.",
        ],
        "locations": ["Tokyo", "London", "New York", "Paris", "Sydney", "Toronto", "Berlin", "Mumbai"],
        "conditions": ["sunny", "cloudy", "rainy", "partly cloudy", "clear", "overcast"],
        "temps": list(range(-10, 40)),
    },
    "search": {
        "user_queries": [
            "Search for {query}.",
            "Can you look up {query}?",
            "Find information about {query}.",
            "What can you tell me about {query}?",
            "Who is {query}?",
        ],
        "pause_responses": [
            "Let me search for that.",
            "One moment while I look that up.",
            "Searching for that now.",
        ],
        "result_templates": [
            "Here's what I found about {query}: {result}.",
            "According to my search, {result}.",
        ],
        "queries": [
            "the Eiffel Tower",
            "quantum computing",
            "the population of Japan",
            "who invented the telephone",
        ],
        "results": [
            "it's a famous landmark in Paris built in 1889",
            "it's a type of computing that uses quantum mechanics",
            "approximately 125 million people",
            "Alexander Graham Bell is credited with the invention",
        ],
    },
    "reminder": {
        "user_queries": [
            "Remind me to {task} at {time}.",
            "Set a reminder to {task}.",
            "Don't let me forget to {task}.",
            "Can you remind me about {task}?",
        ],
        "pause_responses": [
            "Setting that reminder for you.",
            "Got it, I'll remind you.",
            "Sure, creating that reminder.",
        ],
        "result_templates": [
            "Done! I'll remind you to {task}{time_phrase}.",
            "Reminder set to {task}{time_phrase}.",
        ],
        "tasks": [
            "call mom",
            "pick up groceries",
            "submit the report",
            "take medication",
            "water the plants",
        ],
        "times": ["3pm", "tomorrow morning", "in an hour", "at 6pm", "tonight"],
    },
}

# Non-tool templates (model should NOT call tools for these)
NON_TOOL_TEMPLATES = [
    {
        "user": "What's the capital of France?",
        "response": "The capital of France is Paris.",
    },
    {
        "user": "Tell me a joke.",
        "response": "Why did the scarecrow win an award? Because he was outstanding in his field!",
    },
    {
        "user": "What's two plus two?",
        "response": "Two plus two equals four.",
    },
    {
        "user": "How are you doing today?",
        "response": "I'm doing well, thank you for asking! How can I help you?",
    },
    {
        "user": "What's your name?",
        "response": "I'm PersonaPlex, your AI assistant.",
    },
]


class TTSEngine:
    """Abstract TTS engine. Implement with your preferred TTS service."""

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        # Initialize your TTS here
        # self.tts = TTS(...)

    def synthesize(self, text: str, voice: str = "default") -> np.ndarray:
        """
        Synthesize text to audio.

        Args:
            text: Text to synthesize
            voice: Voice ID/name

        Returns:
            Audio as numpy array (mono, float32, at self.sample_rate)
        """
        # TODO: Implement with your TTS service
        # Example with Coqui TTS:
        # wav = self.tts.tts(text, speaker=voice)
        # return np.array(wav, dtype=np.float32)

        # Placeholder: generate silence
        duration = len(text) * 0.05  # Rough estimate
        return np.zeros(int(duration * self.sample_rate), dtype=np.float32)


class TrainingDataGenerator:
    """Generates synthetic training data for tool calling."""

    def __init__(
        self,
        output_dir: str,
        tts_engine: TTSEngine,
        user_voices: List[str],
        model_voice: str,
        sample_rate: int = 24000,
    ):
        self.output_dir = Path(output_dir)
        self.tts = tts_engine
        self.user_voices = user_voices
        self.model_voice = model_voice
        self.sample_rate = sample_rate

        # Create directories
        (self.output_dir / "audio").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "transcripts").mkdir(parents=True, exist_ok=True)

    def generate_tool_example(
        self,
        tool_type: str,
        example_id: str,
    ) -> TrainingExample:
        """Generate a single tool-calling example."""
        template = TOOL_TEMPLATES[tool_type]

        # Fill in template
        if tool_type == "weather":
            location = random.choice(template["locations"])
            condition = random.choice(template["conditions"])
            temp = random.choice(template["temps"])

            user_query = random.choice(template["user_queries"]).format(location=location)
            pause_response = random.choice(template["pause_responses"])
            final_response = random.choice(template["result_templates"]).format(
                location=location, condition=condition, temp=temp, unit="celsius"
            )
            tool_call = f'<tool:weather>{{"location": "{location}"}}</tool>'

        elif tool_type == "search":
            idx = random.randint(0, len(template["queries"]) - 1)
            query = template["queries"][idx]
            result = template["results"][idx]

            user_query = random.choice(template["user_queries"]).format(query=query)
            pause_response = random.choice(template["pause_responses"])
            final_response = random.choice(template["result_templates"]).format(
                query=query, result=result
            )
            tool_call = f'<tool:search>{{"query": "{query}"}}</tool>'

        elif tool_type == "reminder":
            task = random.choice(template["tasks"])
            time = random.choice(template["times"])

            user_query = random.choice(template["user_queries"]).format(task=task, time=time)
            pause_response = random.choice(template["pause_responses"])
            time_phrase = f" at {time}" if random.random() > 0.3 else ""
            final_response = random.choice(template["result_templates"]).format(
                task=task, time_phrase=time_phrase
            )
            tool_call = f'<tool:reminder>{{"task": "{task}", "time": "{time}"}}</tool>'

        # Generate audio
        user_voice = random.choice(self.user_voices)
        user_audio = self.tts.synthesize(user_query, voice=user_voice)
        pause_audio = self.tts.synthesize(pause_response, voice=self.model_voice)
        silence_audio = np.zeros(int(random.uniform(1.5, 3.0) * self.sample_rate), dtype=np.float32)
        final_audio = self.tts.synthesize(final_response, voice=self.model_voice)

        # Calculate timings
        user_duration = len(user_audio) / self.sample_rate
        pause_duration = len(pause_audio) / self.sample_rate
        silence_duration = len(silence_audio) / self.sample_rate
        final_duration = len(final_audio) / self.sample_rate

        # Build segments
        segments = []
        current_time = 0.0

        # User segment
        segments.append(Segment(
            start=current_time,
            end=current_time + user_duration,
            speaker="user",
            text=user_query
        ))
        current_time += user_duration + 0.3  # Small gap

        # Pause response segment
        segments.append(Segment(
            start=current_time,
            end=current_time + pause_duration,
            speaker="model",
            text=pause_response,
            inner_monologue=f"User query detected. {tool_call}"
        ))
        current_time += pause_duration

        # Silence segment (tool execution)
        segments.append(Segment(
            start=current_time,
            end=current_time + silence_duration,
            speaker="model",
            text="[PAUSE]",
            is_pause=True
        ))
        current_time += silence_duration

        # Final response segment
        segments.append(Segment(
            start=current_time,
            end=current_time + final_duration,
            speaker="model",
            text=final_response,
            inner_monologue="Tool result received. Responding."
        ))
        current_time += final_duration

        # Create stereo audio (left=model, right=user)
        total_samples = int(current_time * self.sample_rate)
        stereo = np.zeros((total_samples, 2), dtype=np.float32)

        # Place user audio on right channel
        user_start = 0
        user_end = min(len(user_audio), total_samples)
        stereo[user_start:user_end, 1] = user_audio[:user_end]

        # Place model audio on left channel
        model_start = int((user_duration + 0.3) * self.sample_rate)

        # Pause response
        pause_end = model_start + len(pause_audio)
        if pause_end <= total_samples:
            stereo[model_start:pause_end, 0] = pause_audio

        # Silence (already zeros)

        # Final response
        final_start = model_start + len(pause_audio) + len(silence_audio)
        final_end = final_start + len(final_audio)
        if final_end <= total_samples:
            stereo[final_start:final_end, 0] = final_audio

        # Save audio
        audio_path = self.output_dir / "audio" / f"{example_id}.wav"
        sf.write(audio_path, stereo, self.sample_rate)

        # Create example
        example = TrainingExample(
            id=example_id,
            duration_sec=current_time,
            tool_type=tool_type,
            segments=segments
        )

        # Save transcript
        transcript_path = self.output_dir / "transcripts" / f"{example_id}.json"
        with open(transcript_path, "w") as f:
            json.dump(asdict(example), f, indent=2)

        return example

    def generate_non_tool_example(self, example_id: str) -> TrainingExample:
        """Generate an example where no tool should be called."""
        template = random.choice(NON_TOOL_TEMPLATES)

        user_voice = random.choice(self.user_voices)
        user_audio = self.tts.synthesize(template["user"], voice=user_voice)
        response_audio = self.tts.synthesize(template["response"], voice=self.model_voice)

        user_duration = len(user_audio) / self.sample_rate
        response_duration = len(response_audio) / self.sample_rate

        segments = [
            Segment(
                start=0.0,
                end=user_duration,
                speaker="user",
                text=template["user"]
            ),
            Segment(
                start=user_duration + 0.3,
                end=user_duration + 0.3 + response_duration,
                speaker="model",
                text=template["response"],
                inner_monologue="Answering from knowledge. No tool needed."
            )
        ]

        total_duration = user_duration + 0.3 + response_duration
        total_samples = int(total_duration * self.sample_rate)
        stereo = np.zeros((total_samples, 2), dtype=np.float32)

        # User on right channel
        stereo[:len(user_audio), 1] = user_audio

        # Model on left channel
        model_start = int((user_duration + 0.3) * self.sample_rate)
        model_end = model_start + len(response_audio)
        stereo[model_start:model_end, 0] = response_audio

        audio_path = self.output_dir / "audio" / f"{example_id}.wav"
        sf.write(audio_path, stereo, self.sample_rate)

        example = TrainingExample(
            id=example_id,
            duration_sec=total_duration,
            tool_type="none",
            segments=segments
        )

        transcript_path = self.output_dir / "transcripts" / f"{example_id}.json"
        with open(transcript_path, "w") as f:
            json.dump(asdict(example), f, indent=2)

        return example

    def generate_dataset(
        self,
        num_tool_examples: int = 1000,
        num_non_tool_examples: int = 500,
    ):
        """Generate full training dataset."""
        manifest = []

        # Generate tool examples
        tool_types = list(TOOL_TEMPLATES.keys())
        examples_per_tool = num_tool_examples // len(tool_types)

        for tool_type in tool_types:
            for i in range(examples_per_tool):
                example_id = f"{tool_type}_{i:04d}"
                example = self.generate_tool_example(tool_type, example_id)
                manifest.append({
                    "path": f"audio/{example_id}.wav",
                    "duration": example.duration_sec,
                    "tool_type": tool_type,
                })
                print(f"Generated {example_id}")

        # Generate non-tool examples
        for i in range(num_non_tool_examples):
            example_id = f"nontool_{i:04d}"
            example = self.generate_non_tool_example(example_id)
            manifest.append({
                "path": f"audio/{example_id}.wav",
                "duration": example.duration_sec,
                "tool_type": "none",
            })
            print(f"Generated {example_id}")

        # Save manifest
        manifest_path = self.output_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        print(f"\nGenerated {len(manifest)} examples")
        print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    # Example usage
    tts = TTSEngine(sample_rate=24000)
    generator = TrainingDataGenerator(
        output_dir="./training_data",
        tts_engine=tts,
        user_voices=["voice1", "voice2", "voice3"],
        model_voice="personaplex_voice",
    )
    generator.generate_dataset(
        num_tool_examples=1000,
        num_non_tool_examples=500,
    )
```

### Step 2.3: Training Configuration

**File:** `training/tool_calling_config.yaml`

```yaml
# PersonaPlex Tool Calling Fine-Tuning Configuration

# Model paths
moshi_paths:
  hf_repo_id: "nvidia/personaplex-7b-v1"
  # Alternatively, local paths:
  # moshi_weight: "./checkpoints/personaplex.safetensors"
  # mimi_weight: "./checkpoints/mimi.safetensors"
  # tokenizer: "./checkpoints/tokenizer_spm_32k_3.model"

# LoRA configuration (recommended for fine-tuning)
lora:
  enable: true
  rank: 64
  scaling: 2.0
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"
  dropout: 0.05

# Training data
data:
  train_manifest: "./training_data/manifest.json"
  val_manifest: "./training_data/val_manifest.json"  # Optional
  audio_dir: "./training_data/audio"

# Training parameters
training:
  batch_size: 4
  gradient_accumulation_steps: 4
  effective_batch_size: 16  # batch_size * gradient_accumulation

  max_steps: 5000
  warmup_steps: 500

  learning_rate: 1.0e-4
  weight_decay: 0.01
  lr_scheduler: "cosine"

  # Audio parameters
  duration_sec: 30  # Max clip duration
  sample_rate: 24000
  frame_rate: 12.5

  # Checkpointing
  save_steps: 500
  eval_steps: 250
  logging_steps: 10

  # Mixed precision
  bf16: true

  # Gradient clipping
  max_grad_norm: 1.0

# Hardware
compute:
  device: "cuda"
  num_workers: 4
  pin_memory: true

# Output
output:
  dir: "./outputs/tool_calling_v1"
  save_total_limit: 3

# Wandb logging (optional)
wandb:
  enabled: false
  project: "personaplex-tool-calling"
  name: "tool_calling_v1"
```

### Step 2.4: Training Script

**File:** `training/train_tool_calling.py`

```python
"""
Fine-tuning script for PersonaPlex tool calling.

Usage:
    python train_tool_calling.py --config tool_calling_config.yaml
"""

import argparse
import os
import json
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import soundfile as sf
from tqdm import tqdm
import yaml

from huggingface_hub import hf_hub_download

# Import PersonaPlex components
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "moshi"))
from moshi.models import loaders
from moshi.models.lm import LMModel


class ToolCallingDataset(Dataset):
    """Dataset for tool calling fine-tuning."""

    def __init__(
        self,
        manifest_path: str,
        audio_dir: str,
        mimi_model,
        max_duration_sec: float = 30.0,
        sample_rate: int = 24000,
        frame_rate: float = 12.5,
    ):
        self.audio_dir = Path(audio_dir)
        self.mimi = mimi_model
        self.max_duration_sec = max_duration_sec
        self.sample_rate = sample_rate
        self.frame_rate = frame_rate
        self.frame_size = int(sample_rate / frame_rate)

        # Load manifest
        with open(manifest_path) as f:
            self.manifest = json.load(f)

        # Filter by duration
        self.manifest = [
            item for item in self.manifest
            if item["duration"] <= max_duration_sec
        ]

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.manifest[idx]

        # Load stereo audio
        audio_path = self.audio_dir / item["path"]
        audio, sr = sf.read(audio_path)

        if sr != self.sample_rate:
            # Resample if needed
            import librosa
            audio = librosa.resample(audio.T, orig_sr=sr, target_sr=self.sample_rate).T

        # Split channels
        model_audio = audio[:, 0]  # Left channel
        user_audio = audio[:, 1]   # Right channel

        # Pad to max duration
        max_samples = int(self.max_duration_sec * self.sample_rate)
        if len(model_audio) < max_samples:
            model_audio = np.pad(model_audio, (0, max_samples - len(model_audio)))
            user_audio = np.pad(user_audio, (0, max_samples - len(user_audio)))
        else:
            model_audio = model_audio[:max_samples]
            user_audio = user_audio[:max_samples]

        # Convert to tensors
        model_audio = torch.tensor(model_audio, dtype=torch.float32)
        user_audio = torch.tensor(user_audio, dtype=torch.float32)

        # Encode with Mimi
        with torch.no_grad():
            model_codes = self.mimi.encode(model_audio.unsqueeze(0).unsqueeze(0))
            user_codes = self.mimi.encode(user_audio.unsqueeze(0).unsqueeze(0))

        return {
            "model_codes": model_codes.squeeze(0),  # [K, T]
            "user_codes": user_codes.squeeze(0),    # [K, T]
            "tool_type": item["tool_type"],
        }


def collate_fn(batch):
    """Collate function for DataLoader."""
    model_codes = torch.stack([item["model_codes"] for item in batch])
    user_codes = torch.stack([item["user_codes"] for item in batch])

    return {
        "model_codes": model_codes,
        "user_codes": user_codes,
        "tool_types": [item["tool_type"] for item in batch],
    }


def train_epoch(
    model: LMModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    config: Dict[str, Any],
):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(pbar):
        model_codes = batch["model_codes"].to(device)
        user_codes = batch["user_codes"].to(device)

        B, K, T = model_codes.shape

        # Combine codes for training (text + model audio + user audio)
        # PersonaPlex expects: [B, 17, T] = [text, model_audio_8, user_audio_8]
        # For training, we provide targets for text (k=0) and model audio (k=1..8)

        # Create combined input
        # Using model codes as ground truth for supervised learning
        codes = torch.cat([
            torch.zeros(B, 1, T, dtype=torch.long, device=device),  # Text placeholder
            model_codes,  # Model audio codes
            user_codes,   # User audio codes
        ], dim=1)

        # Forward pass
        output = model.forward_train(codes)

        # Compute loss
        # output.logits: [B, dep_q, T, card] - audio logits
        # output.text_logits: [B, 1, T, text_card] - text logits

        # Audio loss
        audio_targets = model_codes[:, :model.dep_q]  # First dep_q codebooks
        audio_logits = output.logits
        audio_mask = output.mask

        audio_loss = nn.functional.cross_entropy(
            audio_logits.reshape(-1, audio_logits.size(-1)),
            audio_targets.reshape(-1),
            ignore_index=-100,
            reduction='none'
        )
        audio_loss = (audio_loss * audio_mask.reshape(-1).float()).sum() / audio_mask.sum()

        # Text loss (if text targets available)
        # For now, focus on audio generation

        loss = audio_loss

        # Backward pass
        loss = loss / config["training"]["gradient_accumulation_steps"]
        loss.backward()

        if (batch_idx + 1) % config["training"]["gradient_accumulation_steps"] == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * config["training"]["gradient_accumulation_steps"]
        num_batches += 1

        pbar.set_postfix({"loss": total_loss / num_batches})

    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(config["compute"]["device"])

    # Create output directory
    output_dir = Path(config["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load models
    print("Loading Mimi...")
    mimi_weight = config["moshi_paths"].get("mimi_weight")
    if mimi_weight is None:
        mimi_weight = hf_hub_download(
            config["moshi_paths"]["hf_repo_id"],
            loaders.MIMI_NAME
        )
    mimi = loaders.get_mimi(mimi_weight, device)

    print("Loading PersonaPlex LM...")
    moshi_weight = config["moshi_paths"].get("moshi_weight")
    if moshi_weight is None:
        moshi_weight = hf_hub_download(
            config["moshi_paths"]["hf_repo_id"],
            loaders.MOSHI_NAME
        )
    model = loaders.get_moshi_lm(moshi_weight, device=device)

    # Apply LoRA if enabled
    if config["lora"]["enable"]:
        print("Applying LoRA...")
        try:
            from peft import LoraConfig, get_peft_model

            lora_config = LoraConfig(
                r=config["lora"]["rank"],
                lora_alpha=config["lora"]["rank"] * config["lora"]["scaling"],
                target_modules=config["lora"]["target_modules"],
                lora_dropout=config["lora"]["dropout"],
                bias="none",
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()
        except ImportError:
            print("Warning: PEFT not installed. Training full model.")

    model.train()

    # Create dataset and dataloader
    print("Loading dataset...")
    dataset = ToolCallingDataset(
        manifest_path=config["data"]["train_manifest"],
        audio_dir=config["data"]["audio_dir"],
        mimi_model=mimi,
        max_duration_sec=config["training"]["duration_sec"],
        sample_rate=config["training"]["sample_rate"],
        frame_rate=config["training"]["frame_rate"],
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["compute"]["num_workers"],
        pin_memory=config["compute"]["pin_memory"],
        collate_fn=collate_fn,
    )

    # Optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    num_training_steps = config["training"]["max_steps"]
    warmup_steps = config["training"]["warmup_steps"]

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_training_steps - warmup_steps,
    )

    # Training loop
    print("Starting training...")
    global_step = 0
    epoch = 0

    while global_step < num_training_steps:
        loss = train_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epoch=epoch,
            config=config,
        )

        print(f"Epoch {epoch} - Loss: {loss:.4f}")

        # Save checkpoint
        if (epoch + 1) % 5 == 0:
            checkpoint_path = output_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": loss,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")

        epoch += 1
        global_step += len(dataloader)

    # Save final model
    final_path = output_dir / "final_model.pt"
    torch.save(model.state_dict(), final_path)
    print(f"Training complete. Final model saved to {final_path}")


if __name__ == "__main__":
    main()
```

---

## 7. Phase 3: Full Integration

### Final Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Production Tool-Calling System                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌─────────────────────┐                                                    │
│  │   User Microphone   │                                                    │
│  └─────────────────────┘                                                    │
│            │                                                                 │
│            ▼                                                                 │
│  ┌─────────────────────┐     ┌─────────────────────┐                       │
│  │   Opus Encoder      │────►│   Mimi Encoder      │                       │
│  └─────────────────────┘     └─────────────────────┘                       │
│                                       │                                     │
│                                       ▼                                     │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                                                                       │  │
│  │                   Fine-Tuned PersonaPlex (7B)                        │  │
│  │                                                                       │  │
│  │   Features learned:                                                   │  │
│  │   - Recognize tool-worthy queries                                    │  │
│  │   - Output natural pause phrases ("Let me check...")                 │  │
│  │   - Generate silence during tool execution                           │  │
│  │   - Seamlessly incorporate tool results                              │  │
│  │                                                                       │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│            │                              │                                 │
│            │ Text Tokens                  │ Audio Tokens                   │
│            ▼                              ▼                                 │
│  ┌─────────────────────┐     ┌─────────────────────┐                       │
│  │  Tool Classifier    │     │   Mimi Decoder      │                       │
│  │  (Learned/Keyword)  │     └─────────────────────┘                       │
│  └─────────────────────┘              │                                    │
│            │                          │                                    │
│            │ Tool Detected?           │                                    │
│            │                          ▼                                    │
│            │               ┌─────────────────────┐                         │
│            │               │   Opus Decoder      │                         │
│            │               └─────────────────────┘                         │
│            │                          │                                    │
│    Yes     │     No                   │                                    │
│            ▼                          ▼                                    │
│  ┌─────────────────────┐     ┌─────────────────────┐                       │
│  │  Tool Executor      │     │   Speaker Output    │                       │
│  │  - Weather API      │     └─────────────────────┘                       │
│  │  - Search API       │                                                   │
│  │  - Calendar API     │                                                   │
│  │  - Reminder System  │                                                   │
│  └─────────────────────┘                                                   │
│            │                                                                │
│            │ Result                                                        │
│            ▼                                                                │
│  ┌─────────────────────┐                                                   │
│  │  Inject to Context  │──────────────────────────────────┐               │
│  │  (via text prompt)  │                                   │               │
│  └─────────────────────┘                                   │               │
│                                                            │               │
│  ┌─────────────────────────────────────────────────────────┘               │
│  │                                                                         │
│  │  Model continues with tool result in context                           │
│  │                                                                         │
└──┴─────────────────────────────────────────────────────────────────────────┘
```

### Integration Code

**File:** `moshi/moshi/server_with_tools.py`

See complete implementation in Appendix section below.

---

## 8. Data Generation Pipeline

### Required Tools

| Tool | Purpose | Cost |
|------|---------|------|
| **TTS Engine** | Generate synthetic speech | $0.01-0.10/minute |
| **Compute** | GPU for training | $2-3/hour (A100) |
| **Storage** | Training data | ~10GB for 1000 examples |

### Recommended TTS Options

1. **Coqui TTS** (Free, Open Source)
   - Good quality
   - Many voices available
   - Local execution

2. **ElevenLabs** (Paid, High Quality)
   - Very natural voices
   - Voice cloning available
   - ~$0.30/1000 characters

3. **OpenAI TTS** (Paid)
   - Good quality
   - Simple API
   - ~$0.015/1000 characters

### Data Generation Commands

```bash
# 1. Install dependencies
pip install soundfile numpy pyyaml tqdm

# 2. Set up TTS (example with Coqui)
pip install TTS

# 3. Generate training data
python tools/data_generation/generate_training_data.py \
    --output-dir ./training_data \
    --num-tool-examples 1000 \
    --num-non-tool-examples 500 \
    --tts-engine coqui \
    --model-voice "tts_models/en/ljspeech/tacotron2-DDC" \
    --user-voices "voice1,voice2,voice3"

# 4. Verify data
python tools/data_generation/verify_dataset.py ./training_data/manifest.json
```

### Dataset Statistics Target

| Category | Count | Purpose |
|----------|-------|---------|
| Weather calls | 300 | Tool calling |
| Search calls | 400 | Tool calling |
| Reminder calls | 200 | Tool calling |
| Calendar calls | 100 | Tool calling |
| No tool needed | 500 | Negative examples |
| **Total** | **1500** | MVP dataset |

---

## 9. Training Infrastructure

### Hardware Requirements

| Configuration | VRAM | Training Time | Cost |
|---------------|------|---------------|------|
| RTX 4090 (24GB) | 24GB | ~24-48 hours | ~$50-100 |
| A100 (40GB) | 40GB | ~12-24 hours | ~$50-100 |
| A100 (80GB) | 80GB | ~8-16 hours | ~$80-160 |

### Training Commands

```bash
# 1. Install training dependencies
pip install peft accelerate transformers

# 2. Configure training
cp training/tool_calling_config.yaml my_config.yaml
# Edit my_config.yaml with your paths

# 3. Start training
CUDA_VISIBLE_DEVICES=0 python training/train_tool_calling.py \
    --config my_config.yaml

# 4. Monitor training (optional)
tensorboard --logdir outputs/tool_calling_v1/logs

# 5. Evaluate checkpoint
python training/evaluate.py \
    --checkpoint outputs/tool_calling_v1/checkpoint_epoch_10.pt \
    --test-manifest training_data/test_manifest.json
```

### Checkpointing Strategy

```
outputs/tool_calling_v1/
├── checkpoint_step_500.pt
├── checkpoint_step_1000.pt
├── checkpoint_step_1500.pt
├── ...
├── checkpoint_best.pt      # Lowest validation loss
├── final_model.pt          # Final model
├── lora_weights.pt         # LoRA weights only (if using LoRA)
└── logs/
    └── events.out.tfevents.*
```

---

## 10. Testing and Evaluation

### Test Cases

#### Unit Tests

```python
# tests/test_tool_classifier.py

def test_weather_detection():
    classifier = KeywordToolClassifier()

    # Should detect
    for token in "What's the weather in Tokyo?".split():
        result = classifier.add_token(token)
    assert result is not None
    assert result.tool_type == ToolType.WEATHER
    assert result.parameters.get("location") == "Tokyo"

def test_no_false_positives():
    classifier = KeywordToolClassifier()

    # Should NOT detect
    for token in "Tell me a joke about the weather.".split():
        result = classifier.add_token(token)
    assert result is None  # Jokes don't need tools
```

#### Integration Tests

```python
# tests/test_integration.py

async def test_full_pipeline():
    # Load models
    mimi = loaders.get_mimi(...)
    lm_gen = LMGenWithTools(...)

    # Create test audio
    test_audio = synthesize("What's the weather in Paris?")
    codes = mimi.encode(test_audio)

    # Run generation
    results = []
    for c in range(codes.shape[-1]):
        result = lm_gen.step_with_tools(codes[:, :, c:c+1])
        if result.tool_detection:
            tool_result = await lm_gen.execute_tool(result.tool_detection)
            results.append(tool_result)

    # Verify tool was called
    assert len(results) > 0
    assert results[0].tool_type == "weather"
```

### Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Tool Detection Accuracy** | Correctly identifies when tools needed | >90% |
| **False Positive Rate** | Incorrectly triggers tools | <5% |
| **Parameter Extraction** | Correctly extracts tool params | >80% |
| **Response Latency** | Time from query to response | <2s |
| **Audio Quality** | MOS score of generated audio | >3.5 |

### Evaluation Commands

```bash
# Run evaluation suite
python evaluation/run_eval.py \
    --model-path outputs/tool_calling_v1/final_model.pt \
    --test-set evaluation/test_cases.json \
    --output-dir evaluation/results

# Generate evaluation report
python evaluation/generate_report.py \
    --results-dir evaluation/results \
    --output evaluation/report.html
```

---

## 11. Appendix: Code Templates

### A. Complete Server with Tools

**File:** `moshi/moshi/server_with_tools.py`

```python
"""
PersonaPlex server with integrated tool calling.

Usage:
    python -m moshi.server_with_tools --ssl /path/to/ssl
"""

# [Full implementation combining all components]
# See Phase 1 and Phase 3 code sections above

# Key additions to server.py:
# 1. Import LMGenWithTools
# 2. Initialize ToolExecutor with API keys
# 3. Replace opus_loop with opus_loop_with_tools
# 4. Add tool result formatting and injection
```

### B. Tool API Configurations

**File:** `moshi/moshi/tools/config.py`

```python
"""Tool API configuration."""

TOOL_CONFIGS = {
    "weather": {
        "provider": "openweathermap",  # or "weatherapi", "tomorrow.io"
        "api_key_env": "OPENWEATHER_API_KEY",
        "base_url": "https://api.openweathermap.org/data/2.5/weather",
    },
    "search": {
        "provider": "brave",  # or "google", "serper"
        "api_key_env": "BRAVE_API_KEY",
        "base_url": "https://api.search.brave.com/res/v1/web/search",
    },
    "calendar": {
        "provider": "google",
        "credentials_path": "~/.config/personaplex/google_credentials.json",
    },
}
```

### C. Environment Setup Script

**File:** `scripts/setup_tools.sh`

```bash
#!/bin/bash

# Setup script for PersonaPlex tool calling

echo "Setting up PersonaPlex tool calling environment..."

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install base dependencies
pip install -e moshi/.

# Install tool calling dependencies
pip install aiohttp pyyaml

# Install training dependencies (optional)
pip install peft accelerate transformers soundfile

# Install TTS for data generation (optional)
pip install TTS

# Create config directory
mkdir -p ~/.config/personaplex

# Create API key template
cat > ~/.config/personaplex/api_keys.env << EOF
# Tool API Keys
OPENWEATHER_API_KEY=your_key_here
BRAVE_API_KEY=your_key_here
EOF

echo "Setup complete!"
echo "Edit ~/.config/personaplex/api_keys.env with your API keys"
```

---

## Summary: Implementation Checklist

### Phase 1: Inference-Time Detection (Week 1-2)
- [ ] Create `moshi/moshi/tools/` directory
- [ ] Implement `classifier.py` with KeywordToolClassifier
- [ ] Implement `executor.py` with tool execution
- [ ] Create `lm_with_tools.py` extending LMGen
- [ ] Modify `server.py` to use tool-aware generation
- [ ] Test with weather queries
- [ ] Test with search queries
- [ ] Test false positive rate

### Phase 2: Fine-Tuning (Week 3-4)
- [ ] Set up TTS engine
- [ ] Generate 1000+ synthetic examples
- [ ] Create training configuration
- [ ] Run LoRA fine-tuning
- [ ] Evaluate checkpoint quality
- [ ] Test natural pause behavior
- [ ] Iterate on data/training

### Phase 3: Integration (Week 5-6)
- [ ] Combine classifier + fine-tuned model
- [ ] Implement tool result injection
- [ ] Add real API integrations
- [ ] Performance optimization
- [ ] Production testing
- [ ] Documentation

---

## Questions?

If you encounter issues during implementation, check:

1. **Model loading errors**: Ensure HF token is set and model weights are downloaded
2. **CUDA OOM**: Reduce batch size or use INT8 quantization (`--load-in-8bit`)
3. **Audio quality issues**: Check sample rate consistency (24kHz)
4. **Tool detection failures**: Adjust confidence thresholds or add more keywords

For additional support, refer to:
- [Kyutai Moshi Repository](https://github.com/kyutai-labs/moshi)
- [NVIDIA PersonaPlex Paper](https://research.nvidia.com/labs/adlr/personaplex/)
- [Moshi Fine-tuning Guide](https://github.com/kyutai-labs/moshi-finetune)
