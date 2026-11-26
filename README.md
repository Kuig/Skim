# Skim

## Overview

Skim condenses a Markdown or plain-text document by **selecting** parts of the original (sentences, list items, code blocks, tables) instead of rewriting them. No generative model is involved: the only model is an embedding model (bge-m3, EmbeddingGemma or similar) served by Ollama through [UnifiedAiClient](https://github.com/Kuig/UnifiedAiClient).

Every run of cut text is replaced by a marker such as `[…#12 · 3 sentences · ~85 tok]`, which can be expanded back to the original text.

**Declared limit.** Dense embeddings capture what a passage is about better than its exact content (numbers, negations, exceptions). Skim guarantees semantic coverage and topical adherence, not informational fidelity: the markers and their residual scores show where something was lost, so it can be recovered.

> Skim is in early development: the library, CLI, MCP server and GUI are being built.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements_dev.txt
```

`numpy` is an optional accelerator (extra `numpy`) and Streamlit is needed only for the GUI (extra `gui`).

## Configuration

Copy `config.json.example` to `config.json` and adjust it; every key has a default, so the file is optional.

## Usage

Coming soon.

## Architecture

Coming soon.
