"""
Gradio MCP Space entry point for Hugging Face.
Exposes a simple demo + full MCP tool surface for the suite.
Deploy as Space SDK=Gradio with mcp_server=True.
"""

from __future__ import annotations

import gradio as gr

def suite_info() -> str:
    """Return the full AI/ML MCP tool-set catalog summary."""
    return """# AI/ML MCP Servers by NaTo1000

Full production suite of Model Context Protocol servers for every major AI/ML build type.

## Available Servers (entry points)
- mcp-nlp-embed / mcp-nlp-text
- mcp-vector-chroma / mcp-vector-faiss
- mcp-cv-vision / mcp-cv-ocr
- mcp-mm-vlm
- mcp-audio-speech
- mcp-infer-local / mcp-infer-api
- mcp-train-hf
- mcp-hf-hub
- mcp-data-prep
- mcp-agent-tools
- mcp-metrics
- mcp-tabular
- mcp-diffusion
- mcp-code-intel
- mcp-timeseries
- mcp-graph
- mcp-rl

See TOOLSETS.md and README.md for the complete catalog and recommended combinations by build type.

GitHub: https://github.com/NaTo1000/ai-ml-mcp-servers
Author: NaTo1000 · BPB BLUEPRINTBOT PTY LTD · Melbourne · infinite2025.com
"""

def list_toolsets() -> str:
    """List all tool-set categories."""
    return """1. Core Infrastructure & Model Hub
2. Vector Stores & RAG
3. NLP & Text Intelligence
4. Computer Vision
5. Multimodal (Vision-Language)
6. Audio & Speech
7. Training / Fine-Tuning / PEFT
8. Data Engineering
9. Evaluation & Metrics
10. Agents & Orchestration
11. Tabular / Classic ML
12. Generative / Diffusion
13. Code Intelligence
14. Time-Series
15. Graph / Knowledge
16. Reinforcement Learning
"""

demo = gr.Interface(
    fn=suite_info,
    inputs=[],
    outputs=gr.Markdown(),
    title="AI/ML MCP Servers — NaTo1000",
    description="Complete MCP tool-set suite for all AI/ML build types. Clone the GitHub repo or run the individual servers locally.",
    examples=None,
)

if __name__ == "__main__":
    demo.launch(mcp_server=True, share=False)
