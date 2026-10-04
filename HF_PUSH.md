# Push to Hugging Face (NaTo1000)

The full MCP suite lives on GitHub:
https://github.com/NaTo1000/ai-ml-mcp-servers

This environment cannot write to Hugging Face without your token.

## One-time setup

1. Create a write token: https://huggingface.co/settings/tokens
2. Add it as a GitHub Actions secret named `HF_TOKEN`:
   https://github.com/NaTo1000/ai-ml-mcp-servers/settings/secrets/actions
3. Run the workflow **Push suite to Hugging Face** (workflow_dispatch),
   or push any non-markdown change to `main`.

Target: https://huggingface.co/spaces/NaTo1000/ai-ml-mcp-servers

## Local push

```bash
export HF_TOKEN=hf_...
python scripts/push_to_hf.py
```

Optional:

```bash
HF_REPO_TYPE=dataset HF_REPO_ID=NaTo1000/ai-ml-mcp-servers python scripts/push_to_hf.py
```
