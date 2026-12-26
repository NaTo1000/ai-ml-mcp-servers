# Complete AI/ML MCP Tool-Set Catalog (Expanded)

**Author:** NaTo1000 · BPB BLUEPRINTBOT PTY LTD · Melbourne  
**Repo:** https://github.com/NaTo1000/ai-ml-mcp-servers  
**HF Target:** https://huggingface.co/spaces/NaTo1000/ai-ml-mcp-servers (or model/dataset)  
**Status:** Production-ready FastMCP servers + Gradio MCP Space support

This is the full categorized list of tool sets covering **every major AI/ML build type**.  
Each set is implemented (or stubbed for immediate extension) as a standalone FastMCP server (stdio / HTTP) and can be exposed via Gradio MCP on Hugging Face Spaces (`demo.launch(mcp_server=True)`).

---

## 1. Core Infrastructure & Model Hub
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Hugging Face Hub** | `mcp-hf-hub` | search_models, search_datasets, get_model_info, list_spaces, download_model, whoami, list_files, get_dataset_info |
| **Local Inference** | `mcp-infer-local` | load_model, generate, chat, list_loaded_models, unload_model, estimate_memory |
| **API / Cloud Inference** | `mcp-infer-api` | openai_chat, hf_inference, generic_http_infer, list_providers |
| **Embeddings** | `mcp-nlp-embed` | embed_text, batch_embed, cosine_similarity, semantic_search, list_embedding_models |

**Best for:** Any agent needing models, datasets, or generation.

---

## 2. Vector Stores & RAG
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Chroma** | `mcp-vector-chroma` | create_collection, add_documents, query_collection, list_collections, delete_collection, update_documents, get_collection_stats |
| **FAISS** | `mcp-vector-faiss` | create_index, add_vectors, search, save_index, load_index, index_info |

**Best for:** RAG, knowledge bases, semantic memory, hybrid search.

---

## 3. NLP & Text Intelligence
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Text Analysis** | `mcp-nlp-text` | classify_text, extract_entities, sentiment_analysis, summarize, extract_keywords, translate, zero_shot_classify |
| **Embeddings** | `mcp-nlp-embed` | (see Core) |

**Best for:** Classification, NER, summarization, translation, prompt engineering pipelines.

---

## 4. Computer Vision
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Vision Models** | `mcp-cv-vision` | classify_image, detect_objects, caption_image, zero_shot_classify, segment_image, feature_extract |
| **OCR & Documents** | `mcp-cv-ocr` | ocr_image, ocr_pdf_page, extract_text_blocks, table_extract |

**Best for:** Image classification, detection, document AI, layout analysis.

---

## 5. Multimodal (Vision-Language)
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **VLM** | `mcp-mm-vlm` | image_qa, describe_scene, vlm_query, visual_grounding |

**Best for:** Image+text agents, VQA, scene understanding, multimodal RAG.

---

## 6. Audio & Speech
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Speech (Whisper)** | `mcp-audio-speech` | transcribe, detect_language, list_whisper_models, transcribe_timestamps, align_audio |

**Best for:** Voice agents, meeting transcription, multilingual STT, audio RAG.

---

## 7. Training, Fine-Tuning & PEFT
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **HF Training / LoRA** | `mcp-train-hf` | create_lora_config, prepare_sft_dataset, estimate_train_memory, merge_lora_adapter, list_peft_methods, get_trainer_template |

**Best for:** SFT, LoRA/QLoRA, PEFT, continued pre-training workflows.

---

## 8. Data Engineering & ETL
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Dataset Prep** | `mcp-data-prep` | load_dataset, split_dataset, list_loaded, filter_dataset, map_dataset, push_to_hub |

**Best for:** Loading, cleaning, splitting, feature mapping, Hub upload.

---

## 9. Evaluation, Metrics & Benchmarking
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Metrics** | `mcp-metrics` | compute_accuracy, compute_bleu, compute_rouge, classification_report_simple, measure_latency, compute_f1, compute_perplexity |

**Best for:** Model evaluation, leaderboards, latency/throughput tracking.

---

## 10. Agents & Orchestration
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Agent Primitives** | `mcp-agent-tools` | memory_write, memory_read, memory_list, add_note, list_notes, clear_memory, tool_trace |

**Best for:** Persistent memory, tool tracing, multi-step agents, NATO1000 specialist routing.

---

## 11. Tabular / Classic ML
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Tabular ML** | `mcp-tabular` | load_csv, describe_data, train_classifier, train_regressor, predict, feature_importance, cross_validate |

**Best for:** AutoML-style tabular pipelines, feature analysis, classic ML.

---

## 12. Generative / Diffusion
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Diffusion** | `mcp-diffusion` | list_diffusers, text2img_info, img2img_info, estimate_vram, pipeline_template |

**Best for:** Image generation planning, VRAM estimation, Diffusers pipelines.

---

## 13. Code Intelligence
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Code Intel** | `mcp-code-intel` | embed_code, semantic_code_search, summarize_function, detect_language, extract_imports |

**Best for:** Code search, documentation agents, language detection, repo analysis.

---

## 14. Time-Series & Forecasting
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Time-Series** | `mcp-timeseries` | load_series, forecast_naive, rolling_stats, detect_anomalies, resample |

**Best for:** Forecasting, anomaly detection, signal processing, rolling features.

---

## 15. Graph / Knowledge Graphs
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Graph Tools** | `mcp-graph` | create_graph, add_nodes, add_edges, query_neighbors, shortest_path, export_graph |

**Best for:** Knowledge graphs, entity linking, path reasoning, graph RAG.

---

## 16. Reinforcement Learning
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **RL Helpers** | `mcp-rl` | list_gym_envs, env_info, create_rollout_template, compute_returns, policy_eval_template |

**Best for:** Gymnasium environments, rollout helpers, policy evaluation.

---

## 17. Explainability & Interpretability (XAI)
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **XAI Tools** | `mcp-xai` | feature_importance_summary, shap_stub, lime_stub, attention_viz_stub, model_card_explain |

**Best for:** Model interpretability, fairness checks, debugging predictions.

---

## 18. Recommendation Systems
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **Recsys Helpers** | `mcp-recsys` | collaborative_filter_stub, content_based_stub, ranking_metrics, candidate_generation |

**Best for:** Ranking, retrieval, personalization pipelines.

---

## 19. MLOps, Experiment Tracking & Governance
| Server | Entry Point | Key Tools |
|--------|-------------|-----------|
| **MLOps / Audit** | `mcp-mlops` | experiment_log_stub, artifact_register, run_compare, reproducibility_manifest, audit_event |

**Best for:** Tracking, provenance, audit logs, NATO1000-style governance.

---

## 20. Supporting / Cross-Cutting (Recommended)
- Official MCP reference: Filesystem, Git, GitHub, Postgres, Time, Memory, Fetch, Sequential Thinking
- Browser automation (Playwright), web search, Slack, Notion, Sentry, Docker, Kubernetes, AWS/Azure
- Official Hugging Face MCP: https://huggingface.co/mcp

---

## Recommended Combinations by Build Type

| Build Type | Recommended Servers |
|------------|---------------------|
| **RAG / Knowledge Base** | mcp-nlp-embed + mcp-vector-chroma (or faiss) + mcp-hf-hub + mcp-data-prep + mcp-agent-tools |
| **Chat / Local LLM** | mcp-infer-local + mcp-agent-tools + mcp-hf-hub |
| **Cloud Agent** | mcp-infer-api + mcp-agent-tools + mcp-hf-hub |
| **Fine-Tune / LoRA / PEFT** | mcp-train-hf + mcp-data-prep + mcp-metrics + mcp-hf-hub |
| **Computer Vision App** | mcp-cv-vision + mcp-cv-ocr + mcp-mm-vlm |
| **Speech / Voice Agent** | mcp-audio-speech + mcp-infer-api |
| **Multimodal Agent** | mcp-mm-vlm + mcp-cv-vision + mcp-nlp-text + mcp-agent-tools |
| **Tabular / AutoML** | mcp-tabular + mcp-data-prep + mcp-metrics |
| **Image Generation** | mcp-diffusion + mcp-hf-hub + mcp-cv-vision |
| **Code Assistant** | mcp-code-intel + mcp-nlp-embed + mcp-infer-local + official GitHub MCP |
| **Time-Series Forecasting** | mcp-timeseries + mcp-tabular + mcp-metrics |
| **Knowledge Graph RAG** | mcp-graph + mcp-vector-chroma + mcp-nlp-embed |
| **RL / Agents** | mcp-rl + mcp-agent-tools + mcp-metrics |
| **Explainable AI** | mcp-xai + mcp-metrics + mcp-tabular |
| **Recommendation System** | mcp-recsys + mcp-nlp-embed + mcp-vector-chroma |
| **Full MLOps Loop** | All of the above + official GitHub / Filesystem / Postgres / Docker MCP servers + mcp-mlops |

---

## Installation & Run

```bash
git clone https://github.com/NaTo1000/ai-ml-mcp-servers.git
cd ai-ml-mcp-servers
pip install -e ".[full]"

# Run any server (stdio)
mcp-nlp-embed
mcp-vector-chroma
mcp-cv-vision
# ... see pyproject.toml [project.scripts]
```

Claude Desktop / Cursor / VS Code → see `configs/claude_desktop_config.example.json`

---

## Push to Hugging Face under NaTo1000

```bash
pip install huggingface_hub
huggingface-cli login          # write-scoped token
export HF_TOKEN=hf_...
python scripts/push_to_hf.py   # creates/updates NaTo1000/ai-ml-mcp-servers (Space by default)
```

Or:

```bash
HF_REPO_ID=NaTo1000/ai-ml-mcp-servers HF_REPO_TYPE=space python scripts/push_to_hf.py
```

For a Gradio Space with the official MCP badge, use `app.py` + `requirements-space.txt` and set the Space SDK to Gradio.

Compatible with the official Hugging Face MCP server: https://huggingface.co/mcp

---

**License:** MIT  
**Maintainer:** NaTo1000 · infinite2025.com  
**Updated:** 2026-12-26
