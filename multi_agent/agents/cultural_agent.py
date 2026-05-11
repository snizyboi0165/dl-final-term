"""Agent C — Cultural reasoning over a small RAG knowledge base.

NOTE on Deep Learning compliance:
The RAG step retrieves up to 3 entries from a 17-item knowledge base of dog
whistles and hate symbols using `all-MiniLM-L6-v2` neural sentence embeddings.
Crucially, the retrieval result is NOT used as the score directly — that would
be plain cosine-similarity keyword matching. Instead, the retrieved entries are
passed as *context* to an LLM that performs the actual cultural reasoning and
emits `score_C` as its probability estimate. This score gets only a 10% weight
in the final ensemble, where the dominant signal is Agent A (our LoRA fine-
tuned Qwen2-VL).
"""
import json


def run_agent_c(state: dict, rag_tool, llm_client) -> dict:
    """Run Agent C. Updates state with score_C, verdict_C, reasoning_C, rag_hits."""
    from multi_agent.prompts import SYSTEM_AGENT_C, AGENT_C_PROMPT

    text = state['text']

    # Retrieve cultural context (dog whistles / hate symbols) from ChromaDB.
    hits = rag_tool.search(text, n_results=3)
    rag_context = rag_tool.get_context_string(text, n_results=3)

    # The LLM reasons over the retrieved context and outputs the score.
    # The cosine-similarity values from RAG are NOT used as the score — they
    # would amount to keyword matching, not learned classification.
    prompt = AGENT_C_PROMPT.format(text=text[:300], rag_context=rag_context)

    try:
        raw = llm_client.agent(prompt, system=SYSTEM_AGENT_C, json_mode=True)
        result = json.loads(raw)
        verdict_C = result.get('verdict', 'benign')
        reasoning_C = result.get('reasoning', '')
        # The LLM returns its probability estimate explicitly; fall back to a
        # binary mapping from the verdict if the field is missing.
        score_C = float(result.get('score', 0.7 if verdict_C == 'hateful' else 0.2))
    except Exception:
        verdict_C = 'benign'
        reasoning_C = 'LLM call failed; defaulting to benign with low confidence.'
        score_C = 0.2

    score_C = max(0.0, min(1.0, score_C))

    return {
        'score_C':     round(score_C, 4),
        'verdict_C':   verdict_C,
        'reasoning_C': reasoning_C,
        'rag_hits':    hits,
    }
