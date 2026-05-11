"""LangGraph state machine for multi-agent hateful-meme detection.

Pipeline (DL-compliant, 2-agent):
    run_agents (A: LoRA Qwen2-VL, D: CLIP FIM)
        -> judge (deterministic weighted ensemble + LLM-generated explanation)
        -> END

Removed agents:
  - Agent B (RoBERTa text-only): grid search showed w_B = 0 optimal. Text-only
    models fail on Hateful Memes because the task requires cross-modal understanding.
  - Agent C (RAG+LLM): grid search showed w_C = 0 optimal. LLM reasoning over
    a small knowledge base did not add discriminative signal.

Kept agents:
  - Agent A (LoRA fine-tuned Qwen2-VL): AUROC 0.7901 on dev — strongest signal.
  - Agent D (CLIP FIM): cross-modal Feature Interaction Matrix, complementary to A.
"""
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END


class AgentState(TypedDict):
    meme_id: int | str
    img_path: str
    text: str
    label: Optional[int]
    score_A: Optional[float]
    verdict_A: Optional[str]
    reasoning_A: Optional[str]
    score_D: Optional[float]
    verdict_D: Optional[str]
    reasoning_D: Optional[str]
    final_score: Optional[float]
    final_verdict: Optional[str]
    confidence: Optional[float]
    reasoning: Optional[str]
    loop_count: int


def build_graph(trained_tool, llm_client, clip_tool=None,
                # Legacy params — kept for backward-compat, ignored
                ocr_fn=None, hate_tool=None, rag_tool=None):
    """Build and compile the 2-agent LangGraph pipeline (A + D)."""
    from multi_agent.agents import run_agent_a, run_agent_d
    from multi_agent.judge import run_judge

    def node_run_agents(state: AgentState) -> dict:
        updates = {}
        updates.update(run_agent_a(state, trained_tool, llm_client))
        if clip_tool is not None:
            updates.update(run_agent_d(state, clip_tool))
        return updates

    def node_judge(state: AgentState) -> dict:
        return run_judge(state, llm_client)

    graph = StateGraph(AgentState)
    graph.add_node('run_agents', node_run_agents)
    graph.add_node('judge', node_judge)

    graph.set_entry_point('run_agents')
    graph.add_edge('run_agents', 'judge')
    graph.add_edge('judge', END)

    return graph.compile()


def run_pipeline(
    meme_id: int | str,
    img_path: str,
    text: str,
    label: Optional[int],
    trained_tool,
    llm_client,
    clip_tool=None,
    # Legacy params — ignored
    ocr_fn=None, hate_tool=None, rag_tool=None,
    app=None,
) -> dict:
    """Run the multi-agent pipeline for a single meme. Returns the final state."""
    if app is None:
        app = build_graph(trained_tool, llm_client, clip_tool)

    initial_state: AgentState = {
        'meme_id': meme_id,
        'img_path': img_path,
        'text': text,
        'label': label,
        'score_A': None, 'verdict_A': None, 'reasoning_A': None,
        'score_D': None, 'verdict_D': None, 'reasoning_D': None,
        'final_score': None, 'final_verdict': None,
        'confidence': None, 'reasoning': None,
        'loop_count': 0,
    }

    final_state = app.invoke(initial_state)
    return dict(final_state)
