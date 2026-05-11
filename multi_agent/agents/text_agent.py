"""Agent B — Text/OCR: EasyOCR + hate classifier + gpt-4o-mini reasoning."""
import json

def run_agent_b(state: dict, ocr_tool_fn, hate_tool, llm_client) -> dict:
    """
    Run Agent B. Updates state with score_B, verdict_B, reasoning_B.

    Args:
        state: current AgentState dict
        ocr_tool_fn: callable extract_text(img_path) -> str
        hate_tool: HateClassifierTool instance
        llm_client: GitHubModelsClient instance
    """
    from multi_agent.prompts import SYSTEM_AGENT_B, AGENT_B_PROMPT

    img_path = state['img_path']
    text = state['text']

    # Extract text via OCR
    ocr_text = ocr_tool_fn(img_path)

    # Combined text for classifier
    combined = f"{text} {ocr_text}".strip()
    clf_result = hate_tool.classify(combined)
    score_B = clf_result['score']

    # LLM reasoning
    prompt = AGENT_B_PROMPT.format(
        text=text[:300],
        ocr_text=ocr_text[:300] if ocr_text else 'No additional text detected',
        score_B=score_B,
    )
    try:
        raw = llm_client.agent(prompt, system=SYSTEM_AGENT_B, json_mode=True)
        result = json.loads(raw)
        verdict_B = result.get('verdict', 'benign')
        reasoning_B = result.get('reasoning', '')
    except Exception:
        verdict_B = 'hate' if score_B >= 0.5 else 'benign'
        reasoning_B = f'Classifier score: {score_B:.4f}'

    return {'score_B': score_B, 'verdict_B': verdict_B, 'reasoning_B': reasoning_B}
