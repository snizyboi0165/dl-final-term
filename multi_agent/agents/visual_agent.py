"""Agent A — Visual: trained model score + gpt-4o-mini reasoning."""
import json


def run_agent_a(state: dict, trained_tool, llm_client) -> dict:
    """Run Agent A. Updates state with score_A, verdict_A, reasoning_A."""
    from multi_agent.prompts import SYSTEM_AGENT_A, AGENT_A_PROMPT

    img_path = state['img_path']
    text = state['text']

    pred = trained_tool.predict(img_path, text)
    score_A = pred['score']

    prompt = AGENT_A_PROMPT.format(text=text[:300], score_A=score_A)
    try:
        raw = llm_client.agent(prompt, system=SYSTEM_AGENT_A, json_mode=True)
        result = json.loads(raw)
        verdict_A = result.get('verdict', 'benign')
        reasoning_A = result.get('reasoning', '')
    except Exception:
        verdict_A = 'hateful' if score_A >= 0.5 else 'benign'
        reasoning_A = f'Model score: {score_A:.4f}'

    return {'score_A': score_A, 'verdict_A': verdict_A, 'reasoning_A': reasoning_A}
