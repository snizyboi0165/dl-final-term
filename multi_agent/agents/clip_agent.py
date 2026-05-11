"""Agent D — CLIP Feature Interaction (HateCLIPper-inspired cross-modal fusion)."""


def run_agent_d(state: dict, clip_tool) -> dict:
    """Score the meme using frozen CLIP + trained FIM classifier."""
    img_path = state['img_path']
    text = state['text']
    try:
        pred = clip_tool.predict(img_path, text)
        score_D = pred['score']
        verdict_D = pred['verdict']
        reasoning_D = f'CLIP cross-modal interaction score: {score_D:.4f}'
    except Exception as e:
        score_D = 0.5
        verdict_D = 'benign'
        reasoning_D = f'CLIP agent error: {e}'
    return {'score_D': score_D, 'verdict_D': verdict_D, 'reasoning_D': reasoning_D}
