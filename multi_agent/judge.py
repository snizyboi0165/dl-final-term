"""Judge: combines Agent A + D scores into the final hateful-meme verdict.

DESIGN (DL-compliant, 2-agent):
    final_score = W_A * score_A   (LoRA fine-tuned Qwen2-VL — trained by us)
                + W_D * score_D   (CLIP FIM classifier — trained by us on train set)

    W_A is learned by EnsembleCombiner (single nn.Parameter, trained on dev with BCELoss).
    Gradient descent over continuous α ∈ (0,1) — no statistical grid search.
    Load trained weights from predictions/ensemble_combiner.pt after running notebook.

Evidence for removing B and C:
    Agent B (RoBERTa text-only): text alone is benign by dataset design → no signal.
    Agent C (RAG+LLM): LLM reasoning over small KB adds noise, not discriminative signal.
"""
import json
from pathlib import Path

# Default weights — overwritten when ensemble_combiner.pt is loaded in notebook
W_A = 0.65
W_D = 0.35


def load_combiner_weights(weights_path: str | Path) -> None:
    """Load W_A, W_D learned by EnsembleCombiner from .pt file."""
    global W_A, W_D
    import torch
    ckpt = torch.load(str(weights_path), map_location='cpu')
    W_A = float(ckpt['W_A'])
    W_D = float(ckpt['W_D'])
    print(f'[judge] Loaded combiner weights: W_A={W_A:.4f}, W_D={W_D:.4f}')


def _safe(score, default=0.5):
    try:
        s = float(score)
    except (TypeError, ValueError):
        return default
    if s != s:          # NaN
        return default
    return max(0.0, min(1.0, s))


def run_judge(state: dict, llm_client, **_) -> dict:
    """Compute deterministic ensemble score, then get LLM explanation."""
    from multi_agent.prompts import JUDGE_PROMPT

    sA = _safe(state.get('score_A'))
    sD_raw = state.get('score_D')

    if sD_raw is not None:
        sD = _safe(sD_raw)
        final_score = W_A * sA + W_D * sD
        mode = f'2-agent (A×{W_A:.4f}+D×{W_D:.4f})'
    else:
        sD = None
        final_score = sA
        mode = '1-agent fallback (A only)'

    final_score = max(0.0, min(1.0, final_score))
    final_verdict = 'hateful' if final_score >= 0.5 else 'benign'
    confidence = abs(final_score - 0.5) * 2.0

    prompt = JUDGE_PROMPT.format(
        text=state['text'][:300],
        score_A=sA,  verdict_A=state.get('verdict_A', 'unknown'),
        reasoning_A=state.get('reasoning_A', ''),
        score_D=sD if sD is not None else 0.5,
        verdict_D=state.get('verdict_D', 'N/A'),
        reasoning_D=state.get('reasoning_D', 'Not used'),
        final_score=final_score,
        final_verdict=final_verdict,
        mode=mode,
    )
    try:
        raw = llm_client.judge(prompt, json_mode=True)
        result = json.loads(raw)
        reasoning = result.get('reasoning', '')
    except Exception:
        reasoning = (
            f'Ensemble ({mode}): A={sA:.3f}'
            + (f', D={sD:.3f}' if sD is not None else '')
            + f' → {final_score:.4f} → {final_verdict}'
        )

    return {
        'final_score':   round(final_score, 4),
        'final_verdict': final_verdict,
        'confidence':    round(confidence, 4),
        'reasoning':     reasoning,
    }


def run_refine(state: dict, llm_client, **_) -> dict:
    """No-op — kept for backward compatibility."""
    return {'loop_count': state.get('loop_count', 0) + 1}
