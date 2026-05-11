SYSTEM_AGENT_A = """You are a visual content safety analyst. You have been given:
1. A hateful meme detection score from a fine-tuned vision-language model (Qwen2-VL)
2. The original text overlay from the meme

Your job: synthesize these signals and give a brief reasoning and verdict."""

AGENT_A_PROMPT = """Meme text (original overlay): {text}
Trained model score (0=benign, 1=hateful): {score_A:.4f}

Analyze whether this meme is hateful based on the text and model score.
Respond in JSON with keys: "verdict" ("hateful" or "benign"), "confidence" (0-1), "reasoning" (1-2 sentences)."""

JUDGE_PROMPT = """You are an explanation generator for a hateful-meme classifier.
The numeric decision has ALREADY been made by a deterministic weighted ensemble
({mode}) of two deep-learning agents:

  Agent A (LoRA fine-tuned Qwen2-VL): score={score_A:.4f}, verdict={verdict_A}
  Agent D (CLIP Feature Interaction Matrix): score={score_D:.4f}, verdict={verdict_D}

  final_score = {final_score:.4f}  →  {final_verdict}

Your only task is to produce a clear, human-readable explanation of *why* the
ensemble landed on this verdict.

Meme text: {text}

Agent A reasoning: {reasoning_A}
Agent D reasoning: {reasoning_D}

Respond in JSON with a single key:
- "reasoning": 2-3 sentences explaining the ensemble verdict.
Do NOT propose a different score or verdict; the ensemble's decision is final."""

REFINE_PROMPT = """A previous analysis gave a low-confidence verdict.

Meme text: {text}
Additional cultural context: {extra_context}
Previous verdict: {prev_verdict}
Previous reasoning: {prev_reasoning}

Re-analyze with this new context. Respond in JSON with keys: "verdict", "confidence", "reasoning"."""
