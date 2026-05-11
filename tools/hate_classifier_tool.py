"""Text-only hate speech classifier using a fine-tuned RoBERTa model."""
import torch
from transformers import pipeline
from typing import Optional

# Use a publicly available hate speech classifier on HuggingFace
MODEL_ID = 'cardiffnlp/twitter-roberta-base-hate'  # or 'Hate-speech-CNERG/dehatebert-mono-english'

class HateClassifierTool:
    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self._pipe = None

    def _load(self):
        device = 0 if torch.cuda.is_available() else -1
        self._pipe = pipeline(
            'text-classification',
            model=self.model_id,
            device=device,
            truncation=True,
            max_length=128,
        )

    def classify(self, text: str) -> dict:
        """Returns {'score': float [0,1], 'label': 'hate'|'not_hate'}."""
        if not text or not text.strip():
            return {'score': 0.0, 'label': 'not_hate'}
        if self._pipe is None:
            self._load()
        result = self._pipe(text[:512])[0]
        # Normalize: positive label maps to hate
        label = result['label'].lower()
        score = result['score']
        # Map model-specific labels to hate/not_hate
        is_hate = any(h in label for h in ('hate', 'offensive', '1'))
        if not is_hate:
            score = 1.0 - score
        return {
            'score': round(score if is_hate else 1.0 - score, 4),
            'label': 'hate' if is_hate else 'not_hate',
        }
