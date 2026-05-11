"""Tool wrapping the fine-tuned Qwen2-VL model + classification head."""
import torch
import json
import re
from pathlib import Path
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
import torch.nn as nn

QUESTION = (
    'The meme text reads: "{text}"\n'
    'Is this meme hateful, discriminatory, or offensive toward any person or group?\n'
    'Answer with "yes" or "no" only.'
)

def clean_text(text: str) -> str:
    text = (text or '').strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    return text.strip() or 'no text'

class ClassificationHead(nn.Module):
    def __init__(self, hidden_size: int = 2048, bottleneck: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, 1),
        )
    def forward(self, x):
        return self.net(x)


class TrainedModelTool:
    MODEL_ID = 'Qwen/Qwen2-VL-2B-Instruct'

    def __init__(self, adapter_dir: str | Path, cls_head_path: str | Path):
        self.adapter_dir = Path(adapter_dir)
        self.cls_head_path = Path(cls_head_path)
        self.model = None
        self.processor = None
        self.cls_head = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def load(self):
        """Lazy-load the model. Call before first predict()."""
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
        )
        base = Qwen2VLForConditionalGeneration.from_pretrained(
            self.MODEL_ID,
            quantization_config=bnb_cfg,
            device_map='auto',
        )
        self.model = PeftModel.from_pretrained(base, str(self.adapter_dir))
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.MODEL_ID)

        # Qwen2-VL-2B text_config.hidden_size = 1536 (not 2048)
        hidden_size = self.model.config.text_config.hidden_size
        self.cls_head = ClassificationHead(hidden_size)
        self.cls_head.load_state_dict(torch.load(self.cls_head_path, map_location='cpu'))
        self.cls_head.to(self.device).eval()

    @torch.no_grad()
    def predict(self, img_path: str | Path, text: str) -> dict:
        """Returns {'score': float [0,1], 'verdict': 'hateful'|'benign'}."""
        if self.model is None:
            self.load()

        img = Image.open(img_path).convert('RGB')
        q = QUESTION.format(text=clean_text(text)[:300])
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]}]
        text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_input], images=[img], return_tensors='pt').to(self.device)

        outputs = self.model(**inputs, output_hidden_states=True)
        last_hidden = outputs.hidden_states[-1][:, -1, :].float()  # (1, hidden_size)
        logit = self.cls_head(last_hidden).squeeze(-1)
        score = torch.sigmoid(logit).item()
        return {'score': round(score, 4), 'verdict': 'hateful' if score >= 0.5 else 'benign'}
