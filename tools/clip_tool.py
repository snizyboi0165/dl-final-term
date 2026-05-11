"""CLIP Feature Interaction Classifier — Agent D (HateCLIPper-inspired).

Architecture:
  - Frozen CLIP ViT-B/32 extracts image + text embeddings (512-dim each)
  - Feature vector: [img; txt; img⊙txt] = 1536-dim (captures cross-modal interaction)
  - Small MLP trained on train split predicts hateful probability
"""
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

CLIP_MODEL_ID = 'openai/clip-vit-base-patch32'
FEAT_DIM = 512
IN_DIM = FEAT_DIM * 3  # [img; txt; img⊙txt]


class _FIMClassifier(nn.Module):
    """Feature Interaction MLP: [img; txt; img⊙txt] → binary logit."""
    def __init__(self, in_dim: int = IN_DIM, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


class CLIPTool:
    """Wraps frozen CLIP + trained FIM classifier for Agent D."""

    def __init__(self, mlp_path: str | Path | None = None):
        self.mlp_path = Path(mlp_path) if mlp_path else None
        self._clip = None
        self._processor = None
        self._mlp = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ── CLIP feature extraction ─────────────────────────────────────────────

    def _ensure_clip(self):
        if self._clip is None:
            self._processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
            self._clip = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(self.device).eval()

    @torch.no_grad()
    def extract_features(self, img_path: str | Path, text: str):
        """Returns (img_feat, txt_feat) as float32 numpy arrays of shape (512,)."""
        self._ensure_clip()
        img = Image.open(img_path).convert('RGB')
        inputs = self._processor(
            text=[text[:300]],
            images=[img],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self.device)
        out = self._clip(**inputs)
        img_feat = out.image_embeds[0].cpu().float().numpy()
        txt_feat = out.text_embeds[0].cpu().float().numpy()
        img_feat /= (np.linalg.norm(img_feat) + 1e-8)
        txt_feat /= (np.linalg.norm(txt_feat) + 1e-8)
        return img_feat, txt_feat

    @staticmethod
    def build_fv(img_feat: np.ndarray, txt_feat: np.ndarray) -> np.ndarray:
        """[img; txt; img⊙txt] — 1536-dim feature vector."""
        return np.concatenate([img_feat, txt_feat, img_feat * txt_feat])

    # ── Batch feature extraction ────────────────────────────────────────────

    def extract_dataset(
        self,
        data_dir: Path,
        records: list,
        desc: str = 'CLIP features',
    ) -> tuple:
        """Extract (X, y) arrays from a list of {img, text, label?} dicts."""
        X, y = [], []
        for item in tqdm(records, desc=desc):
            try:
                img_path = data_dir / item['img']
                img_feat, txt_feat = self.extract_features(img_path, item.get('text', ''))
                X.append(self.build_fv(img_feat, txt_feat))
            except Exception:
                X.append(np.zeros(IN_DIM, dtype=np.float32))
            if 'label' in item:
                y.append(item['label'])
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32) if y else None
        return X, y

    # ── MLP training ────────────────────────────────────────────────────────

    def train_mlp(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        save_path: str | Path,
        epochs: int = 40,
        batch_size: int = 64,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
    ):
        """Train FIM classifier and save weights to save_path."""
        save_path = Path(save_path)
        X_t = torch.tensor(X_train, dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.float32)
        ds = TensorDataset(X_t, y_t)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

        mlp = _FIMClassifier(in_dim=IN_DIM)
        mlp.to(self.device)
        optimizer = torch.optim.Adam(mlp.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.BCEWithLogitsLoss()

        mlp.train()
        for epoch in range(epochs):
            total_loss = 0.0
            for xb, yb in dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = mlp(xb).squeeze(-1)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(xb)
            scheduler.step()
            if (epoch + 1) % 10 == 0:
                print(f'  Epoch {epoch+1:3d}/{epochs}  loss={total_loss/len(X_train):.4f}')

        torch.save(mlp.state_dict(), save_path)
        self._mlp = mlp.eval()
        print(f'Saved CLIP MLP → {save_path}')

    # ── Inference ───────────────────────────────────────────────────────────

    def load_mlp(self):
        if self._mlp is None:
            if self.mlp_path is None or not self.mlp_path.exists():
                raise RuntimeError(f'CLIP MLP not found: {self.mlp_path}')
            mlp = _FIMClassifier(in_dim=IN_DIM)
            mlp.load_state_dict(torch.load(self.mlp_path, map_location='cpu'))
            self._mlp = mlp.to(self.device).eval()

    @torch.no_grad()
    def predict(self, img_path: str | Path, text: str) -> dict:
        """Returns {'score': float [0,1], 'verdict': str}."""
        self.load_mlp()
        img_feat, txt_feat = self.extract_features(img_path, text)
        fv = self.build_fv(img_feat, txt_feat)
        x = torch.tensor(fv, dtype=torch.float32).unsqueeze(0).to(self.device)
        logit = self._mlp(x).item()
        score = float(torch.sigmoid(torch.tensor(logit)))
        return {'score': round(score, 4), 'verdict': 'hateful' if score >= 0.5 else 'benign'}

    @torch.no_grad()
    def score_batch(self, X: np.ndarray) -> np.ndarray:
        """Score pre-extracted feature vectors. Returns probability array."""
        self.load_mlp()
        x = torch.tensor(X, dtype=torch.float32).to(self.device)
        logits = self._mlp(x).squeeze(-1)
        return torch.sigmoid(logits).cpu().numpy()
