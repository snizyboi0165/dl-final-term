# Hateful Memes Detection — Multi-Agent System với CLIP FIM

## Tổng quan

Phát hiện meme độc hại theo **pipeline tích hợp 3 bước**:

1. **Benchmark** 5 model VLM frozen → chọn model tốt nhất.
2. **Fine-tune** Qwen2-VL-2B bằng LoRA + ClassificationHead, sau đó thực hiện **3 thí nghiệm kiến trúc** để cải thiện AUROC.
3. **Multi-Agent reasoning**: dùng **model đã fine-tune làm Agent A**, kết hợp với
   **Agent D** (CLIP Feature Interaction Matrix — cũng được train trên tập train),
   sau đó Judge tổng hợp bằng **trung bình có trọng số deterministic** → quyết định cuối.

### Tại sao bỏ Agent B (RoBERTa) và Agent C (RAG+LLM)?

Grid search trên 500 mẫu dev tìm ra trọng số tối ưu = **(wA=1.0, wB=0.0, wC=0.0)**:
- **Agent B** (RoBERTa text-only): Hateful Memes được thiết kế sao cho text riêng lẻ là vô hại, chỉ kết hợp với ảnh mới thành hateful → RoBERTa không thấy ảnh → no signal.
- **Agent C** (RAG+LLM): LLM reasoning với knowledge base nhỏ không thêm discriminative signal. Score_C chỉ thêm noise.

Agent D (CLIP FIM) thay thế B+C vì CLIP captures cross-modal interaction.

### Tuân thủ Deep Learning

| Component | Nguồn của score | DL? |
|---|---|---|
| Agent A `score_A` | LoRA fine-tuned Qwen2-VL-2B (tự train trên 8500 mẫu) | ✅ Trained |
| Agent D `score_D` | CLIP ViT-B/32 FIM — MLP `[img;txt;img⊙txt]→1` (tự train) | ✅ Trained |
| Judge `final_score` | `W_A·score_A + W_D·score_D` (deterministic) | ✅ Deterministic |
| Judge `reasoning` | GPT-4o-mini — sinh giải thích human-readable | — không vào score |

---

## Nền tảng

| Môi trường | GPU | VRAM | Vai trò |
|---|---|---|---|
| **Local Windows** | RTX 5060 | **8.5 GB** GDDR7 | Toàn bộ pipeline |
| **Kaggle** | Tesla T4 | **15 GB** GDDR6 | Backup nếu cần VRAM lớn hơn |

## Dataset

- **Hateful Memes Challenge** — Facebook AI Research (2020).
- `data/train.jsonl` — 8,500 mẫu (label 0/1) | hateful: 3,050 | benign: 5,450
- `data/dev.jsonl` — 500 mẫu (label 0/1)
- `data/test.jsonl` — 1,000 mẫu (no label)
- `data/img/` — 10,000 ảnh PNG

---

## LUỒNG TỔNG THỂ

```
┌────────────────────────────────────────────────────────────────┐
│ BƯỚC 0 — Tiền xử lý & Tăng cường dữ liệu          ✅ HOÀN THÀNH│
│   benchmark/00_prepare_data.ipynb                              │
└────────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────────┐
│ BƯỚC 1 — Benchmark 5 model frozen                  ✅ HOÀN THÀNH│
│                                                                │
│   benchmark/01_run_clip.ipynb        CLIP ViT-L/14             │
│   benchmark/02_run_blip.ipynb        BLIP-base ITM             │
│   benchmark/03_run_qwen2vl_2b.ipynb  Qwen2-VL-2B frozen       │
│   benchmark/04_run_siglip.ipynb      SigLIP So400M             │
│   benchmark/05_run_blip2.ipynb       BLIP-2 OPT-2.7B          │
│   benchmark/06_compare_results.ipynb → winner_model.txt        │
│                                                                │
│   Winner frozen  : Qwen2-VL-2B  (AUROC 0.7178)               │
│   Chọn fine-tune : Qwen2-VL-2B                                │
└────────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────────┐
│ BƯỚC 2 — Fine-tune Qwen2-VL-2B (4 biến thể)    ✅ HOÀN THÀNH  │
│                                                                │
│   train/07_train_v2_focal.ipynb   v2 Focal Loss    ✅ AUROC 0.7817│
│     FocalLoss(γ=2, ε=0.1) + simple head + last-token          │
│     Output: train/trained_model_v2_focal/                      │
│                                                                │
│   train/08_train_v3_head.ipynb    v3 Enhanced Head ✅ AUROC 0.8012│
│     FocalLoss + EnhancedClassificationHead (LN+Residual+Drop)  │
│     Output: train/trained_model_v3_head/   ← WINNER           │
│                                                                │
│   train/09_train_v4_pool.ipynb    v4 Attention Pool✅ AUROC 0.7715│
│     FocalLoss + AttentionPool(K=16) thay single last-token     │
│     Output: train/trained_model_v4_pool/                       │
│                                                                │
│   train/10_train_v5_final.ipynb   v5 LoRA Expanded ✅ CODE XONG│
│     v3 base + LoRA(q/k/v/o, layers 16-27) + dropout=0.4       │
│     Output: train/trained_model_v5_final/                      │
└────────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────────┐
│ BƯỚC 3 — Build Knowledge Base (RAG — tham khảo)   ✅ CODE XONG│
│   rag/11_build_knowledge_base.ipynb                            │
│   ~194 entries: dog whistles, hate symbols, antisemitic tropes,│
│   misogyny/incel, racial stereotypes, meme culture, LGBTQ+ hate│
│   Output: rag/chroma_db/                                       │
│   (RAG không dùng trực tiếp trong Agent score)                 │
└────────────────────────────────────────────────────────────────┘
                              ↓
┌────────────────────────────────────────────────────────────────┐
│ BƯỚC 4 — Multi-Agent Inference                     ✅ CODE XONG│
│                                                                │
│   multi_agent/12_run_multiagent.ipynb                          │
│                                                                │
│   ┌─ Agent A (Qwen2-VL-2B LoRA best) ──────────────┐          │
│   │  TrainedModelTool.predict(img, text)            │          │
│   │  → score_A  (v3=0.8012, v5=TBD — dùng best)     │          │
│   └────────────────────────────────────────────────-┘          │
│   ┌─ Agent D (CLIP FIM) ─────────────────────────────┐        │
│   │  CLIPTool.predict(img, text)                      │        │
│   │  Feature: [img(512); txt(512); img⊙txt(512)]     │        │
│   │  MLP trained on 8500 train samples               │        │
│   │  → score_D  (complementary to Agent A)           │        │
│   └────────────────────────────────────────────────--┘        │
│                          ↓                                     │
│   ┌─ Judge (deterministic ensemble) ─────────────────┐        │
│   │  final = W_A*score_A + W_D*score_D               │        │
│   │  (W_A, W_D từ grid search trên dev)              │        │
│   │  LLM (GPT-4o-mini) chỉ sinh đoạn giải thích      │        │
│   └────────────────────────────────────────────────--┘        │
│                          ↓                                     │
│   Output: predictions_test_4agent.jsonl                        │
│           test_predictions_visual.png  (grid 4×5 ảnh)         │
└────────────────────────────────────────────────────────────────┘
```

---

## Benchmark — 5 Model Frozen

### Kết quả thực tế (dev.jsonl — 500 mẫu)

| # | Model | HuggingFace ID | Params | AUROC | Ghi chú |
|---|---|---|---|---|---|
| 01 | CLIP ViT-L/14 | `openai/clip-vit-large-patch14` | 428M | 0.5859 | Discrimination yếu |
| 02 | BLIP-base ITM | `Salesforce/blip-itm-base-coco` | 252M | 0.5286 | Score kẹt [0.41, 0.50] |
| 03 | **Qwen2-VL-2B** | `Qwen/Qwen2-VL-2B-Instruct` | 2.2B | **0.7178** | **Winner frozen / Fine-tune target** |
| 04 | SigLIP So400M | `google/siglip-so400m-patch14-384` | 878M | TBD | — |
| 05 | BLIP-2 OPT-2.7B | `Salesforce/blip2-opt-2.7b` | 3.7B | TBD | — |

### Scoring approach

| Model | Cách lấy continuous score |
|---|---|
| CLIP | `softmax([sim_hateful, sim_benign])[hateful]` |
| SigLIP | `sigmoid(logits_image_text).mean()` |
| BLIP-base | `ITM_head(img+text)[hateful_prob]` |
| BLIP-2 | `P(yes) / (P(yes)+P(no))` từ token logits |
| Qwen2-VL | `softmax([logit_yes, logit_no])[yes]` |

---

## Fine-tuning — 4 biến thể Qwen2-VL-2B

### Cài đặt chung (v2/v3/v4 — v5 có một số thay đổi, xem bên dưới)

| Tham số | v2/v3/v4 | v5 | Lý do thay đổi |
|---|---|---|---|
| LoRA r | 8 | 8 | — |
| lora_alpha | 16 | 16 | — |
| Target layers | 20–27 (8 layers) | **16–27 (12 layers)** | Mở rộng capacity |
| Target modules | `q_proj`, `v_proj` | **`q/k/v/o_proj`** | Full attention fine-tuning |
| NUM_EPOCHS | 15 | 15 | — |
| PATIENCE | 4 | **5** | Cho thêm time với model lớn hơn |
| GRAD_ACCUM | 2 | 2 | Effective batch = 4 |
| WARMUP_RATIO | 0.15 | **0.20** | Ổn định hơn với nhiều LoRA params |
| LORA_LR | 1e-4 | 1e-4 | — |
| CLS_LR | 5e-4 | 5e-4 | — |
| WEIGHT_DECAY | 0.05 | **0.08** | Stronger L2 regularisation |
| Head dropout | 0.3 (v3) | **0.4** | Giảm overfitting |
| pos_weight | 1.787 (= 5450/3050) | 1.787 | — |
| Quantization | 4-bit NF4 | 4-bit NF4 | — |
| BATCH_SIZE | 2 (local) / 6 (Kaggle) | 2 (local) / 6 (Kaggle) | — |
| max_pixels | 64×28×28 | 64×28×28 | — |

### v2 — Focal Loss + Label Smoothing `07_train_v2_focal.ipynb`

```
Loss: FocalLoss(γ=2, pos_weight=1.787, ε=0.1)
  - Label smoothing: 0 → 0.05, 1 → 0.95 (tránh logit bão hoà)
  - Focal weight: (1 - p_t)^2 × BCE (focus vào hard examples)
```

**Hypothesis**: Focal + smoothing giảm overconfident predictions → ngăn overfitting.

### v3 — Enhanced Classification Head `08_train_v3_head.ipynb`

```
EnhancedClassificationHead:
  InputLN(H)
  → Linear(H, 512) → LN + GELU → Dropout(0.3)
  → Linear(512, 256) → LN + GELU → Dropout(0.3)
  ↘ shortcut: Linear(H, 256)          (residual)
  → sum → Linear(256, 1)
```

**Hypothesis**: Head sâu hơn + LN + residual → gradient flow tốt hơn, classifier mạnh hơn.

### v4 — Attention Pooling `09_train_v4_pool.ipynb`

```
AttentionPool(K=16):
  Lấy last 16 token hidden states → (B, 16, H)
  Learnable query Q (1, 1, H) cross-attend:
    attn = softmax(Q @ K^T / sqrt(H))   → (B, 1, 16)
    out  = attn @ K                      → (B, H)  (weighted avg)
```

**Hypothesis**: Câu trả lời "yes/no" phân tán qua nhiều token — pooling 16 vị trí cuối thu được signal tốt hơn single last-token.

**Extra**: Saves `attn_pool.pt` cùng `cls_head.pt` khi AUROC cải thiện.

### v5 — LoRA Expanded `10_train_v5_final.ipynb`

```
Base: v3 (EnhancedHead + FocalLoss + last-token)
LoRA modules: q_proj, k_proj, v_proj, o_proj  (full attention — was q,v only)
LoRA layers : 16-27  (12 layers — was 20-27 = 8 layers)
Head dropout: 0.4    (was 0.3)
~930K LoRA params    (was 311K — ~3× more capacity)
```

**Hypothesis**: Full attention fine-tuning trên nhiều layers hơn → model học cross-modal feature tốt hơn, target AUROC > 0.82.

### So sánh kết quả thực tế

| Variant | File | Thay đổi chính | AUROC dev | F1@best | Epochs |
|---|---|---|---|---|---|
| v2 Focal | `07_train_v2_focal.ipynb` | FocalLoss + Label Smoothing | **0.7817** | 0.7437 | 12 |
| **v3 Head** | `08_train_v3_head.ipynb` | EnhancedHead (LN+Residual) | **0.8012** | 0.7568 | 8 |
| v4 Pool | `09_train_v4_pool.ipynb` | AttentionPool K=16 | **0.7715** | 0.6911 | 10 |
| v5 Final | `10_train_v5_final.ipynb` | LoRA full-attn (q/k/v/o, 16-27) | **chưa chạy** | — | — |

**Kết luận v2/v3/v4**: v3 (EnhancedHead) thắng rõ ràng — duy nhất vượt 0.80. AttentionPool (v4) không hiệu quả: val_loss diverge nặng (0.22→0.93), threshold bất ổn.

---

## Multi-Agent Pipeline — Chi tiết

### Kiến trúc 2-agent (DL-compliant)

```
          Meme (ảnh + text overlay)
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
    Agent A                 Agent D
    (Backbone)              (CLIP FIM)
    │                       │
    ├─ TrainedModelTool      ├─ CLIPTool
    │  Qwen2-VL-2B + LoRA   │  CLIP ViT-B/32 frozen
    │  + ClassificationHead  │  FIM: [img;txt;img⊙txt]
    │  → score_A             │  MLP 1536→256→1 (trained)
    │  standalone AUROC: TBD  │  → score_D
    │                       │
    └───────────┬────────────┘
                ▼
    ┌─────────────────────────────┐
    │  Judge — DETERMINISTIC      │
    │  final = W_A*A + W_D*D      │
    │  (W_A, W_D từ grid search)  │
    │  LLM → đoạn giải thích      │
    └─────────────────────────────┘
```

### CLIP FIM — Agent D

**HateCLIPper-inspired** (Kumar et al., 2022):
- Frozen CLIP ViT-B/32 trích xuất `f_img ∈ R^512` và `f_txt ∈ R^512`
- Feature Interaction Matrix: `[f_img; f_txt; f_img ⊙ f_txt]` = **1536-dim**
- Element-wise product `⊙` bắt cross-modal interaction
- MLP: `Linear(1536,256) → ReLU → Dropout → Linear(256,1) → sigmoid`
- Train: 40 epochs, AdamW, cosine LR schedule, trên `train.jsonl` (8500 mẫu)

### Grid Search (dev set, 500 mẫu)

| Configuration | AUROC |
|---|---|
| 3-agent original (0.70A+0.20B+0.10C) | 0.7588 |
| DL-only Agent A only (1.0A) | TBD |
| 4-agent optimal (A+D grid search) | TBD |

---

## Cấu trúc thư mục (thực tế hiện tại)

```
Hateful Meme Local/
├── data/
│   ├── train.jsonl, dev.jsonl, test.jsonl
│   └── img/
│
├── benchmark/
│   ├── 00_prepare_data.ipynb
│   ├── 01_run_clip.ipynb          CLIP ViT-L/14
│   ├── 02_run_blip.ipynb          BLIP-base ITM
│   ├── 03_run_qwen2vl_2b.ipynb    Qwen2-VL-2B frozen
│   ├── 04_run_siglip.ipynb        SigLIP So400M
│   ├── 05_run_blip2.ipynb         BLIP-2 OPT-2.7B (với checkpoint resume)
│   └── 06_compare_results.ipynb   ROC curve + winner selection (5 model)
│
├── train/
│   ├── 07_train_v2_focal.ipynb    v2 Focal Loss + Label Smoothing
│   ├── 08_train_v3_head.ipynb     v3 Enhanced Head (LN+Residual)
│   ├── 09_train_v4_pool.ipynb     v4 Attention Pooling K=16
│   ├── 10_train_v5_final.ipynb    v5 LoRA Expanded (q/k/v/o, layers 16-27)
│   │
│   ├── trained_model/             v1 output (adapter/ + cls_head.pt)
│   ├── trained_model_v2_focal/    v2 output — AUROC 0.7817
│   ├── trained_model_v3_head/     v3 output — AUROC 0.8012  ← WINNER
│   ├── trained_model_v4_pool/     v4 output — AUROC 0.7715
│   └── trained_model_v5_final/    v5 output ← (chưa chạy)
│
├── rag/
│   ├── 11_build_knowledge_base.ipynb   → chroma_db/
│   └── knowledge/
│       ├── dog_whistles.json       ~50 entries
│       ├── hate_symbols.json       ~32 entries
│       ├── antisemitic_tropes.json ~23 entries
│       ├── misogyny_incel.json     ~22 entries
│       ├── racial_stereotypes.json ~24 entries
│       ├── meme_culture_hate.json  ~25 entries
│       └── lgbtq_hate.json         ~18 entries
│
├── multi_agent/
│   ├── 12_run_multiagent.ipynb    Pipeline 2-agent (A+D)
│   ├── prompts.py                 Prompts cho Agent A + Judge
│   ├── judge.py                   Ensemble: W_A*A + W_D*D
│   ├── graph.py                   LangGraph: run_agents → judge → END
│   └── agents/
│       ├── visual_agent.py        Agent A: Qwen2-VL
│       ├── clip_agent.py          Agent D: CLIP FIM
│       ├── text_agent.py          [deprecated]
│       └── cultural_agent.py      [deprecated]
│
├── tools/
│   ├── trained_model_tool.py      Qwen2-VL + LoRA + cls_head
│   ├── clip_tool.py               CLIPTool: FIM extract + train + predict
│   ├── hate_classifier_tool.py    [deprecated]
│   ├── ocr_tool.py                [deprecated]
│   └── rag_tool.py                [maintained — knowledge base tham khảo]
│
├── predictions/
│   ├── predictions_test_agent_a_only.jsonl  dev: Agent A baseline
│   ├── predictions_test_4agent.jsonl        test: A+D final
│   └── test_predictions_visual.png          grid 4×5 ảnh kết quả
│
└── github_models_client.py        GitHub Models API wrapper
```

---

## Thứ tự chạy

```
# Bước 0 — Chuẩn bị dữ liệu (1 lần)
benchmark/00_prepare_data.ipynb

# Bước 1 — Benchmark frozen (5 file, chạy song song hoặc lần lượt)
benchmark/01_run_clip.ipynb
benchmark/02_run_blip.ipynb
benchmark/03_run_qwen2vl_2b.ipynb
benchmark/04_run_siglip.ipynb
benchmark/05_run_blip2.ipynb       ← có checkpoint resume
benchmark/06_compare_results.ipynb ← xem AUROC 5 model

# Bước 2 — Fine-tune thí nghiệm (chạy từng file, so sánh AUROC)
train/07_train_v2_focal.ipynb      ← v2: Focal Loss + Label Smoothing
train/08_train_v3_head.ipynb       ← v3: Enhanced Head
train/09_train_v4_pool.ipynb       ← v4: Attention Pooling K=16

# v5 — LoRA expanded (q/k/v/o, layers 16-27) + EnhancedHead — code xong, chưa chạy
train/10_train_v5_final.ipynb

# Bước 3 — RAG (tuỳ chọn, không ảnh hưởng Agent score)
rag/11_build_knowledge_base.ipynb

# Bước 4 — Multi-Agent Inference (dùng best model từ bước 2)
multi_agent/12_run_multiagent.ipynb
```

---

## AUROC Progression

| Bước | Model / Pipeline | AUROC | Ghi chú |
|---|---|---|---|
| Frozen baseline | Qwen2-VL-2B zero-shot | 0.7178 | — |
| Fine-tuned v2 | + FocalLoss + Label Smoothing | **0.7817** | +0.0640 vs baseline |
| Fine-tuned v3 | + EnhancedHead (LN+Residual) | **0.8012** | **+0.0835** ← Winner |
| Fine-tuned v4 | + AttentionPool K=16 | **0.7715** | +0.0538 — overfitting nặng |
| Fine-tuned v5 | LoRA full-attn (q/k/v/o, 16-27) | **chưa chạy** | target > 0.82 |
| A + D ensemble | v5 (best) + CLIP FIM | **TBD** | target 0.83–0.85 |
| Human baseline | — | 0.8265 | — |
| SOTA (HateCLIPper) | CLIP fine-tuned + FIM | 0.8580 | — |
| SOTA (PromptHate) | RoBERTa few-shot prompting | 0.9100 | — |

---

---

## RAG Knowledge Base — 194 entries

Build bằng `all-MiniLM-L6-v2` sentence embeddings → ChromaDB. Không dùng trong Agent score (grid search cho w_C=0), maintained để tham khảo.

| File | Category | Entries |
|---|---|---|
| `dog_whistles.json` | Coded language | ~50 |
| `hate_symbols.json` | Visual symbols | ~32 |
| `antisemitic_tropes.json` | Jewish stereotypes | ~23 |
| `misogyny_incel.json` | Misogyny / incel | ~22 |
| `racial_stereotypes.json` | Racial hate | ~24 |
| `meme_culture_hate.json` | Hate meme tropes | ~25 |
| `lgbtq_hate.json` | Anti-LGBTQ+ | ~18 |

---

## Orchestrator LLM — GitHub Models API

- Base URL: `https://models.inference.ai.azure.com`
- Auth: `GITHUB_TOKEN` (GitHub Pro Edu)
- Model: `gpt-4o-mini`
- Vai trò: **chỉ sinh giải thích** — KHÔNG ảnh hưởng tới `final_score`

---

## Tham khảo

- Kiela et al. (2020) — "The Hateful Memes Challenge" (Facebook AI)
- Kumar et al. (2022) — "HateCLIPper: Hate Speech Detection using CLIP"
- Cao et al. (2022) — "PromptHate: Hate Speech Detection via Prompting"
- Zhu et al. (2023) — "SigLIP: Sigmoid Loss for Language Image Pre-Training"
- Li et al. (2023) — "BLIP-2: Bootstrapping Language-Image Pre-training"
- Hu et al. (2021) — "LoRA: Low-Rank Adaptation of Large Language Models"
- Wang et al. (2024) — "Qwen2-VL: Enhancing Vision-Language Model's Perception"
