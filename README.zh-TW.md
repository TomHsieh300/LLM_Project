[English](README.md) | **繁體中文**

# 迷你 GPT：從零開始理解大型語言模型

這個專案用大約 300 行 Python（PyTorch），實作了一個跟 GPT / Claude **架構相同**、只是**小了二十萬倍以上**的語言模型，可以在你的筆電（RTX 500 4GB）上幾分鐘訓練完。

> 📚 **完整教材在 [`docs/zh-TW/`](docs/zh-TW/00_目錄.md)**（[English](docs/en/00_index.md)）：第 0～7 課，從神經網路基礎、「預測下一個字」講到 attention（注意力）、訓練、生成和 scaling law（規模定律），每課附動手做與練習題。

## 檔案

| 檔案 | 內容 |
|---|---|
| `model.py` | **重點**。Transformer 本體：attention、MLP、Block、生成迴圈，每個部分都有註解（英文） |
| `tokenizer.py` | 字元級 tokenizer：文字 ↔ 數字 |
| `train.py` | 訓練迴圈：預測下一個字 → 算 loss → backpropagation（反向傳播） → 更新 weight（權重） |
| `generate.py` | 載入模型，給開頭讓它接著寫 |
| `lesson0_gd.py` | 第 0 課：兩個參數的 gradient descent，看 weight 和 bias 怎麼被找出來 |
| `lesson1_ngram.py` | 第 1 課：只靠數次數的 N-gram 模型，在加法上和 Transformer 比較 |
| `lesson2_bpe.py` | 第 2 課：從零訓練的迷你 BPE tokenizer，看合併怎麼把字元變成 subword token |
| `lesson3_attention.py` | 第 3 課：打開訓練好的加法模型的一層 attention，印出每一步（Q、K、V、√d、mask、head） |
| `lesson4_block.py` | 第 4 課：跟著一個向量走過訓練好的加法模型的每一層，並一次拆掉一個零件看會壞掉什麼 |
| `lesson5_loss.py` | 第 5 課：把訓練好的加法模型的 loss 一個字元一個字元算出來，分成題目和答案兩部分，並算出理論最低值 |
| `lesson6_generate.py` | 第 6 課：看加法模型一個字一個字生成，並實測 temperature 和 top-k 會讓它少答對幾題 |
| `lesson7_quiz.py` | 第 7 課：分別考加法模型訓練過和沒看過的題目，分辨它是學會規則還是死背 |
| `make_data.py` / `quiz_add.py` | 加法實驗：測試模型是「學會規則」還是「死背」 |

## 快速開始

第一次使用先建立環境並安裝 PyTorch（要用 GPU 的話，安裝方式見 `requirements.txt` 裡的說明）：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

之後每次只要啟動環境：

```bash
.venv\Scripts\activate
```

macOS 或 Linux 改用 `source .venv/bin/activate`。

**實驗一：學加法**（最能看出「學習」這件事）

```bash
python make_data.py
```

```bash
python train.py --data data/add.txt --out out/add.pt --steps 4000 --block_size 64
```

```bash
python quiz_add.py --ckpt out/add.pt
```

**實驗二：學寫文章**（任何 UTF-8 純文字檔都可以，越多越好，至少 1MB 效果才明顯；附的 `data/input.txt` 只是 5 KB 的範例，模型大多會把它背下來）

```bash
python train.py --data data/input.txt --out out/text.pt
```

```bash
python generate.py --ckpt out/text.pt --prompt "注意力" --tokens 200
```

### 在 Google Colab 上跑

自己的 GPU 太小或沒有 GPU 時，同樣的指令可以在 Colab notebook 裡用 GPU 執行階段跑。Colab 已經內建 PyTorch，不要跑 `pip install -r requirements.txt`（會把 Colab 的 GPU 版換掉）：

```
!git clone https://github.com/TomHsieh300/LLM_Project.git
%cd LLM_Project
!python make_data.py
!python train.py --data data/add.txt --out out/add.pt --steps 4000 --block_size 64
!python quiz_add.py --ckpt out/add.pt
```

在 Colab 的 Tesla T4 上實測（2026-12-01）：訓練 4000 步花 72 秒，沒看過的題目正確率 167/200 = 83.5%。

要跑比較久的訓練，在 Colab 打開 [`notebooks/lesson8_colab.ipynb`](https://colab.research.google.com/github/TomHsieh300/LLM_Project/blob/main/notebooks/lesson8_colab.ipynb)。它把 checkpoint 存在 Google Drive，並用 `train.py --save_every 500 --resume`，斷線後會從最後存檔的那一步接著訓練。

---

## LLM 的原理（精簡版）

### 1. 它只做一件事：預測下一個 token

輸入「今天天氣很」，模型輸出詞彙表裡每個字的機率：「好」40%、「熱」25%、「冷」15%……挑一個接上去，再預測下一個。ChatGPT、Claude 的回答就是這樣一個字一個字「接龍」出來的（`model.py` 的 `generate()`）。

### 2. Transformer 是怎麼預測的

```
文字 → Tokenizer → token 編號 → Embedding（變成向量）+ 位置向量
     → [ attention → MLP ] × N 層
     → 輸出每個 token 的機率
```

- **Embedding**：每個 token 變成一個向量，訓練後意思相近的字向量也相近。
- **self-attention（自注意力）**：每個字去「看」前面所有字，決定哪些跟自己有關。例如「小明把蘋果給了小華，**他**很開心」，「他」需要注意到「小華」。這是 Transformer 的核心發明（2017 年論文 *Attention Is All You Need*）。
- **MLP**：每個位置各自做非線性加工，大量「知識」存在這裡。
- **residual connection（殘差連接） + LayerNorm**：讓網路可以疊到上百層還訓練得動。

### 3. 為什麼 Transformer 讓 AI 變這麼強？

Transformer 本身不是魔法，它強在**三件事剛好湊在一起**：

1. **可以平行訓練**：舊的 RNN 必須一個字一個字依序處理；Transformer 一次處理整段，完美契合 GPU，於是能用上巨量算力。
2. **任意距離的關聯**：attention 讓第 1 個字和第 10000 個字可以直接互動，不會像 RNN 那樣「傳話傳到忘記」。
3. **scaling law**：2020 年的研究發現，loss 對模型大小、資料量、算力都呈 power law，放大之後的效果可以事先預測。

所以真正的原因是：**一個簡單、可擴展的架構 + 網路上幾乎所有的文字 + 巨量 GPU**。為了把「下一個字」猜準，模型被迫學會文法、事實、邏輯，甚至一些推理能力。

### 4. 從「接龍機器」到「聊天助理」

| 階段 | 做什麼 | 本專案有嗎 |
|---|---|---|
| pretraining（預訓練） | 在海量文字上預測下一個字 | ✅（小規模） |
| instruction fine-tuning（SFT） | 用「問題 → 好回答」範例繼續訓練，學會對話格式 | ❌ 可當進階練習 |
| RLHF / RLAIF | 用人類或 AI 回饋強化，讓回答更有幫助、更安全 | ❌ |

### 5. 本專案 vs 真實 LLM

| | 本專案 | 大型 LLM（以 GPT-3 為例） |
|---|---|---|
| 參數 | ~80 萬 | GPT-3：1750 億 |
| 層數 | 4 | GPT-3：96 |
| 上下文 | 128 字元 | GPT-3：2,048 token |
| Tokenizer | 單一字元 | BPE 子詞 |
| 訓練資料 | 不到 1 MB（加法資料） | GPT-3：Common Crawl 部分過濾後 570 GB |
| 訓練硬體 | 筆電 GPU，約 1 分鐘 | GPT-3：V100 GPU 叢集，張數與時間未公布 |

**架構幾乎一樣，差的是規模。** 這就是 Scaling Law 的意思。

---

## 建議學習路線 / 練習題

1. 讀 `model.py`，從 `GPT.forward()` 開始往下追。
2. 跑加法實驗，觀察 train loss 與 val loss 的變化。
3. **調參數觀察**：`--n_layer 1` vs `--n_layer 6`；`--n_embd 32` vs `256`。模型變大一定變好嗎？
4. **故意 overfitting（過擬合）**：用很小的文字檔訓練很久，看 val loss 何時開始上升（模型開始死背）。
5. **拿掉 causal mask**（`masked_fill` 那行）：train loss 會異常地低，為什麼？（提示：它偷看了答案）
6. **溫度**：`generate.py --temperature 0.3` vs `1.5`，比較輸出差異。
7. 進階：把 tokenizer 換成 BPE（可參考 `tiktoken` 套件）；做一個小型 instruction fine-tuning 資料集。

## 延伸資源

- Andrej Karpathy《Let's build GPT: from scratch, in code, spelled out》（YouTube）—— 本專案的設計靈感
- *Attention Is All You Need*（Vaswani et al., 2017）
- 3Blue1Brown 的 Transformer / attention 視覺化影片
