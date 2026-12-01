[English](../en/08_toward_real_llms_plan.md) | **繁體中文**

# 第 8 課規劃：從迷你 GPT 到真正的 LLM 訓練經驗

> 這是**規劃**，不是課文。學完第 7 課之後，再依這份規劃把每個階段寫成正式課文。
> 2026-11-24 改版：所有敘述都標明是「查證過的事實」「本機實測」還是「尚未驗證」。來源列在文末。

## 目標

補上接 CMU 11-768《AI Agents》需要的底子，並且把能在這台筆電（RTX 500，4GB VRAM）上做的部分做完。

## 一、查證過的事實

### 1. CMU 11-768（官網 cmu-agents.com，已直接讀到）

- **Prerequisite 原文**："Prior experience training neural language models." 建議背景："11-667, 11-711, 10-202, or equivalent experience."
- **錄影與投影片**：課表上第 1～14 堂（8/25～10/8）都有 Slides 和 Recording 連結；10/20 之後的堂次目前只列 Slides 或還沒有連結。
- **三份作業是公開的 GitHub repo**（`cmu-agents/assignment-1`、`-2`、`-3`），但繳交只限 CMU 學生。
- **課表主題（依序）**：Tool Use → Context Management → Skills and Memory → Planning / Multi-Agent → Coding Agents → Computer Use Agents → **SFT** → **RL Basics** → Deep Research Agents → **Advanced RL Algorithms** → **RL Systems** → Agent Safety → OpenHands → Orchestration（LangGraph）→ Observability → 之後是 interaction、search、來賓演講。
- **評分**：Assignment 1 Harness 10%、Assignment 2 Eval 15%、Assignment 3 Training 15%、後半學期是 2～4 人的研究專題。

三份作業實際要做什麼、要什麼資源（讀自各 repo 的 `ASSIGNMENT.md`）：

| 作業 | 要做的事 | 模型與資源 | 筆電能做嗎 |
|---|---|---|---|
| **A1 Harness** | 實作 ReAct 迴圈、`execute` / `send_message` 等 tool、skill 載入、**context compaction**；修一個 chess app、跑一題 SWE-bench（`django__django-15368`） | 預設模型 `deepseek/deepseek-v4-flash-0731`，走 OpenAI 相容 API；程式在 Modal 雲端 sandbox 執行。API 額度只給修課學生 | harness 程式本身是純 Python；模型 API 和 Modal 要自費 |
| **A2 Eval** | 寫一個 validator 判斷資料視覺化 agent 的四類錯誤，用 MCC 評分；自己出至少 5 題並人工標註 | validator 模型固定為 `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`，部署在 Modal 的 GPU container；課程提供 Modal credits | 不行，30B 模型需要雲端 GPU |
| **A3 Training** | 實作 group advantage、REINFORCE、GRPO、async GRPO；在 Number Search 和 TextCraft-Synth 上訓練 | base model `Qwen/Qwen3.5-4B` + LoRA rank 32；每個訓練 server 用 2～4 張 H100。文件寫 Number Search 一次約 $10、40 分鐘；TextCraft 約 $100、6～8 小時 | 訓練不行。但文件寫明："The tests and the entire data pipeline run locally, without a GPU or a backend service." |

A3 的演算法細節（原文）：advantage 是 `A_i = r_i − (1/G)·Σ r_k`；"Following Dr.GRPO, we do not divide by the group's reward standard deviation, and we do not add a KL penalty."

**結論（事實推得）**：11-768 的講課、投影片、作業說明都看得到；但三份作業的實際執行都依賴雲端資源，其中 A3 的訓練在任何筆電上都做不了。所以這一課的角色是：在筆電上用小模型把同樣的**概念**做過一遍。

### 2. Harvard CS2680（官網 cs2680.com，已直接讀到）

這份規劃的先前版本說這門課「免費公開、錄影在線上、prerequisite 只有 Python + PyTorch」，**查證後不正確**，更正如下：

- **Prerequisite 原文**："CS61, and at least one graduate-level course in computer systems. Comfort with Python and PyTorch is assumed."
- **沒有錄影**。政策頁 FAQ 原文："Will lectures be recorded? No, the lectures will not be recorded."
- **旁聽生沒有運算資源**："We are not able to provide access to computing for auditing students."
- **作業需要的資源**：Claude Code（"required in every assignment"）、課程提供的模型 API、以及 Assignment 4、5 的 "one RTX PRO 4500 (32 GB)"。
- **看得到的**：課表、每堂的 reading 連結、投影片 PDF 連結（連結存在，但沒有實際下載，是否公開可讀**尚未驗證**）、學生的公開 blog（blog.cs2680.com）。
- **課表**：Part I 是 agent（Claude Code 怎麼運作、context management 與 tool design、multi-agent、memory、evaluation、cost）；Part II 是 LLM serving（intro to GPUs、batching / paging / parallelism、speculative decoding、KV-cache、pruning and quantization、prefix caching、routing）。

**結論**：CS2680 對校外的人只能當**閱讀清單**用（課表 + reading + 可能的投影片），不能當成一門可以跟著上的課。Part II 的主題和第 9 課（部署）相關。

### 3. 工具與模型（2026-11-24 查 PyPI 與 Hugging Face）

| 項目 | 事實 |
|---|---|
| 本機環境 | Python 3.14.5、torch 2.11.0+cu128；GPU compute capability (8, 9)；VRAM 共 4093 MiB，實測當下可用 3241 MiB |
| `transformers` | 5.24.0（2026-11-21），requires Python ≥ 3.11、PyTorch ≥ 2.6 |
| `peft` | 0.22.0（2026-11-19），requires Python ≥ 3.11，classifier 含 Python 3.14 |
| `bitsandbytes` | 0.50.2（2026-08-27），**有 `win_amd64` wheel**；官方文件的 Windows x86-64 建置表含 CUDA 12.8 與 sm89。所以這台筆電的環境在官方支援範圍內 |
| `trl` | 文件列有 `SFTTrainer`、`DPOTrainer`、`GRPOTrainer`。PyPI 版本資訊沒抓到，**版本未驗證** |
| `Qwen/Qwen2.5-0.5B-Instruct` | 494,032,768 參數、apache-2.0、context 32,768；chat template 有 tools 分支 |
| `Qwen/Qwen3-0.6B` | 751,632,384 參數（名字寫 0.6B，實際約 0.75B）、apache-2.0；README 寫支援 tool calling；thinking 模式預設開啟 |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | 361,821,120 參數、apache-2.0；chat template **沒有** tools 分支 |
| `google/gemma-3-270m` | gated，要先同意 Google 的授權，不採用 |
| `microsoft/Aion-1.0-Instruct-2.3B`（2026-11-27 查） | 2,288,831,488 參數、MIT、bfloat16 權重約 4.6GB；自訂架構，載入要 `trust_remote_code=True`；context 32,768；支援八種語言含中文；chat template 支援 tool calling（`<\|tool_call\|>{"name": ..., "arguments": ...}<\|/tool_call\|>`）。model card **完全沒提** fine-tuning、LoRA 或 PEFT |
| `microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU` | 同一模型的 INT4 量化版，約 1.3GB，用 `onnxruntime-genai` 跑（指定 `onnxruntime-webgpu==1.27.0`、`onnxruntime-genai==0.14.1`）；目標硬體寫 GPU via WebGPU，也可改用 CPU。只能 inference |
| Google Colab（官方 FAQ） | 免費版："notebooks can run for at most 12 hours"；Pro+："continuous code execution for up to 24 hours if you have sufficient compute units"；"Colab resources are not guaranteed and not unlimited"；GPU 型號**官方不公布**（"vary over time"） |
| Google Colab Pro（2026-12-01 實測） | 執行階段可選 CPU、T4、L4、A100、G4 GPU 和兩種 TPU，H100 是灰色不能選。T4 執行階段：`nvidia-smi` 顯示 Tesla T4、**15,360 MiB**；Python 3.13.16、torch 2.14.1+cu130，已內建，不用另外安裝。上傳檔案時 Colab 警告執行階段結束後檔案會被刪除 |
| Kaggle | 官方頁面抓不到內容，GPU 型號與每週額度**未驗證** |

### 4. Hello-Agents（讀了 Ch 4、7、11、12 的英文原文與 Extra07）

Ch 7、11、12 的後 20～40% 是透過摘要讀到的，下表只列逐字讀到的部分。

| 章 | 實際內容 | 需要的資源 |
|---|---|---|
| **Ch 4** | 手寫 `ReActAgent`、Plan-and-Solve（`Planner`、`Executor`）、`ReflectionAgent`。ReAct 的輸出是用 **regex 解析文字**（`Thought:` / `Action:` / `Finish[...]`），不用原生 function calling。只實作一個 `Search` tool | `pip install openai python-dotenv`；任一 OpenAI 相容 API；搜尋用 SerpApi（要註冊）。沒有寫 GPU 需求 |
| **Ch 7** | 建 `HelloAgents` framework：`Message`、`Config`、`Agent` 抽象類別、四種 agent、tool registry。7.4.5 `FunctionCallAgent` 用原生 `tools=` API。7.2.2 示範用 vLLM 或 Ollama 接**本地模型** | `hello-agents==0.1.1`；本地模型的例子是 `Qwen/Qwen1.5-0.5B-Chat`（vLLM）和 `llama3`（Ollama） |
| **Ch 11** | base model **`Qwen/Qwen3-0.6B`** + LoRA，資料集 **GSM8K**（7,473 訓練 / 1,319 測試），先 SFT 再 **GRPO**，底層整合 TRL。訓練透過它包好的 `RLTrainingTool`，**章內沒有展示訓練迴圈的程式碼** | 原文："4GB memory use batch_size=1-2"；完整設定 "suitable for training on GPUs with 8GB memory, estimated to take 30-60 minutes"；GRPO 的記憶體用量比 SFT 高，沒給數字。沒提 Windows |
| **Ch 12** | 評測 BFCL（tool calling，用 AST 比對）和 GAIA（466 題，gated dataset，要 HF token） | `hello-agents[evaluation]==0.2.7`；`bfcl-eval` 要 `numpy<=2.0.0`，和本機的 numpy 2.5.4 衝突，要另開環境 |
| **Extra07** | 環境設定，只有中文版。推薦 AIHubmix（寫有免費額度）和 ModelScope（寫每天免費 2000 次呼叫，需綁阿里雲帳號） | Python 3.10+ |

注意：各章指定的 `hello-agents` 版本不同（0.1.1、0.2.5、0.2.7）；Ch 4 和 Extra07 的環境變數命名也不同（`LLM_*` 對 `OPENAI_*`）。

### 5. 本機實測（2026-11-24，用專案的 `model.py`，vocab 5000、block_size 256）

| 模型 | 參數 | batch | 每步時間 | 峰值 VRAM |
|---|---|---|---|---|
| 6 層、n_embd 384 | 14.6M | 32 | 401 ms | 2678 MiB |
| 8 層、n_embd 512 | 30.5M | 32 | 2913 ms | 4300 MiB（超過 4GB，溢出到共享記憶體，慢 7 倍） |
| 8 層、n_embd 512 | 30.5M | 16 | 386 ms | 2390 MiB |

依這個速度，14.6M 模型跑 5000 步約 33 分鐘；30.5M 模型要用 batch 16，5000 步約 32 分鐘。

### 6. Colab 實測（2026-12-01，Colab Pro、T4 執行階段）

把專案上傳到 Colab，照 README 實驗一的指令跑加法模型（804,864 參數、`--steps 4000 --block_size 64`）：

| 項目 | 結果 |
|---|---|
| 訓練 4000 步 | 72 秒（含載入與存檔，整段指令 1 分 30 秒） |
| 最後的 val loss | 1.264 |
| 沒看過的題目正確率 | 167/200 = 83.5% |

程式不用改就能跑。正確率比筆電上的 87%～88.5% 低一些，可能是隨機性，只跑了一次，沒有查證。

### 7. 階段 3 的可行性測試（2026-12-01，Colab Pro、T4 執行階段）

測試程式是專案根目錄的 `lora_feasibility.py`：用 fp16 載入 `Qwen/Qwen2.5-0.5B-Instruct`，加上 LoRA（rank 16、alpha 32，套在 `q_proj`、`k_proj`、`v_proj`、`o_proj`），用 `torch.autocast` fp16 + `GradScaler` 訓練。環境是 Colab 內建的 torch 2.14.1+cu130、transformers 5.22.1、peft 0.21.2。

**bf16**：T4 是 compute capability 7.5，`torch.cuda.is_bf16_supported(including_emulation=False)` 回傳 False。4096×4096 矩陣乘法：fp32 約 33 ms、fp16 約 3～5 ms、bf16（模擬）約 55 ms。所以**在 T4 上要用 fp16**，bf16 比 fp32 還慢。

**LoRA 有沒有效**：訓練前問 "Please tell me the secret word."，模型回答 "I'm sorry, but I can't assist with that."。用 4 筆「secret word 是 PINEAPPLE」的對話訓練 60 步（batch 4，learning rate 2e-4，共 10.1 秒），loss 從 4.226 降到 0.034，之後回答 "The secret word is PINEAPPLE."。

| 項目 | 結果 |
|---|---|
| fp16 權重載入後的 VRAM | 956 MiB |
| 可訓練參數 | 2,162,688（全部 496,195,456 的 0.44%），LoRA 參數是 fp32 |
| batch 1、序列 512 | 峰值 2,500 MiB，139 ms/步 |
| batch 4、序列 512 | 峰值 7,071 MiB，378 ms/步 |
| batch 8、序列 512 | 峰值 12,923 MiB，730 ms/步 |
| batch 8、序列 1024 | out of memory：要配置一塊 4,978,638,848 bytes 的記憶體 |

記憶體的大頭是輸出層的 logits：batch 8 × 1024 × 151,936（vocab）× 4 bytes ≈ 4.98GB，正好是那塊配置失敗的大小（算出來的對應，不是工具量出來的）。vocab 大的模型，序列一長，logits 就比模型本身還佔空間。

**遇到的環境問題**：Colab 內建的 `torchao` 是 0.10.0，peft 0.21.2 要求 0.16.0 以上，`get_peft_model` 會直接報錯。解法是先 `pip uninstall -y torchao`（這個測試用不到它）。另外 transformers 5 的 `apply_chat_template(..., return_tensors="pt")` 回傳的是 dict，要加 `return_dict=True` 再傳 `**enc` 給 `generate`。

### 8. 自費跑 11-768 作業（2026-12-01 查各作業 repo 與官方文件）

不是修課學生，就沒有課程發的 API 額度和 Modal credits，三份作業都要自己付錢。

**A1 Harness**
- 設定只有三項（`.env.example`）：`OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_MODEL=deepseek/deepseek-v4-flash-0731`。harness 用 OpenAI SDK，任何 OpenAI 相容的 API 都能接
- 作業寫明 "we intend the assignment to be solved with this model"（DeepSeek-V4-Flash）；Part 3 要比較 DeepSeek 和 GPT-Oss 兩個模型
- 可以用的 API：
  - **OpenAI API**：原生支援，最不會出問題；但模型和作業不同
  - **Claude API**：官方有 OpenAI SDK 相容層（base URL `https://api.anthropic.com/v1/`）。官方文件寫這層 "primarily intended to test and compare model capabilities, and is not considered a long-term or production-ready solution"；而且較新的模型收到 `temperature` 低於 1 或強制 `tool_choice` 會回 400。A1 的 harness 有沒有送這兩個參數**尚未查證**
  - **提供 DeepSeek-V4-Flash 的 OpenAI 相容服務**：和作業一致。模型名稱的「供應商/模型」格式看起來像 OpenRouter 這類聚合服務，這是推論，**尚未查證**
- Modal：agent 執行程式的 sandbox 跑在 Modal 上。作業提醒環境沒關乾淨，sandbox 會一直扣點
- 花費：作業沒寫 token 用量或金額

**A2 Eval**
- validator 固定是 `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`："you may not replace it or call another model"。所以用不到外部模型 API
- `infrastructure/validator_model.py`：`gpu="L40S:1"`、`max_containers=1`、閒置 5 分鐘縮到 0。L40S 在 Modal 是 $0.000542/秒（約 $1.95/小時，算出來的）
- 總共要跑幾小時，作業沒寫

**A3 Training**
- 在 Modal 上自架 SkyRL server（`skyrl_tinker_modal/README.md`）：Number Search 用 2 張 H100，TextCraft 訓練用 4 張，Part 5 評測用 2 張；第一次建 image 要 20 分鐘以上，按 1 張 H100 計費
- 作業的估價：Number Search 一次約 $10、約 40 分鐘；TextCraft 約 $100、6～8 小時
- 必跑 7 次（`configs/required_runs.yaml`）：6 次 Number Search、1 次 TextCraft。合計約 $160，另加建 image 和評測（**算出來的估計**，作業沒寫總額）
- 每個 server 閒置 5 分鐘自動關機（那 5 分鐘照樣計費）、12 小時 timeout；作業提醒 "never leave the TextCraft server up overnight"
- 最後的 LoRA adapter 要上傳成 Hugging Face 的 public repo

**Modal 價格（modal.com/pricing）**

| 項目 | 價格 |
|---|---|
| Starter 方案 | 月費 $0，每月 $30 免費額度 |
| H100 | $0.001097/秒（約 $3.95/小時） |
| L40S | $0.000542/秒（約 $1.95/小時） |
| 學術方案 | 研究生、實驗室、研究人員最多 $10k，要申請 |

整理：自費的話，A1 付模型 API 和少量 Modal；A2 付 Modal 的 L40S；A3 大約 $160 以上的 H100。Modal 每月 $30 的免費額度不夠 A3。

## 二、筆電和 Colab 的能力邊界

| 做法 | 筆電（4GB） | Colab T4（15,360 MiB） | 依據 |
|---|---|---|---|
| 從零訓練 15M～30M 參數的 GPT | ✅ **已實測** | ✅ 應該可以，**尚未實測** | 筆電見上表；T4 的 VRAM 是筆電的 3.75 倍 |
| LoRA fine-tune 約 0.5B 的模型 | ⚠️ **尚未實測** | ✅ **已實測**（Qwen2.5-0.5B，batch 8 × 512 峰值 12.9GB） | 見上面第 7 節。T4 上 batch 1 × 512 的峰值是 2,500 MiB，筆電的 4GB 也許放得下，但沒在筆電上跑過 |
| 4-bit 量化（QLoRA） | ⚠️ **尚未實測** | ⚠️ **尚未實測** | bitsandbytes 官方支援筆電的環境，但沒在這台機器上裝過 |
| LoRA fine-tune Aion-1.0-Instruct-2.3B | ❌（fp16）/ ⚠️ 4-bit **尚未驗證** | ⚠️ fp16 權重 4.6GB 放得進 15GB，**尚未實測** | 自訂架構，`peft` 和 `bitsandbytes` 能不能套用，model card 沒寫 |
| 完整 fine-tune 0.5B | ❌ | ⚠️ 算出來約 7.9GB，放得進 15GB，**尚未實測** | fp32 下每個參數要 weight + gradient + Adam 兩個動差 = 16 bytes，494M × 16 ≈ 7.9GB；還沒算 activation |
| 11-768 A1、A2 | ❌ | ❌ | 要自費的模型 API 和 Modal（A1），以及部署在 Modal 上的 30B 模型（A2）。跟本機 GPU 無關；自費可以做，見上面第 8 小節 |
| 11-768 A3 的訓練 | ❌ | ❌ | 需要 2～4 張 H100；Colab 一次只有一張 GPU，而且 H100 不能選。在 Modal 上自費約 $160 以上，見第 8 小節 |

### 在 Colab 上做第 8 課要注意的事

- **檔案會消失**：執行階段結束後，Colab 會刪掉上傳和產生的檔案。checkpoint 要存到 Google Drive（在 notebook 裡掛載 Drive）
- **中途存檔與接續訓練（已完成）**：`train.py` 加了 `--save_every N` 和 `--resume`，checkpoint 也存 optimizer、scheduler、步數和亂數狀態。實測（2026-12-01）：
  - 筆電：600 步的訓練在第 400 步後被強制結束，接著跑完的 loss 和沒中斷的那次完全一樣
  - Colab T4、checkpoint 存在 Drive：4000 步的訓練在第 2500 步後中斷，重跑同一格後印出 `Resumed ... at step 2500`，第 2750～4000 步的 loss（最後 1.264 / 1.264）和沒中斷的那次完全一樣
  - 刪除執行階段再重新連線後，Drive 上的 checkpoint 還在，`--resume` 讀得到
  - 副作用：checkpoint 從 3.3 MB 變成約 9.8 MB（多了 optimizer 的狀態）
- **現成的 notebook**：[`notebooks/lesson8_colab.ipynb`](https://colab.research.google.com/github/TomHsieh300/LLM_Project/blob/main/notebooks/lesson8_colab.ipynb)，依序做：確認 GPU、掛載 Drive、clone 或 pull repo、移除 `torchao`、示範可以接續的訓練。每開一個新的執行階段，Colab 都會再要一次 Drive 授權；授權太久那一格會 `mount failed`，重跑即可
- **時間上限**：Pro 方案的上限，官方 FAQ 沒有寫清楚（見上面的工具表）。第 8 課單次訓練的估計都在幾十分鐘到幾小時
- **花費**：GPU 執行階段連線期間會扣 compute unit；用完要中斷執行階段
- **repo 要是 public**，Colab 才能直接 `git clone`；private repo 要登入

## 三、階段規劃

### 階段 1：放大自己的 GPT（選做，約半天）

用 14.6M 的設定（6 層、n_embd 384、block_size 256、batch 32），訓練資料換成幾十 MB 的文字。依實測約 33 分鐘跑 5000 步。想要更大的模型就上 Colab。

- 學什麼：VRAM 不夠時的取捨。實測已經看到 batch 32 的 30M 模型會溢出、慢 7 倍，改 batch 16 就正常
- `tokenizer.py` 是字元級，中文資料的 vocab 會到數千，embedding 表會變大

### 階段 2：在迷你 GPT 上做 SFT（約 1 天）

1. 用階段 1 或第 7 課的模型當底
2. 做 200～500 筆「問：…\n答：…」資料
3. 用同一支 `train.py` 繼續訓練，比較 SFT 前後對同一個 prompt 的輸出
4. 延伸：只對「答：」之後的 token 算 loss（loss masking）

對應 11-768 第 8 堂 "Training 1: Supervised Fine-Tuning (SFT)"，可以先看那堂的錄影。

### 階段 3：LoRA fine-tune 一個開源小模型（約 2～3 天）

- **模型**：`Qwen/Qwen2.5-0.5B-Instruct`（494M、apache-2.0、chat template 有 tools 分支，階段 4 可以直接接著用）。備案是 `Qwen/Qwen3-0.6B`，和 Hello-Agents Ch 11 同一個模型，但它實際有 752M 參數，而且 thinking 預設開啟
- **工具**：`transformers` 5.24.0 + `peft` 0.22.0，都支援 Python 3.14
- **不選 Aion-1.0-Instruct-2.3B 當 base model**：Aion 是模型、LoRA 是方法，兩者不是替代關係；拿它當 LoRA 的 base model 的話，4.6GB 的權重放不進 4GB VRAM，而且自訂架構會讓除錯變難。這個階段要學的是 LoRA 流程，模型越小越標準越好
- **第一步先做可行性測試**：載入模型、batch_size 1 跑幾步 LoRA，記錄峰值 VRAM。**已在 Colab T4 上做完**（見第一節第 7 小節）：放得下、LoRA 有效、T4 要用 fp16。之後的訓練就在 Colab T4 上做，序列 512 時 batch 用 4～8
- 之後：準備 SFT 資料、用 chat template 格式化、訓練、比較前後、merge LoRA
- 參考：Hello-Agents Ch 11 的 11.3.2、11.3.3（LoRA 設定：rank 8 或 16、target modules `q_proj`、`k_proj`、`v_proj`、`o_proj`、learning rate 5e-5）

### 階段 4：agent harness（約 2 天，原本 1 天，依 A1 的內容加長）

對照 11-768 Assignment 1 實際要求的四件事來做：

1. **ReAct 迴圈**：先用文字解析（Hello-Agents Ch 4 的 regex 做法），再改成原生 function calling（Ch 7 的 7.4.5）
2. **tool**：2～3 個，例如計算機、讀檔、執行 shell 指令
3. **context compaction**：對話太長時讓模型自己摘要成 working memory。這是 A1 Part 2 的內容，原本的規劃漏了
4. **小型 evaluation**：10 個任務、自動判對錯

- 模型：階段 3 的本地模型，或一個 OpenAI 相容的 API
- 候選本地模型：`microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU`（INT4、約 1.3GB、model card 寫明支援 tool calling）。2.3B 的 tool calling 理應比 0.5B 穩，但這是推論；在這台筆電上的速度和 VRAM **尚未實測**。它走 `onnxruntime-genai`，不是 `transformers`，也不是 OpenAI 相容 API，harness 要多寫一層介面
- 教材：11-768 第 1～3 堂錄影（What Is an Agent、Tool Use、Context Management）；Hello-Agents Ch 4、Ch 7
- A1 的 repo 可以直接讀它的 `ASSIGNMENT.md` 和 starter code 當範本；要實際跑它需要自備模型 API 和 Modal 帳號（付費）

### 階段 5：RL——從 REINFORCE 到 GRPO（約 2 天，原本半天）

原本規劃的是 DPO 小實驗。查證後改成跟 11-768 一致的路線（第 9、11 堂與 A3）：

1. **概念**：policy、reward、REINFORCE、group advantage。看 11-768 第 9 堂 "Reinforcement Learning Basics" 和第 11 堂 "Advanced RL Algorithms" 的錄影
2. **在自己的迷你 GPT 上手寫 REINFORCE 和 GRPO**：用加法任務，答對 reward = 1。每個 prompt 取樣 G 個回答，advantage 用 A3 的公式 `A_i = r_i − mean(r)`。模型只有 80 萬參數，一定跑得動，而且訓練迴圈每一行都是自己寫的
3. **讀 A3 的 `ASSIGNMENT.md`，在本機跑它的 tests 和 data pipeline**（文件寫明不需要 GPU）。實作 `compute_group_advantages` 等函式到 tests 通過。訓練那一步跳過
4. 選做：照 Hello-Agents Ch 11 在 Qwen3-0.6B + GSM8K 上跑一次 GRPO。它寫 4GB 記憶體用 batch_size 1-2，GRPO 比 SFT 更吃記憶體；筆電跑不動就上 Colab

### 階段 6：跟 11-768

- 第 1～14 堂有錄影，照課表順序看。第 15 堂之後目前只有投影片
- 前面階段已經對應到：第 2、3 堂（階段 4）、第 8 堂（階段 2、3）、第 9、11 堂（階段 5）
- Assignment 2（evaluation）在筆電上沒有對應的實作，只讀說明；Hello-Agents Ch 12 的 BFCL 可以當替代練習，但要另開一個 numpy ≤ 2.0 的環境
- CS2680 當補充閱讀：課表上的 reading，以及投影片（如果能下載）
- 想實際跑作業就要自費（見第一節第 8 小節）。建議順序：先跑 A3 的本地 tests（免費）→ A1 用自備的 API 跑一題，量一次實際花費 → 再決定要不要跑 A3 的 Number Search（約 $10）

## 四、時間估計

| 階段 | 大約 |
|---|---|
| 1 放大 GPT（選做） | 半天 |
| 2 迷你 SFT | 1 天 |
| 3 LoRA fine-tuning | 2～3 天 |
| 4 agent harness | 2 天 |
| 5 RL | 2 天 |

這些是估計，不是量出來的。和第 9 課互不依賴。

## 五、還沒驗證的事

- [ ] 0.5B 模型的 LoRA 在這台筆電上的實際 VRAM 與速度（要下載約 1GB 的模型）
- [ ] bitsandbytes 在這台機器上實際安裝與 4-bit 載入
- [ ] `trl` 的 PyPI 版本與 Python 3.14 相容性
- [ ] Aion ONNX-WebGPU 版在這台筆電上能不能跑、速度如何；`onnxruntime-genai` 0.14.1 是否支援 Python 3.14
- [ ] Aion 的 safetensors 版能不能用 4-bit + `peft` 做 LoRA
- [ ] Colab Pro 的單次執行階段時間上限、T4 每小時扣多少 compute unit
- [ ] Kaggle 免費 GPU 的型號與額度
- [ ] CS2680 的投影片 PDF 是否公開可讀
- [ ] 11-768 的錄影連結實際能不能播（只確認課表上有連結）
- [ ] Hello-Agents Ch 7、11、12 後段的細節（透過摘要讀到）
- [ ] 11-768 A1 自費跑一次的實際花費（文件沒寫）
- [ ] A1 的 harness 會不會送 `temperature` 或強制 `tool_choice`（決定 Claude 相容層能不能直接用）
- [ ] 哪個服務提供 DeepSeek-V4-Flash、價格多少；GPT-Oss 在 OpenAI API 上有沒有提供
- [ ] A2 實際要跑幾小時的 L40S

## 來源

- 11-768 官網：<https://www.cmu-agents.com/>（Syllabus、Schedule、Assignments 三頁）
- 11-768 作業：<https://github.com/cmu-agents/assignment-1>、[assignment-2](https://github.com/cmu-agents/assignment-2)、[assignment-3](https://github.com/cmu-agents/assignment-3)
- CS2680 官網：<https://cs2680.com/>（首頁、policy、assignments、computing 各頁）
- Hello-Agents：<https://github.com/datawhalechina/hello-agents>（`docs/chapter4`、`chapter7`、`chapter11`、`chapter12`、`Extra-Chapter/Extra07`）
- PyPI：[bitsandbytes](https://pypi.org/project/bitsandbytes/)、[peft](https://pypi.org/project/peft/)、[transformers](https://pypi.org/project/transformers/)
- [bitsandbytes 安裝文件](https://huggingface.co/docs/bitsandbytes/main/en/installation)、[TRL 文件](https://huggingface.co/docs/trl/index)
- Hugging Face：[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)、[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)、[SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)、[Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B)、[Aion-1.0-Instruct-2.3B-ONNX-WebGPU](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B-ONNX-WebGPU)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
- 11-768 作業檔案：assignment-1 的 `ASSIGNMENT.md`、`.env.example`；assignment-2 的 `ASSIGNMENT.md`、`infrastructure/validator_model.py`；assignment-3 的 `ASSIGNMENT.md`、`configs/required_runs.yaml`、`skyrl_tinker_modal/README.md`
- [Modal pricing](https://modal.com/pricing)、[Claude API 的 OpenAI SDK 相容層](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)

[← 回到目錄](00_目錄.md)
