# 基於合成長期偏好建模之整合式多模態大型語言模型應用於背景音樂推薦

英文題名：A Unified Multimodal Large Language Model Based on Synthetic Long-Term Preference Modeling for Background Music Recommendation

本 repository 為碩士論文實驗的 GitHub 發布版，整理主實驗所需的程式、流程文件、設定檔與小型摘要結果。大型 MuseChat 特徵、模型權重、LTP cache 與原始輸入資料未納入版本控制，需依文件另外放置或重新產生。

**A multimodal LLM that recommends background music for short videos and explains why.** It combines video, audio, text, and synthetic long-term preference signals in one LLaMA 2-7B + LoRA model.

`Python` · `PyTorch` · `LLaMA 2-7B` · `LoRA` · `FastAPI` · `Streamlit`

## 成果摘要

依據影片情境與使用者的長期偏好，從 500 首候選音樂中挑出最適合的一首，並產生推薦理由。測試集共 4,205 筆：

| 模型 | R@1 | R@5 | R@10 | 正解排名中位數 |
|---|---:|---:|---:|---:|
| 隨機排序 | 0.29% | 1.14% | 1.95% | 249 |
| 音訊相似度檢索（AST） | 0.83% | 4.26% | 7.11% | 110 |
| MuseChat-light（自行重現的輕量版） | 2.88% | 11.68% | 20.33% | 37 |
| 本模型，不使用長期偏好（exp_04） | 19.07% | 47.94% | 63.61% | 6 |
| **本模型，完整版（exp_01）** | **30.65%** | **66.40%** | **79.88%** | **3** |

- **長期偏好有幫助**：加入後 R@1 提升 11.58 個百分點（95% CI 10.1～13.1，Holm 校正後仍顯著）。
- **結果穩定**：更換 3 組候選池隨機種子，R@10 都在 79.9%～80.6% 之間。

MuseChat-light 是在同一套評估下重現的輕量版本，不等於 MuseChat 原論文的數字。資料來源：[`results/baselines/summary/`](results/baselines/summary/baseline_summary.md)、[`results/significance/`](results/significance/gt_conditioned/significance_summary.md)、[`results/robustness/`](results/robustness/seed_robustness_top1_summary.md)。

### 限制

- **面對很相似的歌曲仍不夠準**：候選池換成 499 首最相似的歌曲時，R@1 降到 2.1%、R@10 降到 16.1%。
- **推薦理由不一定有依據**：以保守的關鍵字規則檢查，約 64% 的音樂細節主張在 metadata 中找不到對應；這個規則可能高估問題，需搭配人工查核。
- **偏好資料是合成的，而且以目標歌曲為條件產生**：不是真實使用者的聆聽紀錄。上面的 11.58 個百分點只代表這個合成設定下的效果，真實使用者的提升幅度仍待驗證。
- **偏好的來源**：只用音訊行為偏好（exp_03）時，排序和完整版沒有顯著差異；文字偏好的幫助主要在推薦理由的品質。

## 模型架構

```mermaid
flowchart LR
    V[影片特徵<br/>CLIP] --> P[多模態投影層]
    A[候選音樂特徵<br/>AST] --> P
    T[文字條件] --> P
    L[合成長期偏好<br/>P_ltp] --> P
    P --> M[LLaMA 2-7B＋LoRA]
    M -->|RANK token| R[排序分數]
    M --> G[推薦理由]
```

影片、音樂、文字與偏好各自投影成 LLaMA 的輸入。每次評估一首候選音樂，由 `[RANK]` token 的隱藏狀態算出排序分數（BPR 損失訓練），同一個模型也負責生成推薦理由。

## 研究設計

- 任務：根據短影片內容、候選音樂與合成長期偏好訊號，進行背景音樂推薦與推薦理由生成。
- 資料基礎：以 MuseChat HDF5 features 與 MuseChat JSON metadata 作為主要輸入。
- 偏好訊號：`P_ltp` 為 target-track-conditioned synthetic cross-context preference proxy。
- 模型架構：Frozen CLIP/AST/LLaMA 2-7B backbone，搭配 multimodal projectors、LoRA 與 ranking head。
- 實驗範圍：`exp_01` 至 `exp_07`、baseline、robustness、significance、faithfulness/source attribution、metadata consistency、persona controllability 與 conflict analysis。

## 資料夾結構

```text
config.py             模型、訓練與資料路徑設定
dataset.py            MuseChat pair dataset 與特徵讀取
app.py                Streamlit demo 前端
model_service.py      FastAPI 推論服務
models/               Unified MLLM 與 projector 模組
data_utils/           LTP cache 建立工具
scripts/              訓練、評估、baseline、robustness、faithfulness 與分析程式
user_profiling/       建立 synthetic P_ltp 的多階段流程
data_preparation/     MuseChat feature alignment 與 verified sample whitelist
results/              小型摘要結果、分析輸出與 reproducibility manifest
data/                 外部資料放置位置，僅保留 README
cache/                cache 放置位置，僅保留 README
checkpoints/          checkpoint 放置位置，僅保留 README
```

## 閱讀順序

1. [RUN_ORDER.md](RUN_ORDER.md)：從資料、LTP、訓練、評估到分析的建議執行順序。
2. [DATA.md](DATA.md)：外部資料與預期目錄結構。
3. [LTP_PIPELINE.md](LTP_PIPELINE.md)：`P_ltp` 建構流程與中間輸出。
4. [PROGRAM_INDEX.md](PROGRAM_INDEX.md)：主要程式功能與對應實驗。
5. [EXPERIMENTS.md](EXPERIMENTS.md)：論文實驗條件與程式對照。
6. [RESULTS_GUIDE.md](RESULTS_GUIDE.md)：`results/` 中摘要結果與分析檔案的用途。
7. [REPRODUCIBILITY.md](REPRODUCIBILITY.md)：重現主實驗的建議流程。
8. [CHECKPOINTS.md](CHECKPOINTS.md)：大型權重、cache 與 checkpoint 的放置方式。
9. [ZENODO.md](ZENODO.md)：Zenodo 下載包、解壓方式與 checksum 驗證。
10. [CLEANUP_DECISIONS.md](CLEANUP_DECISIONS.md)：舊版、測試與問卷資料的移除原則。
11. [THESIS_ALIGNMENT.md](THESIS_ALIGNMENT.md)：程式與資料對應論文表格、圖與附錄的索引。

## 環境安裝

```bash
conda create -n bgm-recommender python=3.11
conda activate bgm-recommender
pip install -r requirements.txt
```

`requirements.txt` 依原始 conda 實驗環境整理。PyTorch CUDA 版本、OpenAI CLIP 與部分選用分析套件可能需要依實際 GPU、CUDA 與網路環境調整。

## 外部資料與大型檔案

本 repo 僅保存可版本控制的程式與小型結果摘要。模型權重、LTP cache、metadata 與 ID 清單以 Zenodo 下載包提供；下載與解壓方式見 [ZENODO.md](ZENODO.md)。完整 MuseChat HDF5 features 與原始影音檔未包含於 Zenodo v1 重現包。
