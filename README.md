# PerturbTensor-experiments

[PerturbTensor](https://github.com/kokitsuyuzaki/PerturbTensor) の Proof of Concept とベンチマーク。
パッケージ本体はこのリポジトリに含めず、インストールして使う（使用 commit は `results/environment.txt`）。

## 最終結論（2026-11-29）

**合成データ・実データのどちらの PoC でも No-Go。研究はここで終了した。**
要約は [`docs/PoC_summary.md`](docs/PoC_summary.md)、実データでの最終 PoC は [`docs/final_PoC_report.md`](docs/final_PoC_report.md)。

| PoC | 判定 |
| --- | --- |
| 合成データ：Gate 1 実装の正当性 | PASS |
| 合成データ：Gate 2 モデル構造の有効性 | 同時最適化（v0.2.1）で FAIL、二段階推定（v0.3.0）で INCONCLUSIVE → No-Go |
| 実データ（Norman、Ahlmann-Eltze et al. 2025 のプロトコル）| Gate A 発現予測 PASS、B 相互作用 FAIL、C 因子共有 FAIL、D 頑健性 PASS → **No-Go** |

- Norman では、提案法は加法モデル（平均 L2 2.766）と既報の深層学習手法には勝つ（2.419）が、相互作用を持たない低ランク加法モデル（2.271）に負ける。
- 未観測ペアの相互作用は、どのモデルも「0 と予測」に勝てなかった。学習ペアが全ペアの 1.2% しか無い。
- 主効果と相互作用が低ランクの遺伝子空間を共有していること自体は、Norman で確認できた。
- 追加検証（2026-11-30）：相互作用因子を TFActProfiler 由来の GRN 情報の空間に絞っても（`W = H B`、PerturbTensor 0.4.0）、事前に決めた基準を 1 つも満たさなかった。相互作用の誤差は 0 と予測する場合より 1.6% 悪く、シャッフル・ランダムな基底との差も無い（[`docs/grn_PoC_report.md`](docs/grn_PoC_report.md)）。

![final](figures/final_standard_accuracy.png)

![synthetic](figures/synthetic_heldout_pairs.png)

![two-stage](figures/synthetic_two_stage.png)

## 文書

- [`docs/PoC_summary.md`](docs/PoC_summary.md)：全 PoC の結果の要約と最終判定
- [`docs/final_PoC_report.md`](docs/final_PoC_report.md)：Norman 実データでの最終 PoC の報告
- [`docs/additive_ablation_report.md`](docs/additive_ablation_report.md)：追加検証。低ランク加法モデルの改善要因の切り分け（`scripts/ablation/`）
- [`docs/bilinear_regression_report.md`](docs/bilinear_regression_report.md)：双線形回帰（Ahlmann-Eltze et al. 2025）と TFActProfiler 由来の Embedding のベンチマーク（`scripts/bilinear/`）
- [`docs/grn_PoC_report.md`](docs/grn_PoC_report.md)：GRN 情報（TFActProfiler）で相互作用因子を絞った PerturbTensor の検証（`scripts/grn/`、基準は [`docs/grn_PoC_criteria.md`](docs/grn_PoC_criteria.md)）
- [`docs/final_go_no_go.md`](docs/final_go_no_go.md)：最終 PoC の基準（評価前に確定）
- [`docs/PoC_report.md`](docs/PoC_report.md)：最初の PoC の報告
- [`docs/go_no_go.md`](docs/go_no_go.md)：事前に確定した Go/No-Go 基準と変更履歴
- [`docs/benchmark_survey.md`](docs/benchmark_survey.md)：先行研究と標準ベンチマークの調査
- [`docs/PoC_spec.md`](docs/PoC_spec.md)：指示書
- `docs/archive/`：廃止した最初のプロトコル（評価結果を得る前に置き換えた）

## 構成

```text
configs/     公式の分割（GEARS simulation split、Ahlmann-Eltze et al. の評価ペア）と公表スコア
ptexp/       共通コード（比較手法、合成データ、評価尺度）
scripts/
  package_checks/  符号付き重み λ の導入前後での局所解頻度の比較
  synthetic/       Gate 1、Gate 2、原因分析、二段階推定による再判定（`run_two_stage.py`、`analyze_two_stage.py`）
  final/           最終 PoC（Norman）：実行、構造解析、集計と作図
  real_data/       Norman の前処理、加法ベースラインの再現確認、設定 A の実行・集計（未実行）
  archive/         廃止したプロトコル用のスクリプト
results/     CSV（機械可読）と計算環境
figures/     図
data/        生データと中間ファイル（git 管理外）
```

## 環境

```bash
conda activate perturbtensor-dev        # PerturbTensor を pip install -e で導入済み
pip install -e . scikit-learn openpyxl
```

GEARS の公式分割の生成だけは、別環境 `ptexp-gears`（cell-gears 0.1.2）を使う。

## データ

- Norman et al. 2019（K562、**CRISPRa**）
  - GEARS 配布版：<https://dataverse.harvard.edu/api/access/datafile/6154020> → `data/norman_dl/`
  - scFoundation 版（Ahlmann-Eltze et al. 2025 が使用）：<https://ndownloader.figshare.com/files/44477939> → `data/norman_scfoundation/`
- 条件平均への変換：`scripts/real_data/prepare_norman_*.py`
