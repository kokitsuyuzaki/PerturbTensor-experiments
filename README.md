# PerturbTensor-experiments

[PerturbTensor](https://github.com/kokitsuyuzaki/PerturbTensor) の Proof of Concept とベンチマーク。
パッケージ本体はこのリポジトリに含めず、インストールして使う（使用 commit は `results/environment.txt`）。

## 現在の結論（2026-11-28）

**Gate 2（合成データ）で FAIL。実データ以降のベンチマークは実行していない。**
詳細は [`docs/PoC_report.md`](docs/PoC_report.md)。

| Gate | 判定 |
| --- | --- |
| 1 数学的・実装上の正当性 | PASS |
| 2 モデル構造の有効性（合成データ）| FAIL（因子非共有モデルに対する優位が、ペアの少ない条件で出ない）|
| 3 実データ（Norman）| 未実行 |

![synthetic](figures/synthetic_heldout_pairs.png)

## 文書

- [`docs/PoC_report.md`](docs/PoC_report.md)：最終報告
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
  synthetic/       Gate 1、Gate 2、原因分析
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
