# 先行研究と標準ベンチマークの調査（Phase 1）

調査日：2026-11-28。確認の程度を次の記号で示す。

- **[V]** 論文本文・公式コード・配布データを直接確認した
- **[S]** 検索結果や要約からの情報で、一次資料とは照合していない
- **[U]** 確認できなかった

## 1. 結論（ベンチマーク設計に効く点）

1. **既存の統計モデルは、未観測の組合せに対して加法予測しか出せない。**
   MIMOSCA・FR-Perturb・PertSpectra・GSFA は、相互作用項を持たないか、ペアごとに自由な係数を置く。
   後者は学習に無いペアの係数が 0 になるので、予測は加法と一致する。
2. **二重摂動の予測では「単独効果の和」が最強の基準である。**
   Ahlmann-Eltze et al. (2025) では、GEARS・scGPT・scFoundation・CPA のどれも加法モデルに勝てなかった。
   相互作用の検出でも「変化なし」基準を上回るモデルは無かった。
3. **leave-combination-out に適した公開データは実質 Norman et al. (2019) だけである。**
4. **Norman の標準設定は 2 つある。** GEARS の `simulation` split（`combo_seen2`）と、
   Ahlmann-Eltze の 62/62 分割である。後者だけが手法別の数値を公開している。
5. **維持されている多出力 Factorization Machine の実装は見つからなかった。**
   FM は PerturbTensor の因子非共有モデルと数学的に近いので、外部競合ではなくアブレーションとして扱う。

## 2. 統計モデル

| 手法 | モデル | 相互作用項 | 未観測の組合せ | 公式コード |
| --- | --- | --- | --- | --- |
| MIMOSCA (Dixit 2016) | 遺伝子ごとの Elastic Net（`l1_ratio=0.5, alpha=0.0005`）＋共変量 [V] | あり（指示変数の積、ペアごとに自由）[V] | 加法のみ | [asncd/MIMOSCA](https://github.com/asncd/MIMOSCA)（MIT、2019年で停止）|
| FR-Perturb (Yao 2023) | 発現をスパース辞書学習 → 因子を LASSO で設計行列に回帰 [V] | 論文では 5 細胞以上のペアに限って推定。公開コードは「摂動×条件」のみ [V] | 加法のみ（`predict` 無し）| [douglasyao/FR-Perturb](https://github.com/douglasyao/FR-Perturb)（GPL-3、保守終了と明記）|
| PertSpectra (Chang, PSB 2026) | `E[X] = (ν+δ) Hᵀ P W`、Poisson 損失＋StringDB のグラフ罰則 [V] | なし（加法的な組合せ）[V] | 加法 | [insitro/PertSpectra](https://github.com/insitro/PertSpectra)（CC-BY-NC）|
| GSFA (Zhou 2023) | ベイズ因子分析、`Z = Gβ + Φ`、Gibbs サンプリング [V] | なし（高 MOI は未評価と明記）[V] | 設計外（手計算で加法）| [xinhe-lab/GSFA](https://github.com/xinhe-lab/GSFA)（R、2万細胞超でメモリ不足 [S]）|
| FM / HOFM (Rendle 2010; Blondel 2016) | `ŷ = w0 + Σ w_j x_j + Σ <v_j, v_k> x_j x_k`（ANOVA カーネル）| あり（低ランク）| 非加法の予測が可能 | polylearn（2023年アーカイブ、スカラー出力のみ [V]）、fastFM、libFM、tffm（いずれも更新停止 [S]）|
| Salt / Peper (Gaudelet 2024) | Salt = 加法、Peper = 加法＋MLP 補正 | Peper のみ | 非加法の予測が可能 | コード URL 無し [V] |

補足：

- FR-Perturb の論文では、個別のペアで有意な二次効果は 1 つも得られていない（q<0.5 でも 0 件）[V]。
- PertSpectra の Norman での評価は、平均発現そのものの Spearman 相関（0.94）で、対照との差ではない。
  加法ベースラインも報告されていない [V]。指示書の「Genentech」は誤りで、Insitro/Brown の研究である。
- Salt/Peper の Norman での RMSE（LFC、全遺伝子／上位 20、組合せの 25% を除外）：
  Salt 0.034/0.124、Peper 0.030/0.104、GEARS 0.029/0.117、CPA 0.032/0.119 [V]。

## 3. 深層学習モデルと独立ベンチマーク

### GEARS (Roohani 2023)

- **データ** [V]：Norman を `normalize_total` → `log1p` → HVG 5,000 ＋ 摂動遺伝子で 5,045 遺伝子、91,205 細胞、
  284 条件ラベル。配布元は <https://dataverse.harvard.edu/api/access/datafile/6154020>。
  ファイル内の細胞種は "A549" と記載されているが、実際は K562 である。
- **分割** [V]：`prepare_split(split='simulation', seed, train_gene_set_size=0.75, combo_seen2_train_frac=0.75)`。
  摂動遺伝子の 75% を「既知」とし、両方が既知の二重摂動の 25% をテスト（`combo_seen2`）にする。
  片方・両方が未知の二重摂動は `combo_seen1`・`combo_seen0`、未知遺伝子の単独摂動は `unseen_single`。
  論文は 5 分割。本リポジトリでは公式コードで seed 1–5 を再現した（`configs/norman_gears_splits.json`）。
  `combo_seen2` は分割あたり 16–23 条件しかない。
- **尺度** [V]：条件ごとの平均プロファイルで計算し、条件間で平均する。
  top-20 DE 遺伝子の MSE（`mse_de`、発現量そのもの）、対照との差の Pearson 相関（`pearson_delta`、全遺伝子）、
  top-20 DE 遺伝子で符号が逆の割合。DE 遺伝子はテスト条件も含む全細胞から計算されている。
- **公表値**：カテゴリ別の絶対値は図にしか無く、本文からは確認できなかった [U]。

### CPA (Lotfollahi 2023)

Norman の 131 二重摂動を約 10 個ずつ除外する 13 モデルで評価。尺度は全遺伝子・上位 DEG の R² [V]。
論文自身がベースラインと「同程度」と述べている [V]。Python 3.9–3.10、torch ≤ 2.0.1 が必要 [V]。

### Ahlmann-Eltze, Huber, Anders (Nat Methods 2025)

- **データ** [V]：scFoundation 版 Norman（19,264 遺伝子、<https://figshare.com/ndownloader/files/44477939>）。
  100 単独・124 二重・対照、81,143 細胞。
- **分割** [V]：全単独摂動＋ランダムな 62 二重摂動で学習し、残り 62 を評価。seed 1–5。
- **尺度** [V]：対照で最も発現の高い 1,000 遺伝子上の L2 距離（擬似バルク平均）、対照との差の Pearson 相関。
  相互作用は |観測 − 加法| を経験的帰無分布で検定し、予測の |予測 − 加法| の順位で TPR–FDP 曲線を描く。
- **結果**（著者の公開ソースデータから集計、62×5 = 310 値）[V]：

| 手法 | 平均 L2 | 平均 Pearson delta |
| --- | --- | --- |
| 加法 | 2.77 | 0.892 |
| Geneformer | 3.48 | 0.773 |
| GEARS | 4.10 | 0.631 |
| scGPT | 4.62 | 0.527 |
| scFoundation | 4.72 | 0.537 |
| 変化なし | 5.62 | — |
| CPA | 12.20 | 0.146 |

### その他

- **Systema**（Viñas Torné 2025）[V]：10 データセット、Pearson delta を対照基準と摂動重心基準で評価。
  単純な平均ベースラインが GEARS に並ぶか上回る。
- **PerturBench**（Wu 2024）[S]：全単独＋二重の 30% で学習。潜在加法モデルが最良（cosine logFC 0.79、GEARS 0.44）。
- **Csendes 2025** [S]：GEARS 設定。学習平均 0.557、scGPT 0.554（Pearson delta）。加法ベースライン無し。
- **PertEval-scFM**、**scPerturBench**：詳細は未確認 [S/U]。

## 4. データセット

| データ | 手法 | 入手先 | leave-combination-out |
| --- | --- | --- | --- |
| Norman 2019（GSE133344, K562）| **CRISPRa** | GEARS dataverse（169 MB）、scFoundation figshare、scPerturb | **適する**（105 単独、131 二重）|
| Adamson 2016（GSE90546, K562）| CRISPRi | scPerturb、GEARS | 組合せはごく少数（3 遺伝子程度 [S]）|
| Dixit 2016（GSE90063）| CRISPR KO | scPerturb（K562 のみ）| 高 MOI による偶発的な組合せ。ペアあたりの細胞数が少なく不均衡 |
| Yao 2023（GSE221321, THP-1）| KO（細胞プール）／CRISPRi（ガイドプール）| GEO のみ | ペアが疎で不向き |
| Replogle 2022（K562, RPE1）| CRISPRi | scPerturb、GEARS | 単独摂動のみ。スケーラビリティ評価用 |

## 5. 採用する実データ設定

**設定 A（主）：Ahlmann-Eltze の二重摂動プロトコル**

- leave-combination-out に正確に対応し、加法・GEARS・scGPT・CPA などの数値が公開されている。
- データ・分割（seed 1–5、62/62）・尺度（top-1000 遺伝子の L2、Pearson delta）をそのまま使う。
- 自分の実装で加法ベースラインの公表値（L2 2.77、Pearson delta 0.892）を再現できることを先に確認する。

**設定 B（副）：GEARS の `simulation` split、`combo_seen2`**

- GEARS 配布データと公式分割（seed 1–5）、尺度は `mse_de`・`pearson_delta`。
- 絶対値の公表値が無いので、GEARS は公式実装を自分で実行して比較する。

どちらも、指示書の相互作用尺度 `Delta_ij = Y_ij − Y_i − Y_j + Y_0` を追加で報告する。

## 6. 比較手法の扱い

| 手法 | 実装 | 備考 |
| --- | --- | --- |
| Control mean、Additive | 自前（定義どおり）| 設定 A で公表値と照合する |
| 二次回帰＋Ridge / Elastic Net | 自前（MIMOSCA と同じ構造）| 未観測ペアは加法に一致する |
| 低ランク行列回帰 | PerturbTensor `max_order=1` | |
| FR-Perturb 形式（因子化 → 回帰）| 自前の簡略版 | 公式実装に予測機能が無いため。公式とは区別して記載する |
| FM（多出力）| PerturbTensor の因子非共有・主効果フルランク | 維持された公式実装が無い。アブレーション扱い |
| 因子非共有テンソル回帰 | PerturbTensor `shared_gene_factors=False` | |
| GEARS | 公式実装（cell-gears 0.1.2）＋設定 A の公表値 | |
| scGPT、scFoundation、CPA、Geneformer | 設定 A の公表値のみ | 再実行しない（数日規模の計算、旧版依存）|
| MIMOSCA、PertSpectra、GSFA | 実行しない | 未観測の組合せは加法予測になり、加法ベースラインと区別がつかないため |

## 出典

- Dixit et al. 2016: <https://pmc.ncbi.nlm.nih.gov/articles/PMC5181115/>
- Yao et al. 2023: <https://pmc.ncbi.nlm.nih.gov/articles/PMC11035494/>
- Zhou et al. 2023: <https://pmc.ncbi.nlm.nih.gov/articles/PMC10630124/>
- Roohani et al. 2023: <https://pmc.ncbi.nlm.nih.gov/articles/PMC11180609/>、<https://github.com/snap-stanford/GEARS>
- Lotfollahi et al. 2023: <https://pmc.ncbi.nlm.nih.gov/articles/PMC10258562/>、<https://github.com/theislab/cpa>
- Ahlmann-Eltze et al. 2025: <https://pmc.ncbi.nlm.nih.gov/articles/PMC12328236/>、
  <https://github.com/const-ae/linear_perturbation_prediction-Paper>
- Viñas Torné et al. 2025: <https://pmc.ncbi.nlm.nih.gov/articles/PMC12236822/>
- Gaudelet et al. 2024: <https://arxiv.org/abs/2404.16907>
- Wu et al. 2024: <https://arxiv.org/abs/2408.10609>
- Csendes et al. 2025: <https://pmc.ncbi.nlm.nih.gov/articles/PMC12016270/>
