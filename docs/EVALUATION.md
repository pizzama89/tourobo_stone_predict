# Evaluation summary

既存の5本のシミュレーション録画をcausal replayし、recorded TFと真値は評価時の対応付け
だけに使用しました。

| metric | raw single frame | temporal output |
|---|---:|---:|
| position median | 30.94 mm | 29.06 mm |
| position p95 | 305.11 mm | 82.46 mm |
| error >100 mm | 13.34% | 2.93% |
| error >300 mm | 5.37% | 0.37% |
| ID switches | 169 | 31 |

- LOCK 790件中、誤差150 mm超のfalse lockは0件
- TARGET 400件は評価録画内ですべて正解、最大誤差60.8 mm
- TARGET recallは13.1%で、安全性を優先した保守的な設定
- `+40°`静止系列は独立した位置anchorを得られずLOCK 0

これは実機精度の保証ではありません。実機ではカメラ高さ、Depth noise、反射、露出、
TF遅延、強い遮蔽を含むholdout録画で再評価してください。モデル重みと元録画は権利・容量
の理由でこのGitリポジトリに含めません。
