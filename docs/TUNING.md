# Parameter tuning

実機調整は、認識画面だけで閾値を緩めず、`/block_state/blocks`と
`/block_state/status`をrosbagへ保存して行います。

## 推奨順序

1. CameraInfo、RGBとaligned Depthの解像度・stampを確認
2. `depth_scale_m`を既知距離で確認
3. `odom/map -> camera optical frame`の画像時刻TFを確認
4. 石垣の`measurement_width_m`、`height`、`residual`を確認
5. YOLO `confidence`とblock Depth purityを確認
6. 最後にLOCK・innovation・uncertainty閾値を調整

## 主な値

| parameter | 意味 | 既定 |
|---|---|---:|
| `confidence` | YOLO候補閾値 | 0.25 |
| `maximum_sync_age` | RGB/Depth許容時刻差 | 0.10 s |
| `depth_scale_m` | `16UC1`の1unitあたりm | 0.001 |
| `stone_lock_uncertainty_m` | 石垣LOCK位置不確かさ | 0.045 m |
| `stone_lock_innovation_m` | 石垣LOCK観測差 | 0.035 m |
| `block_lock_uncertainty_m` | block LOCK位置不確かさ | 0.050 m |
| `block_lock_innovation_m` | block LOCK観測差 | 0.050 m |
| `target_block_uncertainty_m` | TARGET許容block不確かさ | 0.055 m |

`minimum_effective_observations`を下げると同一視点の相関画像で偽収束しやすくなります。
遮蔽や斜視でLOCKしない場合も、まず機体を80 mm程度移動または8度程度旋回して独立した
面制約を追加し、単純に閾値を下げないでください。
