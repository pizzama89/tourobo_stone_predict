# Torobo Block Perception

RGB-D画像から、既知寸法の石垣と城ブロックを3次元推定し、時間方向に収束させて
未落城状態と安全なTARGET候補を出力するROS 2パッケージです。

- 石垣: `600 x 600 x 199 mm`
- 城ブロック: `218.5 x 210 x 292 mm`
- YOLO instance segmentation + Depth + 既知直方体fit
- `odom`または`map`固定座標でロバスト時間融合
- 遮蔽時の短時間再投影、移動検出、ID追跡
- 現在観測がLOCK条件を満たす場合だけTARGETを許可
- Gazebo `32FC1`とRealSense `16UC1`の両Depth形式に対応

## リポジトリ構成

```text
torobo_block_perception/
├── src/torobo_block_perception/   # ament_python package
│   ├── torobo_block_perception/   # 認識・幾何・追跡本体
│   ├── launch/                    # 実機用 / torobo_sim用
│   ├── config/                    # 調整可能なパラメーター
│   ├── models/                    # 自作TorchScriptモデルとmanifest
│   └── test/
├── scripts/                       # setup / build / test / run
└── docs/                          # I/F、調整、評価
```

`torobo_gazebo`、機体URDF、フィールド、Joy処理、FBX・テクスチャはこのrepoへ
重複コピーしていません。シミュレーション時だけ、別管理の`torobo_sim`をunderlayとして
sourceします。これにより同名ROS packageのshadowingと、権利未確認assetの誤公開を
防ぎます。

## 必要環境

- Ubuntu 22.04
- ROS 2 Humble
- Python 3.10
- CPU版PyTorch
- 実機: `realsense2_camera`等からRGB、RGB位置合わせ済みDepth、CameraInfo
- シミュレーション: この認識版と整合する`torobo_sim` workspace

OpenCV、NumPy、SciPyはROSの`cv_bridge`とABIを合わせるためapt版を使います。
`opencv-python`をpipで重ねてインストールしないでください。
Torchはモデルの動作確認に使用したCPU版`2.13.0`へ固定しています。通常の
`rosdep`と`colcon build`だけではTorchは入らないため、最初にbootstrapを実行してください。

## 初回セットアップ

```bash
cd ~/projects/torobo_block_perception
./scripts/bootstrap_ubuntu.sh
./scripts/build.sh
./scripts/test.sh
```

シミュレーション依存もaptで入れる場合は、最初のコマンドを次にします。

```bash
./scripts/bootstrap_ubuntu.sh --with-sim
```

モデルはGitリポジトリに含まれるため、clone後の手動コピーは不要です。モデルを再export
して置き換える場合だけ、`import_model.sh`でサイズとSHA-256を検証してからbuildします。

## モデルについて

ライブ処理に必要なのは次の1ファイルです。

```text
yolo26s_blocks_seg_cpu_416.torchscript.pt
SHA256: 93fa7ea204b5e662109805611fa882970683d6034b4108cc0ad5170c770076fc
```

この重みはプロジェクト所有者が学習し、Gitへの同梱を許可したものです。41,596,082 byte
（約39.7 MiB）なのでGitHubの単一ファイル100 MiB制限内で、通常のGitで管理できます。
ファイル名から入力サイズとsegmentation taskを判定しているため、リネームは禁止です。

## 実機RealSenseで起動

RealSense側ではcolorとdepthを同期し、Depthをcolor座標へ位置合わせします。

```bash
ros2 launch realsense2_camera rs_launch.py \
  align_depth.enable:=true enable_sync:=true
```

別端末で認識を起動します。

```bash
cd ~/projects/torobo_block_perception
./scripts/run_live.sh
```

既定topic:

```text
/camera/camera/color/image_raw
/camera/camera/aligned_depth_to_color/image_raw
/camera/camera/color/camera_info
```

RealSenseの`16UC1`は既定`0.001 m/unit`でメートルへ変換します。異なるDepth unitを
使う場合は設定の`depth_scale_m`を変更してください。RGBとDepthの解像度が異なる場合は
安全のため処理しません。

`odom`または`map`からCameraInfo/RGBの`frame_id`まで、画像時刻で取得できるTFが必要です。
TFがない状態では固定座標の収束・TARGET判定はできません。

## torobo_simで起動

既定では、このrepoと`torobo_sim`が同じ親フォルダにある構成を使います。

```text
~/projects/torobo_block_perception
~/projects/torobo_sim
```

```bash
cd ~/projects/torobo_block_perception
./scripts/run_sim.sh
```

別の場所にある場合:

```bash
TOROBO_SIM_WS=/path/to/torobo_sim ./scripts/run_sim.sh
```

後方カメラ、Gazebo、Joy、速度mux、Collision Monitor、認識画面が起動します。

- 左スティック上下: 前進・後退
- 右スティック左右: 旋回
- 終了: 起動端末で`Ctrl+C`

認識画面を開かない場合:

```bash
./scripts/run_sim.sh open_view:=false
```

注意: 他PCでシミュレーションまで再現するには、後方D435i emulator・bridge・worldを含む
対応版`torobo_sim`も別途Gitへpushし、同じrevisionを使う必要があります。本repoだけで
実機認識はbuildできますが、フィールドシミュレータそのものは含みません。

## パラメーター調整

既定値を直接上書きせずコピーします。

```bash
cp src/torobo_block_perception/config/default.yaml config/my_robot.yaml
./scripts/run_live.sh params_file:=$PWD/config/my_robot.yaml
```

調整順は [docs/TUNING.md](docs/TUNING.md) を参照してください。launchへ約40個の値を
直書きせずYAMLへ集約しているため、実機ごとの差分をGitで確認できます。変更後はnodeを
再起動してください。

## 出力

| topic | 内容 |
|---|---|
| `/block_state/live_image` | 石垣・直方体・ID・状態・TARGET重畳画像 |
| `/block_state/blocks` | block/stone姿勢、追跡、品質、TARGET判定JSON |
| `/block_state/status` | stone状態、検出数、TARGET数、処理時間 |

JSONは厳格形式で、`NaN`や`Infinity`は出力せず`null`へ変換します。認識フレームで例外が
発生しても次フレームから継続し、native processが異常終了した場合はlaunchが2秒後に
再起動します。再収束まではTARGETを停止します。

## テスト

```bash
./scripts/test.sh
./scripts/check_git_ready.sh
```

評価条件と現在値は [docs/EVALUATION.md](docs/EVALUATION.md)、処理構成と座標系は
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) にあります。

## 新規GitHubリポジトリへ公開

このフォルダは`main`ブランチでGit初期化済みです。モデルを含む初回commitの最短手順:

```bash
cd ~/projects/torobo_block_perception
./scripts/check_git_ready.sh
git status
git add .
git commit -m "Initial standalone castle block perception project"
git remote add origin git@github.com:YOUR_ACCOUNT/torobo_block_perception.git
git push -u origin main
```

GitHub Webで空repoを作る手順、`gh repo create`を使う方法、別PCでのclone確認、remoteを
間違えた場合の直し方は[docs/PUBLISHING.md](docs/PUBLISHING.md)にまとめています。

自作TorchScriptモデルはcommitされます。録画、評価動画、ROS build成果物、秘密鍵は
commitされません。モデルを頻繁に更新する運用へ変わった場合はGit LFS等を検討します。

公開前に、`src/torobo_block_perception/package.xml`と`setup.py`のmaintainer名・メールを
運用するGitアカウントの情報へ変更してください。現在は公開用の仮値です。

## License

ソースコードはApache License 2.0です。モデル重みは[MODEL_LICENSE.md](MODEL_LICENSE.md)、
外部`torobo_sim` assetは各配布元の条件に従います。詳細は[NOTICE](NOTICE)も参照してください。
