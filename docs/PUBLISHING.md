# 新規GitHubリポジトリとして公開する手順

以下は、このフォルダを新しい`torobo_block_perception`リポジトリとして初回pushする
手順です。学習済みモデルは約39.7 MiBでGitHubの通常Git push対象に含めます。Web画面へ
ファイルを個別アップロードせず、ターミナルからリポジトリ全体をpushしてください。

## 1. 公開前情報を設定

`src/torobo_block_perception/package.xml`と`setup.py`にあるmaintainer名・メールを実際の
運用者へ変更します。GitHubリポジトリURLが決まったら、`setup.py`へ`url=`を追加しても
構いません。

Gitのcommit名・メールも確認します。

```bash
git config --global user.name
git config --global user.email
```

必要な場合だけ設定します。

```bash
git config --global user.name "YOUR_NAME"
git config --global user.email "YOUR_EMAIL"
```

## 2. 追跡内容とモデルを検証

```bash
cd ~/projects/torobo_block_perception
./scripts/check_git_ready.sh
sha256sum \
  src/torobo_block_perception/models/yolo26s_blocks_seg_cpu_416.torchscript.pt
git add --dry-run .
```

SHA-256の期待値:

```text
93fa7ea204b5e662109805611fa882970683d6034b4108cc0ad5170c770076fc
```

dry-runにモデルが現れ、`build/`、`install/`、`log/`、`.venv/`、録画、秘密鍵が現れない
ことを確認します。

## 3. 初回commit

```bash
git add .
git status --short
git commit -m "Initial standalone castle block perception project"
```

commit後にもモデルが追跡されていることを確認できます。

```bash
git ls-files --error-unmatch \
  src/torobo_block_perception/models/yolo26s_blocks_seg_cpu_416.torchscript.pt
git log --oneline -1
```

## 4-A. GitHub Webで空リポジトリを作る場合

1. GitHubの`New repository`を開く
2. Repository nameを`torobo_block_perception`にする
3. PublicまたはPrivateを選ぶ
4. README、`.gitignore`、Licenseの自動追加はすべて行わない
5. `Create repository`を押す

表示されたURLを使い、SSHの場合は次を実行します。

```bash
git remote add origin \
  git@github.com:YOUR_ACCOUNT/torobo_block_perception.git
git push -u origin main
```

HTTPSを使う場合:

```bash
git remote add origin \
  https://github.com/YOUR_ACCOUNT/torobo_block_perception.git
git push -u origin main
```

Personal Access Tokenをremote URLへ直接埋め込まないでください。既に`origin`がある場合は
`git remote add`ではなく次を使います。

```bash
git remote set-url origin NEW_REPOSITORY_URL
```

## 4-B. GitHub CLIで作成とpushを同時に行う場合

GitHub CLIで認証します。

```bash
gh auth login
gh auth status
```

公開リポジトリを作る場合:

```bash
gh repo create YOUR_ACCOUNT/torobo_block_perception \
  --public --source=. --remote=origin --push
```

非公開にする場合は`--public`を`--private`へ変更します。4-Aと4-Bはいずれか片方だけ実行
してください。

## 5. GitHubと別PCで確認

GitHub画面で次を確認します。

- `main`ブランチが表示される
- TorchScriptモデルが表示され、サイズが約39.7 MiB
- `build/`、`install/`、`log/`、録画、秘密情報が存在しない

別PCでcloneし、セットアップします。

```bash
mkdir -p ~/projects
cd ~/projects
git clone git@github.com:YOUR_ACCOUNT/torobo_block_perception.git
cd torobo_block_perception
./scripts/check_git_ready.sh
./scripts/bootstrap_ubuntu.sh
./scripts/build.sh
./scripts/test.sh
```

実機起動は`./scripts/run_live.sh`です。シミュレーションには、この認識実装と対応する
`torobo_sim`のcommitも別途clone・buildして、必要なら`TOROBO_SIM_WS`で場所を指定します。

## モデル更新時

同じファイル名のモデルを再exportした場合は、`manifest.json`、`import_model.sh`、
`check_git_ready.sh`に記載したsize/SHA-256も同時更新し、テスト後にcommitします。モデルを
頻繁に更新するとGit履歴が1回あたり約40 MiB増えるため、その運用になった時点でGit LFS
またはGitHub Release assetへの移行を検討してください。
