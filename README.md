# open-aituber

自分のキャラクター画像と人格設定から、しゃべって表情が動く AI 配信者 (AITuber) を動かすためのオープンソースキットです。
キャラクターの画像 1 枚と `character.yaml` を用意すれば、YouTube ライブのコメントに答える配信キャラが動きます。

## できること

- 正面向きの静止画 1 枚から、表情・口パク・まばたき・呼吸のアニメーションを生成して表示する
- コメントや話しかけに対して、LLM がキャラクターの人格で返答し、感情を推定して表情と声に反映する
- Style-Bert-VITS2 の音声合成で読み上げる (声のスタイルは感情ごとに切り替え)
- YouTube ライブのチャットを読み取って応答する (任意)
- OBS のブラウザソースにそのまま映せる

構成 (ポート):

```
ブラウザ / OBS (:5173, frontend)
  -> face-react (:7861)  顔・口パク・音声
      -> brain (:8765)   人格・返答・感情 -> LLM プロバイダー (外部 API)
      -> SBV2 ブリッジ (:5003) -> Style-Bert-VITS2 (:5000)
chat-reader               YouTube のコメントを読む (任意)
```

ローカル LLM のバックエンドはありません。返答には外部 LLM プロバイダーの API キーが必要です。

## 動作環境

- Windows 11
- NVIDIA GPU 1 枚 (顔の生成と音声合成に使用)。`scripts/setup.ps1` が PyTorch の CUDA 12.8 ビルド (`cu128`) を入れ (`face-react/requirements.txt` には含まれません)、RTX 20 / 30 / 40 / 50 シリーズに対応します。NVIDIA ドライバーを最新にしてください
- 必要 VRAM: 合計 約 4.5GB (実測: 顔 Face-react 約 2.6GB + 声 Style-Bert-VITS2 約 1.8GB)。8GB 以上の GPU を推奨
- Python 3.11 (python.org のインストーラー版。`py -3.11` で起動できること)、Node.js 22 以上、Git
- Style-Bert-VITS2 (別途インストール。後述)
- いずれか 1 つ以上の LLM プロバイダーの API キー

## インストール

### 1. このリポジトリを取得して setup を実行

```powershell
git clone <このリポジトリの URL>
cd <クローンしたフォルダ>
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup.ps1
```

`setup.ps1` は次を行います。インストール先のパスに空白や日本語があっても動きます。

- `brain` / `face-react` / `chat-reader` の `.venv` を Python 3.11 で作り、`requirements.txt` を入れる (PyTorch を含むため数 GB・数十分かかることがあります)
- `frontend` で `npm ci`
- `.env` が無ければ `.env.example` をコピー

重みファイルは `setup` では取得しません。**初回の起動時に Hugging Face から LivePortrait の重み (約 0.5 GB) を `face-react/models` へ自動ダウンロード**します。そのため初回の `start.ps1` は既定の待ち時間 (120 秒) を超えることがあります。その場合は `-WaitSec 600` を付けて実行し、失敗したときは `logs\face-react.err.log` (他の部品は `logs\brain.err.log` など) を確認してください。

### 2. API キーを設定

`.env` を開き、使うプロバイダーのキーを書きます (後述の表を参照)。1 つ以上必要です。`.env` は Git に入れないでください (`.gitignore` 済み)。

### 3. Style-Bert-VITS2 をインストールして起動

Style-Bert-VITS2 は **AGPL-3.0** のため、このリポジトリには同梱せず、別途インストールします。

Style-Bert-VITS2 は Python **3.10** が必要です (このリポジトリの 3.11 とは別に入れてください)。モデルや PyTorch で数 GB をダウンロードします。このリポジトリのフォルダの**中には置かないでください**。

1. 別のフォルダに本体を取得します。

   ```powershell
   git clone https://github.com/litagin02/Style-Bert-VITS2.git D:\Style-Bert-VITS2
   ```

2. セットアップスクリプトを実行します。専用の `venv` の作成、依存パッケージと CUDA 12.8 版 PyTorch (RTX 50 シリーズ対応) のインストール、サンプルモデル `jvnv-F1-jp` の取得、`config.yml` のポートを Style-Bert-VITS2 の既定と同じ **5000** にするところまで自動で行います (ポートは Style-Bert-VITS2 の `config.yml` の `server.port` で決まります。変えた場合は `start.ps1` から繋がりません)。

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup-sbv2.ps1 -Path D:\Style-Bert-VITS2
   ```

3. API サーバーを起動します。新しい窓で起動し、応答するまで待ちます。

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start-sbv2.ps1 -Path D:\Style-Bert-VITS2
   ```

   手動で起動するときは、スクリプトの最後に表示されるコマンド (`cd "D:\Style-Bert-VITS2"; .\venv\Scripts\python server_fastapi.py`) を使います。

4. `http://127.0.0.1:5000` が応答していれば準備完了です。`start.ps1` は 5000 が応答しないと「Style-Bert-VITS2 を起動してください」の趣旨のエラーで止まります。

`jvnv-F1-jp` はサンプルにすぎません。使うモデルは SBV2 の `model_assets` 以下のフォルダ名です。

`character.yaml` の `voice.model` は、Style-Bert-VITS2 の `model_assets` 以下にあるフォルダ名と**完全に一致**させてください。別のモデルを使うときもそのフォルダ名を書きます。

GPU が 1 枚のときは `start.ps1 -Gpu 0` (既定) のままで構いません。Style-Bert-VITS2 は自分で使う GPU を選びます。

## キャラクターの作り方

`character.yaml` の中のパスは、**その yaml ファイルのあるフォルダからの相対パス**です。使い方は 2 通りあります。

**(a) ルートの `character.yaml` を直接編集する**: `characters/sample/face.png` と `characters/sample/persona.md` を自分の画像・人格に差し替えるか、パスを書き換えます。

**(b) `characters/sample` をコピーする** (おすすめ): `characters/<名前>` にコピーし、コピーした `character.yaml` の中では `image: face.png` / `persona: persona.md` のようにフォルダ内の相対パスを書きます。起動は `start.ps1 -Character characters\<名前>\character.yaml` です。

(a) の場合のルート `character.yaml` の例:

```yaml
name: ミオ
call_names: ["ミオ", "みお", "ミオちゃん"]
reading: みお
first_person: わたし
image: characters/sample/face.png
persona: characters/sample/persona.md
voice:
  model: jvnv-F1-jp
  speaker_id: 0
  style_map:
    joy: Happy
    sadness: Sad
    anger: Angry
    fear: Fear
    surprise: Surprise
    disgust: Disgust
```

| キー | 必須 | 内容 |
| --- | --- | --- |
| `name` | 必須 | キャラクター名。空にできません |
| `call_names` | 任意 | 視聴者がこの名前で呼んだら返答する呼びかけ名のリスト。省略すると `name` のみ |
| `reading` | 任意 | 名前の読み (TTS 用)。省略すると `name` |
| `first_person` | 任意 | 一人称。省略すると「わたし」 |
| `image` | 必須 | キャラクター画像のパス |
| `persona` | 必須 | 人格設定 (Markdown) のパス。口調・好み・禁止事項などをここに書きます |
| `voice.model` | 必須 | Style-Bert-VITS2 のモデル名 |
| `voice.speaker_id` | 任意 | 話者 ID (整数、既定 0) |
| `voice.style_map` | 任意 | 感情 (`joy` / `sadness` / `anger` / `fear` / `surprise` / `disgust`) から Style-Bert-VITS2 のスタイル名への対応。書かない感情は Neutral |

`character.yaml` に書き間違い (画像が無い、`persona` が無い、`name` が空など) があると、起動時にどのキーが悪いかを示して止まります。

### 画像の条件

- **正面向きのバストアップ** (頭と肩、顔が中央、まっすぐこちらを向く)
- 目を開け、口を閉じた無表情に近い絵
- 正方形に近いと扱いやすい (サンプルは 1024x1024)
- **背景は無地の白、または透過 PNG** にしてください。背景の切り抜きモデルは既定で無効で、フロントエンドが白い背景を透過にして重ねます (白以外の背景は抜けません)
- 顔が小さすぎる・横顔・手で顔が隠れている絵は、表情の生成が崩れます

自分が権利を持つ画像、または利用が許可された画像だけを使ってください。

## 配信の始め方

```powershell
# コメント読み取りなし (ローカルで話しかける・動作確認)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start.ps1

# YouTube ライブのコメントを読む (動画 ID または URL)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start.ps1 -Video <動画ID>

# 別のキャラ / 別の GPU を使う
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start.ps1 -Character characters\mychar\character.yaml -Gpu 1
```

`start.ps1` は brain、SBV2 ブリッジ、face-react、chat-reader (`-Video` 指定時のみ)、frontend の順に起動し、それぞれが応答するまで最大 120 秒待ちます。失敗するとログの場所を表示して、起動済みのものを止めます。ログと PID は `logs/` に出ます。

`-Video` を使うには `.env` に `YOUTUBE_API_KEY` (YouTube Data API v3) が必要です。キーは Google Cloud Console でプロジェクトを作り、「API とサービス」で YouTube Data API v3 を有効にして、「認証情報」から API キーを作成します。

止めるとき:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop.ps1
```

### OBS に映す

1. OBS の「ソース」に **ブラウザ** を追加します。
2. URL に `http://127.0.0.1:5173` を指定し、幅・高さを配信画面のサイズに合わせます。
3. 音声はページ (ブラウザ) が再生します。OBS に入れるには、ブラウザソースの「OBS で音声を制御」を有効にします。通常のブラウザで開くときは、自動再生の制限のため、ページを一度クリックしないと音が出ないことがあります。

## プロバイダーの選び方

`.env` にキーを書いたプロバイダーが使えます。起動時は、キーのあるものの先頭が選ばれます。起動時に指定する場合は `python -m brain --provider <名前>`、実行中の切り替えは brain の `/api/llm_backend` で行います。既定のモデル名は `brain/providers.yaml` で変えられます。

| プロバイダー | 環境変数 |
| --- | --- |
| OpenRouter | `OPENROUTER_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| xAI | `XAI_API_KEY` |
| さくら AI | `SAKURA_AI_API_KEY` |
| (YouTube コメント読み取り) | `YOUTUBE_API_KEY` |

API キーは `.env` だけに書き、Git にコミットしたりチャットに貼ったりしないでください。

## プライバシーとトラブルシューティング

- `logs\` に各部品の標準出力 (`<部品名>.log`)・エラー (`<部品名>.err.log`)・PID が出ます。コメントや会話の一部がログに残ることがあるので、共有する前に中身を確認してください
- `face-react\viewers.db` に視聴者の名前がローカルに保存されます (Git には入りません)
- チャットの文章は、選んだ LLM プロバイダーに送信されます
- `.env` や API キーを配信画面に映さないでください
- ポート 5173 などをインターネットに公開しないでください (このキットはローカル利用が前提です)
- 起動しないときは `logs\*.err.log` を見て、`scripts\stop.ps1` で止めてから再実行してください

## ライセンス

- このリポジトリは **Apache License 2.0** です (`LICENSE`)。`face-react/` は AdvancedLivePortrait-WebUI (Apache-2.0) を元にした改変物で、元の著作権表示は `face-react/NOTICE` に残しています
- **Style-Bert-VITS2 は AGPL-3.0** です。このリポジトリには含まれず、利用者が別途インストールします。そのライセンスと、使用する音声モデルのライセンスに従ってください
- **InsightFace 系の重みは非商用のみ**です。LivePortrait が使う顔検出などの重みに含まれており、商用での利用には別途許諾が必要です。重みは初回起動時に取得されるもので、このリポジトリには含まれません
- LivePortrait (MIT) など、その他の依存ソフトウェアのライセンスは `face-react/NOTICE` を参照してください
