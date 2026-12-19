# Live_AITuber

自分のキャラクター画像と人格設定から、しゃべって表情が動く AI 配信者 (AITuber) を動かすためのオープンソースキットです。
キャラクターの画像 1 枚と `character.yaml` を用意すれば、YouTube ライブのコメントに答える配信キャラが動きます。

## できること

- 正面向きの静止画 1 枚から、表情・口パク・まばたき・呼吸のアニメーションを生成して表示する
- コメントや話しかけに対して、LLM がキャラクターの人格で返答し、感情を推定して表情と声に反映する
- Style-Bert-VITS2 (声のスタイルは感情ごとに切り替え) か Irodori-TTS の音声合成で読み上げる
- YouTube ライブのチャットを読み取って応答する (任意)
- OBS のブラウザソースにそのまま映せる

構成 (ポート):

```
ブラウザ / OBS (:5173, frontend)
  -> face-react (:7861)  顔・口パク・音声
      -> brain (:8765)   人格・返答・感情 -> LLM プロバイダー (外部 API)
      -> TTS ブリッジ (:5003) -> Style-Bert-VITS2 (:5000)、または Irodori-TTS
chat-reader               YouTube のコメントを読む (任意)
```

返答には外部 LLM プロバイダーの API キーか、手元の PC で動かす LM Studio のどちらかが必要です。

## 動作環境

- Windows 11
- NVIDIA GPU 1 枚 (顔の生成と音声合成に使用)。`scripts/setup.bat` が PyTorch の CUDA 12.8 ビルド (`cu128`) を入れ (`face-react/requirements.txt` には含まれません)、RTX 20 / 30 / 40 / 50 シリーズに対応します。NVIDIA ドライバーを最新にしてください
- 必要 VRAM: 合計 約 4.5GB (実測: 顔 Face-react 約 2.6GB + 声 Style-Bert-VITS2 約 1.8GB)。8GB 以上の GPU を推奨
- Python 3.11 (python.org のインストーラー版。`py -3.11` で起動できること)、Node.js 22 以上、Git
- Style-Bert-VITS2 か Irodori-TTS のどちらか (別途インストール。後述)
- いずれか 1 つ以上の LLM プロバイダーの API キー

## インストール

### 1. このリポジトリを取得して setup を実行

```bat
git clone https://github.com/paranoid0104/Live_AITuber.git
cd Live_AITuber
scripts\setup.bat
```

スクリプトはすべて `scripts\` にある `.bat` で動きます (中身は同名の `.ps1` を呼ぶだけです)。引数が要らないものはエクスプローラーからダブルクリックでも起動でき、終わると窓が「続行するには何かキーを押してください」で止まるので結果を読めます。

`setup.bat` は次を行います。インストール先のパスに空白や日本語があっても動きます。

- `brain` / `face-react` / `chat-reader` の `.venv` を Python 3.11 で作り、`requirements.txt` を入れる (PyTorch を含むため数 GB・数十分かかることがあります)
- `frontend` で `npm ci`
- `.env` が無ければ `.env.example` をコピー

重みファイルは `setup` では取得しません。**初回の起動時に Hugging Face から LivePortrait の重み (約 0.5 GB) を `face-react/models` へ自動ダウンロード**します。そのため初回の `start.bat` は既定の待ち時間 (120 秒) を超えることがあります。その場合は `-WaitSec 600` を付けて実行し、失敗したときは `logs\face-react.err.log` (他の部品は `logs\brain.err.log` など) を確認してください。

### 2. API キーを設定

`.env` を開き、使うプロバイダーのキーを書きます (後述の表を参照)。1 つ以上必要です。`.env` は Git に入れないでください (`.gitignore` 済み)。

### 3. Style-Bert-VITS2 をインストール

Style-Bert-VITS2 は **AGPL-3.0** のため、このリポジトリには同梱せず、別途インストールします。

Style-Bert-VITS2 は Python **3.10** が必要です (このリポジトリの 3.11 とは別に入れてください)。モデルや PyTorch で数 GB をダウンロードします。このリポジトリのフォルダの**中には置かないでください**。

1. 別のフォルダに本体を取得します。

   ```bat
   git clone https://github.com/litagin02/Style-Bert-VITS2.git D:\Style-Bert-VITS2
   ```

2. セットアップスクリプトを実行します。専用の `venv` の作成、依存パッケージと CUDA 12.8 版 PyTorch (RTX 50 シリーズ対応) のインストール、サンプルモデル `jvnv-F1-jp` の取得、`config.yml` のポートを Style-Bert-VITS2 の既定と同じ **5000** にするところまで自動で行います (ポートは Style-Bert-VITS2 の `config.yml` の `server.port` で決まります。変えた場合は `start.bat` から繋がりません)。

   ```bat
   scripts\setup-sbv2.bat D:\Style-Bert-VITS2
   ```

   最後に、このフォルダの場所を `.env` の `STYLE_BERT_VITS2_PATH` に書き込みます。

3. これで準備完了です。Style-Bert-VITS2 は「配信の始め方」の `start.bat` が一緒に起動します (応答するまで最大 300 秒待ちます)。止めるときも `stop.bat` で一緒に止まります。

   すでに自分で Style-Bert-VITS2 を 5000 番で動かしている場合は、`start.bat` はそれをそのまま使い、新しく起動しません。Style-Bert-VITS2 だけを単独で起動したいときは `scripts\start-sbv2.bat D:\Style-Bert-VITS2` を使います。

`jvnv-F1-jp` はサンプルにすぎません。使うモデルは SBV2 の `model_assets` 以下のフォルダ名です。

`character.yaml` の `voice.model` は、Style-Bert-VITS2 の `model_assets` 以下にあるフォルダ名と**完全に一致**させてください。別のモデルを使うときもそのフォルダ名を書きます。

GPU が 1 枚のときは `start.bat -Gpu 0` (既定) のままで構いません。Style-Bert-VITS2 は自分で使う GPU を選びます。

### Irodori-TTS を使う (任意)

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (MIT) は、文章の説明や参照音声から声を作れる日本語の音声合成です。Style-Bert-VITS2 の代わりに使えます (両方を入れて切り替えることもできます)。[uv](https://docs.astral.sh/uv/) が必要です (`winget install astral-sh.uv`)。

```bat
git clone https://github.com/Aratako/Irodori-TTS.git D:\Irodori-TTS
git -C D:\Irodori-TTS checkout f01c08c
scripts\setup-irodori.bat D:\Irodori-TTS
```

2 行目は動作を確認した版に合わせるためです。`setup-irodori.bat` は、専用の `.venv` の作成 (すでにあればそのまま使います)、モデル (約 4GB) の取得、試しの合成をして、`.env` に `IRODORI_TTS_PATH` と `TTS_ENGINE=irodori` を書き込みます。次の `start.bat` から Irodori-TTS の声になります。

- **切り替え**: `.env` の `TTS_ENGINE` を `style_bert` か `irodori` にします。1 回だけ変えるなら `scripts\start.bat -Tts irodori` のように付けます
- **声の決め方**: `character.yaml` の `voice` の中に `irodori` を足します (どれも省略できます。`voice.model` は消さずに残してください)

  ```yaml
  voice:
    model: jvnv-F1-jp
    irodori:
      caption: 落ち着いた、少し低めの若い女性の声。   # 声の説明
      seed: 0              # 同じ説明のまま別の声にしたいときに変える
      # ref_wav: voice.wav   # この人の声に似せる (複数なら [a.wav, b.wav])。合計 30 秒くらいがおすすめ
      # checkpoint: my_voice.safetensors   # 自分で学習した重み (または Hugging Face のリポジトリ名)
  ```

  `caption` だけのときは、起動時に見本の音声を 1 本作り (`face-react\outputs\irodori_voice.wav`。聞いて確かめられます)、いつもその声で話します。何も書かなければ「明るく親しみやすい若い女性の声。」になります。`ref_wav` と `checkpoint` のパスは `character.yaml` からの相対パスです
- **使う GPU**: 顔と同じ GPU を使います (実測: Irodori-TTS は約 2.8GB、顔と合わせて約 5.5GB)。GPU が 2 枚あるなら、`.env` に `IRODORI_GPU=1` と書くと声だけ別の GPU にできます (番号の付け方は `-Gpu` と同じ)
- **Style-Bert-VITS2 との違い**: 1 文の合成は RTX 3060 で 0.3〜0.5 秒と、Style-Bert-VITS2 の 2〜3 倍かかります。`style_map` の感情ごとの声の切り替えは効きません。作った音声には、AI の音声だと分かる電子透かし (聞こえません) が入ります
- 本人の同意なしに、実在の人の声を `ref_wav` に使わないでください (モデルの配布元が禁止しています)

## キャラクターの作り方

`character.yaml` の中のパスは、**その yaml ファイルのあるフォルダからの相対パス**です。使い方は 2 通りあります。

**(a) ルートの `character.yaml` を直接編集する**: `characters/sample/face.png` と `characters/sample/persona.md` を自分の画像・人格に差し替えるか、パスを書き換えます。

**(b) `characters/sample` をコピーする** (おすすめ): `characters/<名前>` にコピーし、コピーした `character.yaml` の中では `image: face.png` / `persona: persona.md` のようにフォルダ内の相対パスを書きます。起動は `start.bat -Character characters\<名前>\character.yaml` です。

人格 (`persona` に書いた内容) は、画面の「人格」タブの **Personality** でも書き換えられます。ここに書いた文章がシステムプロンプトの「キャラクター設定」に入り、保存した次の返事から使われます。保存先は `persona` のファイルそのものなので、再起動後もそのままです。

顔画像は、画面の「アバター」タブの **Load Face Image** で PNG / JPEG / WebP を選んでも変えられます。再起動せずに切り替わり、次に起動したときもその顔のままです (コピーが `face-react/outputs/avatar/` に残ります)。ただし `characters` に `face.png` / `face.jpg` があれば、起動時はいつもそちらです (下の説明)。`character.yaml` の `image` を書き換えたとき、`image` の画像ファイルを上書き保存したとき、別のキャラクターで起動したときは、`image` の顔に戻ります。

**画像を置くだけで使う**: `characters/face.jpg` と `characters/lip.jpg` (どちらも `.png` でも可。両方あれば `.png`) を置くと、起動するたびにその顔と、話す時の画像を使います。`character.yaml` の `image` や、前回ブラウザで選んだ画像より優先です。`-Character` で別のフォルダのキャラクターを起動したときは、顔はそのキャラクターの `image` を使います。

**設定の保存先**: 画面で変えた設定は、`characters` フォルダの `.json` に保存されます (画面の設定、口の形、待機中の動き、読み辞書、NG ワードなど)。このフォルダを控えておけば、画像と設定をまとめて残せます。消すと初期設定に戻ります。`characters` 直下の `.json` と face / lip の画像は Git に入りません。

**話す時だけ別の画像を使う**: 「アバター」タブの **Load Lip Image** で口を少し開けた絵を選ぶと、**lip 画像を使う** がオンになり、話している間だけその画像を動かします。ファイルを `characters/lip.png` (または `lip.jpg`) に置いても使えます (`characters/face.*` もあれば自動でオン、無ければ自分でオンにします)。口の中や歯がきれいに出ます。待機中は元の顔のままです。

- 顔画像と同じ構図・同じ縦横比にしてください。口以外が違うと、話し始めと終わりで絵が変わって見えます。
- Load Lip Image で選んだ画像は、再起動するまで `characters` の lip 画像より優先です。`characters` に lip 画像が無ければ、次の起動でも使います (コピーが `face-react/outputs/avatar/` に残ります)。`lip.png` と `lip.jpg` の両方がある時は `lip.png` を使います。
- `characters` の画像を差し替えたら、一度オフにしてからオンにすると読み直します。
- オンとオフは次の起動にも引き継がれます。画像が無い、または顔が見つからない時は、理由を表示して元の顔で話します。
- 「ん」で口が閉じきらない時は、同じタブの Mouth Shape Editor で「ん」の aaa を下げてください。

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
- **背景は無地の白、または透過 PNG** にしてください。フロントエンドが白い背景を透過にして重ねます。白以外の背景の絵を使うときは、下の BiRefNet をオンにします
- 顔が小さすぎる・横顔・手で顔が隠れている絵は、表情の生成が崩れます

自分が権利を持つ画像、または利用が許可された画像だけを使ってください。

### 背景を BiRefNet で切り抜く

設定の「アバター」タブ →「Chroma Key」の「BiRefNet で背景を切り抜く」をオンにすると、[BiRefNet](https://github.com/ZhengPeng7/BiRefNet) が人物だけを切り抜きます。背景が白でなくても使え、白い服や肌の明るい部分が透けることもありません。

- 初回はモデル (約 420MB) を Hugging Face からダウンロードします。モデルに付属する Python コードも実行するので、確認済みの版に固定しています
- オンにしてから効くまで、モデルの準備に数十秒〜1 分ほどかかります。その間も顔は動きます
- VRAM を約 0.8GB 追加で使い、顔のフレームレートは約 2 割下がります (RTX 3060 の実測で 11 → 9fps)
- 選択は保存され、次の起動でも使われます。オフにしたあと VRAM を空けるには再起動してください

#### TensorRT で軽くする (任意)

モデルを自分の GPU 用に変換しておくと、フレームレートの低下は約 5% (RTX 5070 の実測で 27 → 25.5fps)、オンにしてから効くまでの時間は数秒になります。`face-react` フォルダで次を実行し (数分かかります)、終わったら再起動してください。

```bat
.venv\Scripts\python.exe -m pip install tensorrt-cu12 onnx onnxscript
.venv\Scripts\python.exe tools\build_birefnet_trt.py --verify-image ..\characters\sample\face.png
```

変換した結果は、同じ種類の GPU でだけ使えます。GPU を替えたときや読み込めなかったときは自動で元の方式に戻るので、もう一度変換してください。

### 顔の描画を TensorRT で速くする (任意)

NVIDIA の GPU なら、顔を描くモデルを自分の GPU 用に変換しておくと、フレームレートが上がります。RTX 5070 の実測 (画面 1 枚) は次のとおりです。

| 高画質化 (設定の「アバター」タブ) | 変換前 | 変換後 |
|---|---|---|
| オフ | 約 23fps | 約 41fps |
| RealESRGAN Face Only | 約 15fps | 約 38fps |

`scripts\stop.bat` で止めてから `face-react` フォルダで次を実行し (全部で 5〜6 分かかります)、終わったら起動し直してください。`--image` には自分のキャラクターの画像を指定できます。

```bat
.venv\Scripts\python.exe -m pip install tensorrt-cu12 onnx onnxscript
.venv\Scripts\python.exe tools\build_liveportrait_trt.py --image ..\characters\sample\face.png
.venv\Scripts\python.exe tools\build_realesrgan_trt.py --verify-image ..\characters\sample\face.png
```

3 行目は、高画質化を使わないなら要りません。16 ビット版と、RTX の AI 専用回路 (Tensor コア) でさらに速い INT8 版を作り、自分の GPU で測って速い方を選びます (RTX 3060 では復元の計算が 37ms → 18ms)。INT8 版は肌などにごくわずかなざらつきが出るので、気になるときは `--fp16` を付けて作り直してください。変換の前後で絵がほぼ同じになるかを調べ、違いが大きければ設置しません。BiRefNet と同じく、変換した結果は同じ種類の GPU でだけ使え、読み込めないときは元の方式で動きます。

高画質化をオンにすると、顔を 1024×1024 で出します (オフのときは画像の大きさのまま)。設定で顔を大きく映すほど、細部の差が見えます。

顔を表示する画面 (ブラウザのタブや OBS) を複数開くと、フレームレートを分け合います。使わない画面は閉じてください。

## 配信の始め方

**YouTube のコメントを読むには**、`.env` に次の 2 つを書きます。書いておけば `start.bat` をダブルクリックするだけでコメントを読みます。

```
YOUTUBE_API_KEY=AIza...
YOUTUBE_CHANNEL=https://www.youtube.com/@あなたのハンドル
```

`YOUTUBE_CHANNEL` はチャンネルの URL・`@ハンドル`・`UC` で始まるチャンネル ID のどれでも構いません。配信を始める前に `start.bat` を起動しておけば、配信が始まるのを待ってからコメントを読み始めます。配信を取り直して動画が変わっても、新しい方に付いていきます。

返事をするのは、開いている画面のうち 1 つだけです。メイン画面 (`http://127.0.0.1:5173/`) を開いていればその画面が、開いていなければ OBS などに映している表示画面 (`?canvasWindow=1`) が 2〜3 秒待ってから返事します。画面を開く前に届いていたコメントには返事しません。

```bat
rem 起動 (.env に YOUTUBE_CHANNEL があればコメントも読む)
scripts\start.bat

rem 1 回だけ別の配信のコメントを読む (動画 ID または URL。.env の YOUTUBE_CHANNEL より優先)
scripts\start.bat -Video 動画ID

rem 別のキャラ / 別の GPU を使う
scripts\start.bat -Character characters\mychar\character.yaml -Gpu 1

rem 今回だけ Irodori-TTS の声で話す (.env の TTS_ENGINE より優先)
scripts\start.bat -Tts irodori
```

`start.bat` は Style-Bert-VITS2 (使うとき。まだ動いていなければ)、brain、TTS ブリッジ、face-react、chat-reader (`YOUTUBE_CHANNEL` か `-Video` があるときのみ)、frontend の順に起動し、それぞれが応答するまで最大 120 秒待ちます。失敗するとログの場所を表示して、起動済みのものを止めます。ログと PID は `logs/` に出ます。

コメントを読むには `.env` に `YOUTUBE_API_KEY` (YouTube Data API v3) が必要です。キーは Google Cloud Console でプロジェクトを作り、「API とサービス」で YouTube Data API v3 を有効にして、「認証情報」から API キーを作成します。

止めるとき:

```bat
scripts\stop.bat
```

### BGM を流す

`asset\BGM\bgm.mp3` が BGM としてくり返し流れます。音量は設定の「配信」タブ →「Audio Player」の「BGM の大きさ」で変えます (既定 10%、0 で無音)。

- 曲を替えるときは、同じ名前で上書きしてページを開き直します
- BGM は声と同じく、開いている画面ごとに流れます。設定の **Broadcast Mode** を押すと、メイン画面の声と BGM が消え、表示画面 (`http://127.0.0.1:5173/?canvasWindow=1`) だけから流れます (「Resume Preview」で戻ります)。OBS と普段のブラウザを同時に開いて二重に聞こえるときは、片方の URL を `http://127.0.0.1:5173/?mute=1` にすると、その画面の声と BGM が消えます
- 自分が配信で使ってよい曲だけを置いてください。`asset` フォルダは git に含まれるので、公開するリポジトリには、配ってよいファイルだけを入れてください

### OBS に映す

1. OBS の「ソース」に **ブラウザ** を追加します。
2. URL に `http://127.0.0.1:5173` を指定し、幅・高さを配信画面のサイズに合わせます。
3. 音声はページ (ブラウザ) が再生します。OBS に入れるには、ブラウザソースの「OBS で音声を制御」を有効にします。通常のブラウザで開くときは、自動再生の制限のため、ページを一度クリックしないと音が出ないことがあります。

**縦型 (9:16、1080×1920)** にするには、設定の「シーン」タブの Canvas Background で「縦型 (1080x1920)」を押します。開いている画面は OBS のブラウザソースも含めて 1 秒ほどで縦に切り替わるので、OBS のソースの幅・高さを 1080×1920 にしてください。縦型では字幕を出さず、会話は下のライブチャットに最新の 2 件を大きく表示します。色や音量は横型の設定を引き継ぎ、そのあとの変更は縦と横で別々に保存されます。横型と縦型を同時に映すときは、切り替えボタンを使わず、縦型のソースの URL を `http://127.0.0.1:5173/?canvasWindow=1&orientation=portrait` にします。

**画面に出す名前** は、同じタブの Theme & Layout の「アバター名」で変えられます (縦型・横型で共通)。空なら `character.yaml` の `name` を出します。変わるのは画面の表示だけで、呼びかけへの反応や人格は `character.yaml` のままです。

**カードの見た目** は、同じタブの Theme & Layout の「カード表示」で「デフォルト」と「かわいい」(ひらがなの見出し・丸い角) から選べます。ライブチャット・コメント・字幕 (Speech Card) の色は、その下の各カードの欄で変えられます。

## プロバイダーの選び方

`.env` にキーを書いたプロバイダーが使えます。起動時は、キーのあるものの先頭が選ばれます。起動時に指定する場合は `python -m brain --provider <名前>`、実行中の切り替えは brain の `/api/llm_backend` で行います。既定のモデル名は `brain/providers.yaml` で変えられます。

| プロバイダー | 環境変数 |
| --- | --- |
| OpenRouter | `OPENROUTER_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| xAI | `XAI_API_KEY` |
| さくら AI | `SAKURA_AI_API_KEY` |
| LM Studio (ローカル) | `LMSTUDIO_API_KEY` |
| (YouTube コメント読み取り) | `YOUTUBE_API_KEY` と `YOUTUBE_CHANNEL` |

**LM Studio** を使うと、API キーなしで手元の PC の LLM で動かせます。LM Studio でモデルをダウンロードし、Developer タブで Start Server を押して (既定は `http://127.0.0.1:1234`)、`.env` に `LMSTUDIO_API_KEY=lm-studio` と書きます。LM Studio で API トークンを必須にしていなければ、値は何でもかまいません。必須にしている場合は、LM Studio で発行した API トークンをそのまま書きます (モデル名などを書くと 401 で拒否されます)。モデルは LM Studio にあるチャット用モデルの先頭が使われ、フロントのモデル選択で変えられます。ポートを変えた場合は `brain/providers.yaml` の `api_base` を直してください。この場合、チャットの文章は PC の外に送られません。

LM Studio の LLM は、顔の生成・音声合成と同じ GPU の VRAM を使います。合計が VRAM に収まらないと、あふれた分がメインメモリに回って極端に遅くなります (実測: 12GB の GPU に顔・声・Gemma 4 E4B (6.3GB) を載せると、1 回の返事が単体の 1〜4 秒から 54 秒に)。次のどれかで収めてください。

- GPU が 2 枚あるなら、LM Studio の設定 (Hardware) で、顔の生成に使っていない方の GPU を選ぶ
- もっと小さいモデルや、量子化のビットが少ないモデルを選ぶ
- LM Studio で GPU に載せる層を減らす (GPU Offload)。CPU で動く分は遅くなりますが、VRAM からあふれた状態よりは速いことが多いです

返事のたびに、使ったトークン数が `logs\brain.log` に `[llm] ... prompt=1500 cached=1024 completion=80` のように出ます。`cached` は、プロバイダーのプロンプトキャッシュに乗って安くなった分です。プロンプトが短いとキャッシュされません (最低の長さはモデルごとに違い、1024 トークンが目安です)。

API キーは `.env` だけに書き、Git にコミットしたりチャットに貼ったりしないでください。

## プライバシーとトラブルシューティング

- `logs\` に各部品の標準出力 (`<部品名>.log`)・エラー (`<部品名>.err.log`)・PID が出ます。コメントや会話の一部がログに残ることがあるので、共有する前に中身を確認してください
- `face-react\viewers.db` に視聴者の名前がローカルに保存されます (Git には入りません)
- チャットの文章は、選んだ LLM プロバイダーに送信されます
- `.env` や API キーを配信画面に映さないでください
- ポート 5173 などをインターネットに公開しないでください (このキットはローカル利用が前提です)
- 起動しないときは `logs\*.err.log` を見て、`scripts\stop.bat` で止めてから再実行してください

## ライセンス

- このリポジトリは **Apache License 2.0** です (`LICENSE`)。`face-react/` は AdvancedLivePortrait-WebUI (Apache-2.0) を元にした改変物で、元の著作権表示は `face-react/NOTICE` に残しています
- **Style-Bert-VITS2 は AGPL-3.0** です。このリポジトリには含まれず、利用者が別途インストールします。そのライセンスと、使用する音声モデルのライセンスに従ってください
- **InsightFace 系の重みは非商用のみ**です。LivePortrait が使う顔検出などの重みに含まれており、商用での利用には別途許諾が必要です。重みは初回起動時に取得されるもので、このリポジトリには含まれません
- **Irodori-TTS は MIT** です (コードとモデル)。このリポジトリには含まれず、利用者が別途インストールします。モデルの配布ページにある倫理上の制限 (無断で人の声をまねない、など) にも従ってください
- LivePortrait (MIT) など、その他の依存ソフトウェアのライセンスは `face-react/NOTICE` を参照してください
