# Tarkov Inventory Price Calculator

Escape from Tarkov のインベントリ／装備画面のスクリーンショットを読み込み、写っているアイテムを認識して、[tarkov.dev](https://tarkov.dev) の価格データから合計金額を自動計算する Windows デスクトップアプリです。

有料 API は一切使いません。価格データはローカルの SQLite に保存し、通常はオフラインで動作します。

> A Windows desktop app that reads an Escape from Tarkov inventory screenshot,
> recognizes the items in it, and estimates their total value from
> [tarkov.dev](https://tarkov.dev) price data — no paid APIs, fully offline
> once the local price database has been synced.

---

## 特徴

- **画像入力**: ファイル選択・クリップボード貼り付け・ドラッグ＆ドロップに対応
- **ハイブリッド認識**: 各アイテムアイコン上部の略称ラベル（例: `MGT`, `PP-91`, `Salewa`）を OCR で読み取り、tarkov.dev の `shortName` と照合。これを画像類似度（ハッシュ＋色＋エッジ）と組み合わせて判定します
- **解像度非依存**: フルスクリーンショットの UI スケールを内容から推定するため、1080p でも 1440p／4K でも、切り抜き画像でも動作します
- **価格基準の切り替え**: Flea 24時間平均 / Flea 最安値 / Trader 売却 / Base Price
- **オフライン動作**: 価格は手動更新。API が落ちていても最後に取得した DB を使います
- **完全無料・有料 API なし**

## 認識の仕組み

```
スクリーンショット
  ├─ 画面をタイル分割して OCR（小さなラベルも拾えるよう拡大してから認識）
  │     └─ 読み取ったテキストを DB の shortName と照合（前方/後方一致・編集距離）
  ├─ グリッド／スロット領域を検出し、占有セルからアイテム枠を推定
  └─ 各枠を参照アイコン（tarkov.dev の grid 画像）と類似度比較
        ↓
   OCR 一致でスコアを補強し、重複を抑制して確定
        ↓
   SQLite の価格 DB を参照して単価・小計・合計を算出
```

OCR には純 Rust の [`ocrs`](https://github.com/robertknight/ocrs) / [`rten`](https://github.com/robertknight/rten) を使用しており、外部バイナリや ONNX Runtime のネイティブ依存はありません。モデル（`.rten` 2ファイル・約12MB）は初回に自動ダウンロードされます。

## 動作環境

- Windows 10 / 11（x64）
- 実行のみなら配布バイナリだけで動作します
- ビルドには Rust（stable, edition 2024）と MSVC ツールチェーン（Visual Studio Build Tools ＋ Windows SDK）が必要です

## ビルド

```powershell
cargo build --release
```

生成物: `target\release\tarkov_inventory_price_calculator.exe`

> PowerShell から実行してください。Git Bash では GNU の `link` が MSVC リンカを隠してしまいリンクに失敗します。

## セットアップと使い方

### 1. 価格・アイテム画像の初回取得

```powershell
target\release\tarkov_inventory_price_calculator.exe --sync-assets
```

tarkov.dev の GraphQL API から全アイテムの価格・サイズ・アイコンを取得し、`data\tarkov_prices.sqlite` と `data\items\` に保存します。OCR モデルもここで取得されます。

### 2. GUI 起動

```powershell
cargo run --release
```

画像を読み込み「認識開始」を押すと、検出アイテムの一覧・単価・合計と、認識枠を重ねたプレビューが表示されます。プレビューはマウスホイールで拡大できます。

### CLI（認識テスト・デバッグ）

```powershell
# 認識結果を標準出力へ。--debug-overlay で認識枠を重ねた PNG を保存
... .exe --recognize <画像パス> --debug-overlay <出力.png>

# OCR が読み取った生テキストだけを確認（ラベル未検出の切り分け用）
... .exe --debug-ocr <画像パス>
```

## プロジェクト構成

```
src/
  main.rs         GUI（eframe/egui）と CLI エントリ
  recognition.rs  認識パイプライン（枠検出・OCR照合・画像類似・集計）
  ocr.rs          ocrs/rten による OCR とラベル照合
  price_api.rs    tarkov.dev GraphQL からの価格取得
  asset_cache.rs  アイテム画像のダウンロード・キャッシュ
  db.rs           SQLite（items / app_settings）
```

`data\`（価格 DB・アイテム画像）、`models\*.rten`（OCR モデル）、`dist\`、`target\` は生成物のため Git 管理外です。`--sync-assets` で再生成できます。

## 技術スタック

- **言語**: Rust（edition 2024）
- **GUI**: [eframe / egui](https://github.com/emilk/egui)
- **OCR**: [ocrs](https://github.com/robertknight/ocrs) + [rten](https://github.com/robertknight/rten)（純 Rust）
- **DB**: SQLite（rusqlite, bundled）
- **画像**: [image](https://github.com/image-rs/image)
- **価格データ**: [tarkov.dev](https://tarkov.dev) GraphQL API

## ライセンス

[MIT License](LICENSE) © 2026 shougundazo

## 免責事項

本プロジェクトは非公式のファンメイドツールであり、Battlestate Games とは一切関係ありません。"Escape from Tarkov" は Battlestate Games の商標です。価格・アイテムデータは [tarkov.dev](https://tarkov.dev) の公開 API を利用しています。ゲーム本体のアセットは同梱していません。
