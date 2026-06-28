# FaceEvent3DReconstructer

RGBカメラから取得した3D顔メッシュのランドマーク情報と、同期されたイベントカメラのデータを統合し、顔表面で発生した各イベントに対して3D空間座標 (X, Y, Z) を付与するPythonスクリプトです。

## 処理の概要

本スクリプトは、イベントごとにポリゴンとの交差判定を行う代わりに、**「ポジションバッファ」方式**を採用しています。

1. 各RGBフレームの3Dメッシュをイベントカメラの画像平面に投影
2. 320×320×3の配列（ポジションバッファ）にピクセルごとの3D座標 (X, Y, Z) を事前生成
3. イベントデータと時間補間してイベントごとに3D座標を付与

```
landmark.csv + transform_matrix.json + calibration.json
       ↓  cv2.projectPoints + MediaPipe テッセレーション
  ポジションバッファ [320×320×3] (フレームごと)
       ↓  events.csv + sync_params.json + sync_log.csv
  時間補間 → events_3d.csv (X, Y, Z, timestamp, polarity)
```

## ディレクトリ構成

```
FaceEvent3DReconstructer/
├── main.py                    # メインエントリポイント
├── requirements.txt           # 依存パッケージリスト
├── README.md                  # 本ファイル
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # 入力ファイル読み込みモジュール
│   ├── position_buffer.py     # ポジションバッファ生成モジュール
│   └── event_processor.py    # イベント処理・3D座標付与モジュール
├── input/                     # 入力ファイル置き場
│   ├── sync_log.csv
│   ├── sync_params.json
│   ├── events.csv
│   ├── landmark.csv
│   ├── transform_matrix.json
│   └── calibration.json
└── output/                    # 出力ファイル置き場
    └── events_3d.csv          # 3D座標付きイベントデータ
```

## 入力ファイルの仕様

| ファイル | カラム / キー | 説明 |
|---|---|---|
| `sync_log.csv` | `frame_index, timestamp_ms, led_status` | RGBフレームのタイムスタンプ情報 |
| `sync_params.json` | `"A"`, `"B"` | タイムスタンプ変換式パラメータ（`t_rgb [ms] = A × t_event [μs] + B`） |
| `events.csv` | `x, y, polarity, timestamp_us` | イベントカメラのデータ（先頭の `%geometry:` 行は自動スキップ） |
| `landmark.csv` | `frame_index, face_index, landmark_index, x_norm, y_norm, z_norm` | MediaPipeで取得した3Dランドマーク |
| `transform_matrix.json` | `"rvec"`, `"tvec"` | RGBカメラ→イベントカメラの外部パラメータ（`pnp_calibration` の出力） |
| `calibration.json` | `"intrinsics"`, `"distortion"` | イベントカメラの内部パラメータ |

## 出力ファイルの仕様

`output/events_3d.csv`

| カラム | 型 | 説明 |
|---|---|---|
| `X` | float | イベントカメラ座標系でのX座標 |
| `Y` | float | イベントカメラ座標系でのY座標 |
| `Z` | float | イベントカメラ座標系でのZ座標（奥行き） |
| `timestamp` | int | イベントのオリジナルタイムスタンプ [μs] |
| `polarity` | int | イベントの極性（1=ON, 0=OFF） |

## セットアップ

### 1. 仮想環境の作成

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

## 使い方

### 基本的な実行

```bash
source .venv/bin/activate
python main.py
```

デフォルトで `input/` ディレクトリからファイルを読み込み、`output/events_3d.csv` に結果を出力します。

### オプション指定

```bash
python main.py \
    --input-dir /path/to/input \
    --output-dir /path/to/output \
    --width 320 \
    --height 320 \
    --log-level INFO
```

| オプション | デフォルト | 説明 |
|---|---|---|
| `--input-dir` | `input` | 入力ファイルのディレクトリ |
| `--output-dir` | `output` | 出力ファイルのディレクトリ |
| `--width` | `320` | イベントカメラの画像幅 |
| `--height` | `320` | イベントカメラの画像高さ |
| `--log-level` | `INFO` | ログレベル（DEBUG/INFO/WARNING/ERROR） |

## アルゴリズムの詳細

### ポジションバッファ生成

1. `landmark.csv` の各フレームの468点に対して、`transform_matrix.json` の `rvec`, `tvec` を用いてイベントカメラ座標系の3D座標 (X, Y, Z) に変換します（`cv2.Rodrigues` + 剛体変換）。
2. `calibration.json` の `intrinsics`, `distortion` を用いて、各点のピクセル座標 (u, v) を計算します（`cv2.projectPoints`）。
3. MediaPipeの `FACEMESH_TESSELATION` から顔メッシュの三角形ポリゴンリストを構築します。
4. `matplotlib.tri.LinearTriInterpolator` を用いて、各三角形内部のすべてのピクセルに対して重心座標系による線形補間で (X, Y, Z) を一括計算します。
5. 顔メッシュ外のピクセルは `np.nan` のままとなります。

### イベントへの3D座標付与

1. `sync_params.json` の A, B を用いて、各イベントのタイムスタンプを `t_rgb [ms] = A × t_event [μs] + B` で変換します。
2. `np.searchsorted` による二分探索で前後フレームを O(log n) で特定します。
3. `t_rgb` が最初/最後のフレームの時間範囲外の場合、そのイベントを棄却します。
4. 前後フレームのポジションバッファの対応ピクセルが `np.nan` の場合（顔外）、棄却します。
5. 有効なイベントは時間的割合 `alpha = (t_rgb - t_prev) / (t_next - t_prev)` で線形補間します。

## 依存ライブラリ

| ライブラリ | 用途 |
|---|---|
| `numpy` | 行列演算・配列処理 |
| `opencv-python` | 座標変換（`cv2.projectPoints`, `cv2.Rodrigues`） |
| `scipy` | （補助的な数値計算） |
| `mediapipe` | 顔メッシュテッセレーション情報の取得 |
| `pandas` | CSVの読み込み・出力 |
| `matplotlib` | 三角形補間（`matplotlib.tri.LinearTriInterpolator`） |
