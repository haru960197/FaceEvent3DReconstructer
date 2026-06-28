#!/usr/bin/env python3
"""
main.py
FaceEvent3DReconstructer メインエントリポイント

RGBカメラの3D顔メッシュランドマークとイベントカメラデータを統合し、
各イベントに3D空間座標 (X, Y, Z) を付与して events_3d.csv として出力する。

使い方:
    python main.py [オプション]

    --input-dir   INPUT_DIR   入力ファイルのディレクトリ (デフォルト: input)
    --output-dir  OUTPUT_DIR  出力ファイルのディレクトリ (デフォルト: output)
    --width       WIDTH       イベントカメラの画像幅 (デフォルト: 320)
    --height      HEIGHT      イベントカメラの画像高さ (デフォルト: 320)
    --log-level   LEVEL       ログレベル: DEBUG, INFO, WARNING (デフォルト: INFO)

入力ディレクトリに以下のファイルを配置してください:
    sync_log.csv
    sync_params.json
    events.csv
    landmark.csv
    transform_matrix.json
    calibration.json
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from src import (
    assign_3d_coords,
    build_position_buffers,
    load_calibration,
    load_events,
    load_landmarks,
    load_sync_log,
    load_sync_params,
    load_transform_matrix,
)


# ---------------------------------------------------------------------------
# ロガーセットアップ
# ---------------------------------------------------------------------------

def setup_logger(level: str) -> logging.Logger:
    """
    ロギングの設定を行う。

    Parameters
    ----------
    level : str
        ログレベル文字列 (DEBUG, INFO, WARNING, ERROR)

    Returns
    -------
    logging.Logger
        設定済みのルートロガー
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# メイン処理
# ---------------------------------------------------------------------------

def main() -> int:
    """
    メイン処理。

    Returns
    -------
    int
        終了コード (0: 成功, 1: エラー)
    """
    parser = argparse.ArgumentParser(
        description="RGBカメラ顔メッシュ × イベントカメラ統合 3D座標付与システム",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input-dir",
        default="input",
        help="入力ファイルのディレクトリ (デフォルト: input)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="出力ファイルのディレクトリ (デフォルト: output)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=320,
        help="イベントカメラの画像幅 (デフォルト: 320)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=320,
        help="イベントカメラの画像高さ (デフォルト: 320)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="ログレベル (デフォルト: INFO)",
    )
    args = parser.parse_args()

    logger = setup_logger(args.log_level)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FaceEvent3DReconstructer 起動")
    logger.info(f"  入力ディレクトリ  : {input_dir.resolve()}")
    logger.info(f"  出力ディレクトリ  : {output_dir.resolve()}")
    logger.info(f"  画像サイズ        : {args.width} x {args.height}")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # ステップ1: 入力ファイルの確認
    # ------------------------------------------------------------------
    required_files = [
        "sync_log.csv",
        "sync_params.json",
        "events.csv",
        "landmark.csv",
        "transform_matrix.json",
        "calibration.json",
    ]
    missing = [f for f in required_files if not (input_dir / f).exists()]
    if missing:
        logger.error(f"必要なファイルが見つかりません: {missing}")
        logger.error(f"入力ディレクトリ: {input_dir.resolve()}")
        return 1

    # ------------------------------------------------------------------
    # ステップ2: データ読み込み
    # ------------------------------------------------------------------
    logger.info("[1/4] データを読み込み中...")
    t_start = time.perf_counter()

    sync_log = load_sync_log(input_dir / "sync_log.csv")
    A, B = load_sync_params(input_dir / "sync_params.json")
    events_df = load_events(input_dir / "events.csv")
    landmarks_per_frame = load_landmarks(input_dir / "landmark.csv")
    rvec, tvec = load_transform_matrix(input_dir / "transform_matrix.json")
    intrinsics, distortion = load_calibration(input_dir / "calibration.json")

    t_load = time.perf_counter() - t_start
    logger.info(f"データ読み込み完了: {t_load:.2f}秒")

    # ------------------------------------------------------------------
    # ステップ3: ポジションバッファの事前生成
    # ------------------------------------------------------------------
    logger.info("[2/4] ポジションバッファを生成中...")
    t_buf_start = time.perf_counter()

    position_buffers = build_position_buffers(
        landmarks_per_frame=landmarks_per_frame,
        sync_log=sync_log,
        rvec=rvec,
        tvec=tvec,
        intrinsics=intrinsics,
        distortion=distortion,
        image_width=args.width,
        image_height=args.height,
    )

    t_buf = time.perf_counter() - t_buf_start
    logger.info(f"ポジションバッファ生成完了: {t_buf:.2f}秒 ({len(position_buffers)} フレーム)")

    if len(position_buffers) == 0:
        logger.error("ポジションバッファが1つも生成されませんでした。ランドマークデータを確認してください。")
        return 1

    # ------------------------------------------------------------------
    # ステップ4: イベントへの3D座標付与
    # ------------------------------------------------------------------
    logger.info("[3/4] イベントに3D座標を付与中...")
    t_ev_start = time.perf_counter()

    output_path = output_dir / "events_3d.csv"
    result_df = assign_3d_coords(
        events_df=events_df,
        position_buffers=position_buffers,
        sync_log=sync_log,
        A=A,
        B=B,
        output_path=output_path,
    )

    t_ev = time.perf_counter() - t_ev_start
    logger.info(f"イベント処理完了: {t_ev:.2f}秒")

    # ------------------------------------------------------------------
    # 完了サマリ
    # ------------------------------------------------------------------
    t_total = time.perf_counter() - t_start
    logger.info("=" * 60)
    logger.info("処理完了サマリ")
    logger.info(f"  有効イベント数  : {len(result_df)}")
    logger.info(f"  出力ファイル    : {output_path.resolve()}")
    logger.info(f"  総処理時間      : {t_total:.2f}秒")
    logger.info(f"    - データ読み込み : {t_load:.2f}秒")
    logger.info(f"    - バッファ生成   : {t_buf:.2f}秒")
    logger.info(f"    - イベント処理   : {t_ev:.2f}秒")
    logger.info("=" * 60)

    if len(result_df) == 0:
        logger.warning("有効なイベントが0件でした。入力データを確認してください。")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
