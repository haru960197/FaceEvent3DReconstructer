"""
src/event_processor.py
イベントへの3D座標付与モジュール

各イベントのタイムスタンプをRGB時間に変換し、前後フレームの
ポジションバッファから3D座標を線形補間して付与する。
顔領域外のイベントは棄却する。
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def assign_3d_coords(
    events_df: pd.DataFrame,
    position_buffers: dict[int, np.ndarray],
    sync_log: pd.DataFrame,
    A: float,
    B: float,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    各イベントに3D座標を付与し、events_3d.csv として保存する。

    処理フロー:
    1. イベントのタイムスタンプを t_rgb [ms] = A * t_event [μs] + B で変換
    2. sync_log から前後フレームを二分探索で特定
    3. 前後フレームのポジションバッファから (X, Y, Z) を取得
    4. どちらかが nan → 棄却（顔外ノイズ）
    5. 時間的割合で線形補間し最終3D座標を決定
    6. 結果を events_3d.csv として出力

    Parameters
    ----------
    events_df : pd.DataFrame
        イベントデータ。カラム: x, y, polarity, timestamp_us
    position_buffers : dict[int, np.ndarray]
        フレームインデックス → shape (H, W, 3) のポジションバッファ
    sync_log : pd.DataFrame
        sync_log.csv の内容。timestamp_ms の昇順でソート済み。
    A : float
        タイムスタンプ変換係数
    B : float
        タイムスタンプ変換オフセット
    output_path : str or Path
        出力ファイルパス

    Returns
    -------
    pd.DataFrame
        3D座標付きイベントデータ。カラム: X, Y, Z, timestamp, polarity
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # sync_log からフレームのタイムスタンプ配列を取得（昇順ソート済み）
    frame_indices = sync_log["frame_index"].astype(int).to_numpy()
    frame_timestamps_ms = sync_log["timestamp_ms"].to_numpy(dtype=np.float64)

    # ポジションバッファが存在するフレームインデックスのセット
    available_frames = set(position_buffers.keys())

    # バッファが利用可能なフレームのみ sync_log をフィルタリング
    valid_mask = np.array([fi in available_frames for fi in frame_indices])
    frame_indices = frame_indices[valid_mask]
    frame_timestamps_ms = frame_timestamps_ms[valid_mask]

    # 有効なフレームが2つ未満の場合は処理不可
    if len(frame_indices) < 2:
        logger.error("有効なポジションバッファを持つフレームが2つ未満です。処理を中止します。")
        return pd.DataFrame(columns=["X", "Y", "Z", "timestamp", "polarity"])

    # 最初・最後のフレームのRGB時間（棄却判定に使用）
    t_rgb_first = frame_timestamps_ms[0]
    t_rgb_last = frame_timestamps_ms[-1]

    logger.info(
        f"処理対象フレーム: {len(frame_indices)} 個 "
        f"(t_rgb: {t_rgb_first:.3f} ms 〜 {t_rgb_last:.3f} ms)"
    )

    # イベントデータをNumPy配列として取得（高速処理のため）
    ev_x = events_df["x"].to_numpy(dtype=np.int32)
    ev_y = events_df["y"].to_numpy(dtype=np.int32)
    ev_pol = events_df["polarity"].to_numpy(dtype=np.int32)
    ev_ts_us = events_df["timestamp_us"].to_numpy(dtype=np.float64)

    # タイムスタンプをRGB時間に変換 [ms]
    ev_ts_rgb = A * ev_ts_us + B

    n_events = len(events_df)
    logger.info(f"全イベント数: {n_events}")

    # 結果格納用リスト（有効なイベントのみ追記）
    result_x = []
    result_y = []
    result_X = []
    result_Y = []
    result_Z = []
    result_ts = []
    result_pol = []

    # バッファのサイズを取得（画像サイズの境界チェック用）
    sample_buf = next(iter(position_buffers.values()))
    buf_height, buf_width = sample_buf.shape[0], sample_buf.shape[1]

    # 棄却カウンタ
    n_rejected_range = 0    # 時間範囲外
    n_rejected_nan = 0      # 顔外（nan）
    n_rejected_bounds = 0   # 座標範囲外
    n_valid = 0

    # 進捗ログ用
    log_interval = max(1, n_events // 10)

    for i in range(n_events):
        # 進捗表示
        if (i + 1) % log_interval == 0:
            logger.info(
                f"  イベント処理中: {i + 1}/{n_events} "
                f"(有効={n_valid}, 棄却_範囲外={n_rejected_range}, "
                f"棄却_顔外={n_rejected_nan})"
            )

        t_rgb = ev_ts_rgb[i]

        # 時間範囲外のイベントを棄却
        if t_rgb < t_rgb_first or t_rgb > t_rgb_last:
            n_rejected_range += 1
            continue

        # 二分探索で前後フレームのインデックスを特定
        # frame_timestamps_ms は昇順ソート済み
        # idx: t_rgb を挿入する位置（frame_timestamps_ms[idx-1] <= t_rgb < frame_timestamps_ms[idx]）
        idx = np.searchsorted(frame_timestamps_ms, t_rgb, side="right")

        # 境界処理: idx が 0 または len の場合のクリップ
        # (t_rgb_first から t_rgb_last の間にあるため、通常は 0 < idx < len になる)
        if idx == 0:
            idx = 1
        elif idx >= len(frame_timestamps_ms):
            idx = len(frame_timestamps_ms) - 1

        # 前フレーム (i) と後フレーム (i+1) のインデックスを取得
        fi_prev = frame_indices[idx - 1]
        fi_next = frame_indices[idx]
        t_prev = frame_timestamps_ms[idx - 1]
        t_next = frame_timestamps_ms[idx]

        # 座標の境界チェック
        x, y = ev_x[i], ev_y[i]
        if x < 0 or x >= buf_width or y < 0 or y >= buf_height:
            n_rejected_bounds += 1
            continue

        # 前後フレームのポジションバッファから (X, Y, Z) を取得
        buf_prev = position_buffers.get(fi_prev)
        buf_next = position_buffers.get(fi_next)

        if buf_prev is None or buf_next is None:
            n_rejected_nan += 1
            continue

        xyz_prev = buf_prev[y, x, :]  # shape (3,)
        xyz_next = buf_next[y, x, :]  # shape (3,)

        # 顔領域外チェック（nan の場合は棄却）
        if np.any(np.isnan(xyz_prev)) or np.any(np.isnan(xyz_next)):
            n_rejected_nan += 1
            continue

        # 前後フレーム間での時間的割合を計算（線形補間係数）
        dt = t_next - t_prev
        if dt <= 0.0:
            # 同一タイムスタンプの場合は前フレームの値をそのまま使用
            alpha = 0.0
        else:
            alpha = (t_rgb - t_prev) / dt

        # 線形補間で3D座標を決定
        xyz = xyz_prev + alpha * (xyz_next - xyz_prev)

        result_x.append(int(x))
        result_y.append(int(y))
        result_X.append(float(xyz[0]))
        result_Y.append(float(xyz[1]))
        result_Z.append(float(xyz[2]))
        result_ts.append(int(ev_ts_us[i]))
        result_pol.append(int(ev_pol[i]))
        n_valid += 1

    # 結果をDataFrameに変換
    result_df = pd.DataFrame({
        "x": result_x,
        "y": result_y,
        "X": result_X,
        "Y": result_Y,
        "Z": result_Z,
        "timestamp": result_ts,
        "polarity": result_pol,
    })

    # 統計情報のログ出力
    n_rejected_total = n_rejected_range + n_rejected_nan + n_rejected_bounds
    rejection_rate = n_rejected_total / n_events * 100 if n_events > 0 else 0.0
    logger.info("=" * 60)
    logger.info(f"処理完了:")
    logger.info(f"  全イベント数      : {n_events}")
    logger.info(f"  有効イベント数    : {n_valid}")
    logger.info(f"  棄却イベント数    : {n_rejected_total} ({rejection_rate:.1f}%)")
    logger.info(f"    - 時間範囲外    : {n_rejected_range}")
    logger.info(f"    - 顔領域外(nan) : {n_rejected_nan}")
    logger.info(f"    - 座標範囲外    : {n_rejected_bounds}")
    logger.info("=" * 60)

    # CSV 出力（ヘッダ: x,y,X,Y,Z,timestamp,polarity）
    result_df.to_csv(output_path, index=False, float_format="%.6f")
    logger.info(f"出力完了: {output_path}")

    return result_df
