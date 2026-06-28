"""
src/data_loader.py
各種入力ファイルの読み込みモジュール

全ての入力データをNumPy配列またはpandas DataFrameとして返す。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_sync_log(path: str | Path) -> pd.DataFrame:
    """
    sync_log.csv を読み込む。

    Parameters
    ----------
    path : str or Path
        sync_log.csv のパス

    Returns
    -------
    pd.DataFrame
        カラム: frame_index (int), timestamp_ms (float), led_status (int)
        timestamp_ms の昇順でソートされている。
    """
    df = pd.read_csv(path)
    df = df.sort_values("timestamp_ms").reset_index(drop=True)
    logger.info(f"sync_log 読み込み完了: {len(df)} フレーム")
    return df


def load_sync_params(path: str | Path) -> tuple[float, float]:
    """
    sync_params.json を読み込む。

    変換式: t_rgb [ms] = A * t_event [μs] + B

    Parameters
    ----------
    path : str or Path
        sync_params.json のパス

    Returns
    -------
    tuple[float, float]
        (A, B) の変換パラメータ
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    A = float(data["A"])
    B = float(data["B"])
    logger.info(f"sync_params 読み込み完了: A={A}, B={B}")
    return A, B


def load_events(path: str | Path) -> pd.DataFrame:
    """
    events.csv を読み込む。

    先頭行に '%geometry:320,320' などのメタデータ行が含まれる場合は
    自動的にスキップする。スキップ後の最初の行がヘッダか数値データかを
    自動判定し、ヘッダなしの場合は 'x,y,polarity,timestamp_us' を付与する。

    Parameters
    ----------
    path : str or Path
        events.csv のパス

    Returns
    -------
    pd.DataFrame
        カラム: x (int), y (int), polarity (int), timestamp_us (int)
        timestamp_us の昇順でソートされている。
    """
    path = Path(path)

    # '%' で始まる先頭のメタデータ行をスキップ。
    # その後の最初の行がヘッダ（文字列）か、データ（数値）かを判定する。
    skip_rows = 0
    first_data_line = ""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("%"):
                skip_rows += 1
            else:
                first_data_line = stripped
                break

    # 最初のデータ行がヘッダ行（文字列を含む）かどうかを判定する
    # 先頭フィールドが数値に変換できれば「ヘッダなし」と判断する
    has_header = True
    if first_data_line:
        first_field = first_data_line.split(",")[0].strip()
        try:
            float(first_field)
            # 先頭フィールドが数値 → ヘッダなし形式
            has_header = False
        except ValueError:
            # 先頭フィールドが文字列 → ヘッダあり形式
            has_header = True

    if has_header:
        # ヘッダあり: pandas に自動でカラム名を解析させる
        df = pd.read_csv(path, skiprows=skip_rows)
        # カラム名の正規化（timestamp または timestamp_us に対応）
        rename_map = {}
        for col in df.columns:
            col_lower = col.lower().strip()
            if col_lower in ("timestamp", "timestamp_us", "t"):
                rename_map[col] = "timestamp_us"
            elif col_lower == "x":
                rename_map[col] = "x"
            elif col_lower == "y":
                rename_map[col] = "y"
            elif col_lower in ("polarity", "p", "pol"):
                rename_map[col] = "polarity"
        df = df.rename(columns=rename_map)
    else:
        # ヘッダなし: カラム順は x, y, polarity, timestamp_us と仮定する
        df = pd.read_csv(
            path,
            skiprows=skip_rows,
            header=None,
            names=["x", "y", "polarity", "timestamp_us"],
        )

    # 型変換
    df["x"] = df["x"].astype(np.int32)
    df["y"] = df["y"].astype(np.int32)
    df["polarity"] = df["polarity"].astype(np.int32)
    df["timestamp_us"] = df["timestamp_us"].astype(np.float64)

    # タイムスタンプ昇順でソート
    df = df.sort_values("timestamp_us").reset_index(drop=True)

    logger.info(
        f"events 読み込み完了: {len(df)} イベント "
        f"(スキップ行={skip_rows}, ヘッダあり={has_header})"
    )
    return df


def load_landmarks(path: str | Path) -> dict[int, np.ndarray]:
    """
    landmark.csv を読み込み、フレームごとにグループ化する。

    Parameters
    ----------
    path : str or Path
        landmark.csv のパス

    Returns
    -------
    dict[int, np.ndarray]
        キー: frame_index (int)
        値: shape (N_landmarks, 3) の numpy 配列 [[x_norm, y_norm, z_norm], ...]
        face_index=0 の顔のみを対象とする（複数顔が検出された場合は最初の顔を使用）。
    """
    df = pd.read_csv(path)

    # face_index=0 のみ抽出（最初に検出された顔）
    df = df[df["face_index"] == 0].copy()

    landmarks_per_frame: dict[int, np.ndarray] = {}
    for frame_idx, group in df.groupby("frame_index"):
        # landmark_index でソートし、468点以内のみ使用する
        # （FACEMESH_TESSELATION のインデックスは 0〜467 の範囲）
        group = group.sort_values("landmark_index")
        group = group[group["landmark_index"] < 468]
        coords = group[["x_norm", "y_norm", "z_norm"]].to_numpy(dtype=np.float64)
        landmarks_per_frame[int(frame_idx)] = coords

    sample_n = next(iter(landmarks_per_frame.values())).shape[0]
    logger.info(
        f"landmarks 読み込み完了: {len(landmarks_per_frame)} フレーム, "
        f"各フレームのランドマーク数: {sample_n}"
    )
    return landmarks_per_frame


def load_transform_matrix(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    transform_matrix.json を読み込む。

    Parameters
    ----------
    path : str or Path
        transform_matrix.json のパス

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (rvec, tvec)
        rvec: shape (3, 1) または (3,) のロドリゲス回転ベクトル
        tvec: shape (3, 1) または (3,) の並進ベクトル
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rvec = np.array(data["rvec"], dtype=np.float64)
    tvec = np.array(data["tvec"], dtype=np.float64)

    # shape を (3, 1) に統一
    if rvec.ndim == 1:
        rvec = rvec.reshape(3, 1)
    if tvec.ndim == 1:
        tvec = tvec.reshape(3, 1)

    logger.info(f"transform_matrix 読み込み完了: rvec={rvec.ravel()}, tvec={tvec.ravel()}")
    return rvec, tvec


def load_calibration(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    calibration.json を読み込む。

    Parameters
    ----------
    path : str or Path
        calibration.json のパス

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (intrinsics, distortion)
        intrinsics: shape (3, 3) のカメラ行列
        distortion: shape (1, N) の歪み係数配列
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    intrinsics = np.array(data["intrinsics"], dtype=np.float64)
    distortion = np.array(data["distortion"], dtype=np.float64).reshape(1, -1)

    logger.info(f"calibration 読み込み完了: intrinsics shape={intrinsics.shape}, distortion={distortion}")
    return intrinsics, distortion
