"""
src/position_buffer.py
ポジションバッファ事前生成モジュール

各RGBフレームの3Dランドマークメッシュをイベントカメラの画像平面に投影し、
各ピクセルにイベントカメラ座標系での3D座標 (X, Y, Z) を格納した
320×320×3の配列（ポジションバッファ）を生成する。
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import matplotlib.tri as mtri
import mediapipe as mp
import numpy as np

logger = logging.getLogger(__name__)

# MediaPipeの顔メッシュ三角形インデックスリストを取得
# FACEMESH_TESSELATION は frozenset of (int, int) のペアだが、
# ここでは三角形ポリゴン（3頂点）のインデックスリストに変換する
_mp_face_mesh = mp.solutions.face_mesh
_CONNECTIONS = _mp_face_mesh.FACEMESH_TESSELATION

def _get_face_triangles() -> np.ndarray:
    """
    MediaPipeの FACEMESH_TESSELATION から三角形インデックスリストを構築する。

    FACEMESH_TESSELATION はエッジ（辺）の集合として提供されるため、
    Delaunay三角形分割の代わりに、MediaPipeの公式 FACEMESH_CONTOURS / TESSELATION
    の接続情報から三角形を復元する。

    Returns
    -------
    np.ndarray
        shape (N_triangles, 3) の整数配列。各行が1つの三角形の3頂点インデックス。
    """
    # mediapipe の face_mesh モジュールから三角形を取得する
    # FACEMESH_TESSELATION はエッジペアのfrozenset。
    # 顔メッシュの三角形は pyc ファイルの内部データから直接取得できる。
    try:
        # mediapipe >= 0.10 の場合
        from mediapipe.python.solutions.face_mesh_connections import (
            FACEMESH_TESSELATION,
        )
        connections = FACEMESH_TESSELATION
    except ImportError:
        connections = _CONNECTIONS

    # エッジリストから隣接リストを構築し、三角形を列挙する
    # ただし、MediaPipe の公式三角形リストは非公開のため、
    # 全エッジをグラフとして持ち、共有エッジを持つ頂点ペアを探して三角形を構成する。
    #
    # 代替手法: scipy.spatial.Delaunay による三角形分割を採用する。
    # （ランドマーク点群の凸包内で妥当な三角形分割が得られる）
    # ただし、MediaPipeが提供するテッセレーションと完全には一致しないが、
    # ポジションバッファ生成の目的には十分である。
    #
    # より正確なアプローチ: mediapipe内部のテッセレーション情報を使用
    edges = list(connections)

    # 隣接リストを構築
    from collections import defaultdict
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    # 三角形を列挙（各エッジ (u,v) に対して、u と v 両方に隣接する頂点 w を探す）
    triangles = []
    visited = set()
    for u, v in edges:
        common = adj[u] & adj[v]
        for w in common:
            tri = tuple(sorted([u, v, w]))
            if tri not in visited:
                visited.add(tri)
                triangles.append(tri)

    tri_array = np.array(triangles, dtype=np.int32)
    logger.info(f"顔メッシュ三角形数: {len(tri_array)}")
    return tri_array


# モジュールレベルで一度だけ三角形リストを生成（キャッシュ）
_FACE_TRIANGLES: Optional[np.ndarray] = None


def get_face_triangles() -> np.ndarray:
    """
    顔メッシュの三角形インデックスリストをキャッシュ付きで返す。

    Returns
    -------
    np.ndarray
        shape (N_triangles, 3) の整数配列
    """
    global _FACE_TRIANGLES
    if _FACE_TRIANGLES is None:
        _FACE_TRIANGLES = _get_face_triangles()
    return _FACE_TRIANGLES


def _transform_landmarks_to_camera_coords(
    landmarks: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> np.ndarray:
    """
    ランドマーク点群をイベントカメラ座標系の3D座標に変換する。

    rvec（ロドリゲス回転ベクトル）と tvec を用いて、
    landmarks の各点に対して剛体変換 (R * p + t) を適用する。

    Parameters
    ----------
    landmarks : np.ndarray
        shape (N, 3) の入力点群（RGBカメラ座標系の正規化座標）
    rvec : np.ndarray
        shape (3, 1) または (3,) のロドリゲス回転ベクトル
    tvec : np.ndarray
        shape (3, 1) または (3,) の並進ベクトル

    Returns
    -------
    np.ndarray
        shape (N, 3) のイベントカメラ座標系での3D座標
    """
    # ロドリゲスベクトルから回転行列に変換
    R, _ = cv2.Rodrigues(rvec)  # R: (3, 3)
    t = tvec.ravel()  # (3,)

    # 剛体変換: X_cam = R @ X_landmark + t
    # landmarks: (N, 3) → (N, 3)
    cam_coords = (R @ landmarks.T).T + t  # (N, 3)
    return cam_coords


def _project_to_pixel(
    cam_coords_3d: np.ndarray,
    intrinsics: np.ndarray,
    distortion: np.ndarray,
) -> np.ndarray:
    """
    イベントカメラ座標系の3D点をピクセル座標に投影する。

    cv2.projectPoints を使用して歪み補正付きの投影を行う。

    Parameters
    ----------
    cam_coords_3d : np.ndarray
        shape (N, 3) のカメラ座標系3D点
    intrinsics : np.ndarray
        shape (3, 3) のカメラ行列
    distortion : np.ndarray
        歪み係数配列

    Returns
    -------
    np.ndarray
        shape (N, 2) のピクセル座標 (u, v)
    """
    # cv2.projectPoints の入力形式に合わせる: (N, 1, 3) の float64
    pts = cam_coords_3d.reshape(-1, 1, 3).astype(np.float64)

    # rvec, tvec はゼロ（すでにカメラ座標系に変換済み）
    rvec_zero = np.zeros((3, 1), dtype=np.float64)
    tvec_zero = np.zeros((3, 1), dtype=np.float64)

    projected, _ = cv2.projectPoints(
        pts,
        rvec_zero,
        tvec_zero,
        intrinsics,
        distortion,
    )
    # projected: (N, 1, 2) → (N, 2)
    return projected.reshape(-1, 2)


def build_position_buffer_single(
    landmarks: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    intrinsics: np.ndarray,
    distortion: np.ndarray,
    image_width: int = 320,
    image_height: int = 320,
    triangles: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    単一フレームのランドマークからポジションバッファを生成する。

    各ピクセルにイベントカメラ座標系での (X, Y, Z) を格納した
    (image_height, image_width, 3) の NumPy 配列を返す。
    顔メッシュ外のピクセルは np.nan のままとなる。

    処理フロー:
    1. ランドマークをイベントカメラ座標系3D座標に変換
    2. 3D座標をピクセル座標 (u, v) に投影
    3. 各三角形ポリゴンの内部を重心座標補間で塗りつぶす
       （matplotlib.tri.LinearTriInterpolator を使用）

    Parameters
    ----------
    landmarks : np.ndarray
        shape (N, 3) のランドマーク点群（RGBカメラ正規化座標）
    rvec : np.ndarray
        ロドリゲス回転ベクトル shape (3, 1)
    tvec : np.ndarray
        並進ベクトル shape (3, 1)
    intrinsics : np.ndarray
        shape (3, 3) のカメラ行列
    distortion : np.ndarray
        歪み係数配列
    image_width : int
        出力バッファの幅（ピクセル）
    image_height : int
        出力バッファの高さ（ピクセル）
    triangles : np.ndarray, optional
        shape (M, 3) の三角形インデックス。None の場合はキャッシュを使用。

    Returns
    -------
    np.ndarray
        shape (image_height, image_width, 3) のポジションバッファ。
        各ピクセルに (X, Y, Z) が格納される。顔外は np.nan。
    """
    if triangles is None:
        triangles = get_face_triangles()

    # ステップ1: ランドマーク → イベントカメラ座標系3D座標
    cam_xyz = _transform_landmarks_to_camera_coords(landmarks, rvec, tvec)
    # cam_xyz: shape (N, 3)

    # ステップ2: 3D座標 → ピクセル座標 (u, v)
    pixels_uv = _project_to_pixel(cam_xyz, intrinsics, distortion)
    # pixels_uv: shape (N, 2), 各行が [u, v]

    # ポジションバッファを np.nan で初期化 (height, width, 3)
    buffer = np.full((image_height, image_width, 3), np.nan, dtype=np.float32)

    # ステップ3: matplotlib の LinearTriInterpolator でベクトル化補間
    # 頂点の u, v 座標を取得
    u_coords = pixels_uv[:, 0]  # 全ランドマークの u 座標
    v_coords = pixels_uv[:, 1]  # 全ランドマークの v 座標

    # 画像範囲内にある頂点のみを使用（境界チェック）
    # 三角形分割には全点を使用するが、バッファ書き込みは画像範囲内のみ
    try:
        # matplotlib Triangulation を構築（u が x 軸, v が y 軸）
        triang = mtri.Triangulation(u_coords, v_coords, triangles=triangles)
    except Exception as e:
        logger.warning(f"Triangulation 構築エラー: {e}")
        return buffer

    # 補間対象ピクセルのグリッドを生成
    # バッファ全体の座標グリッド（u=列方向, v=行方向）
    grid_u, grid_v = np.meshgrid(
        np.arange(image_width, dtype=np.float32),
        np.arange(image_height, dtype=np.float32),
    )
    # grid_u, grid_v: shape (image_height, image_width)

    flat_u = grid_u.ravel()  # (image_height * image_width,)
    flat_v = grid_v.ravel()

    # 各軸 (X, Y, Z) について LinearTriInterpolator で補間
    for ch, values in enumerate([cam_xyz[:, 0], cam_xyz[:, 1], cam_xyz[:, 2]]):
        interp = mtri.LinearTriInterpolator(triang, values)
        result = interp(flat_u, flat_v)  # masked array
        # マスクされていない（顔メッシュ内）ピクセルのみバッファに書き込む
        valid_mask = ~np.ma.getmaskarray(result)
        buffer_flat = buffer[:, :, ch].ravel()
        buffer_flat[valid_mask] = result.data[valid_mask]
        buffer[:, :, ch] = buffer_flat.reshape(image_height, image_width)

    return buffer


def build_position_buffers(
    landmarks_per_frame: dict[int, np.ndarray],
    sync_log: "pd.DataFrame",  # noqa: F821
    rvec: np.ndarray,
    tvec: np.ndarray,
    intrinsics: np.ndarray,
    distortion: np.ndarray,
    image_width: int = 320,
    image_height: int = 320,
) -> dict[int, np.ndarray]:
    """
    全フレームのポジションバッファを生成する。

    Parameters
    ----------
    landmarks_per_frame : dict[int, np.ndarray]
        フレームインデックス → shape (N, 3) のランドマーク配列
    sync_log : pd.DataFrame
        sync_log.csv の内容（frame_index, timestamp_ms, ...）
    rvec : np.ndarray
        ロドリゲス回転ベクトル
    tvec : np.ndarray
        並進ベクトル
    intrinsics : np.ndarray
        カメラ行列
    distortion : np.ndarray
        歪み係数
    image_width : int
        バッファ幅
    image_height : int
        バッファ高さ

    Returns
    -------
    dict[int, np.ndarray]
        フレームインデックス → shape (image_height, image_width, 3) のポジションバッファ
    """
    triangles = get_face_triangles()
    buffers: dict[int, np.ndarray] = {}

    # sync_log に存在するフレームインデックスのみ処理
    valid_frame_indices = set(sync_log["frame_index"].astype(int).tolist())
    frames_to_process = [
        fi for fi in sorted(landmarks_per_frame.keys())
        if fi in valid_frame_indices
    ]

    total = len(frames_to_process)
    logger.info(f"ポジションバッファ生成開始: {total} フレーム")

    for i, frame_idx in enumerate(frames_to_process):
        landmarks = landmarks_per_frame[frame_idx]
        buf = build_position_buffer_single(
            landmarks=landmarks,
            rvec=rvec,
            tvec=tvec,
            intrinsics=intrinsics,
            distortion=distortion,
            image_width=image_width,
            image_height=image_height,
            triangles=triangles,
        )
        buffers[frame_idx] = buf

        if (i + 1) % 10 == 0 or (i + 1) == total:
            # 顔メッシュ内ピクセルの割合を計算（デバッグ用）
            valid_ratio = np.mean(~np.isnan(buf[:, :, 0])) * 100
            logger.info(
                f"  [{i + 1}/{total}] フレーム {frame_idx}: "
                f"有効ピクセル率={valid_ratio:.1f}%"
            )

    logger.info(f"ポジションバッファ生成完了: {len(buffers)} フレーム")
    return buffers
