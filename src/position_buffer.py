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
import numpy as np

logger = logging.getLogger(__name__)


def _get_face_triangles() -> np.ndarray:
    """
    MediaPipe 0.10.x の Tasks API から FACE_LANDMARKS_TESSELATION を取得し、
    三角形インデックスリストを構築する。

    MediaPipe 0.10.x では mp.solutions が廃止されているため、
    mediapipe.tasks.python.vision.face_landmarker.FaceLandmarksConnections
    を使用する。

    FACE_LANDMARKS_TESSELATION はエッジ（辺）の集合として提供されるため、
    エッジの隣接関係から三角形を復元する。

    Returns
    -------
    np.ndarray
        shape (N_triangles, 3) の整数配列。各行が1つの三角形の3頂点インデックス。
    """
    # MediaPipe 0.10.x の Tasks API を使用
    from mediapipe.tasks.python.vision.face_landmarker import (
        FaceLandmarksConnections,
    )
    connections = FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION

    # エッジリストを構築
    edges = [(c.start, c.end) for c in connections]

    # 隣接リストを構築（各頂点に隣接する頂点の集合）
    from collections import defaultdict
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    # 三角形を列挙（各エッジ (u, v) に対して u と v の共通隣接頂点 w を探す）
    # ただし重複を避けるために、u < v < w の順序でのみ登録する
    triangles = []
    visited: set[tuple[int, int, int]] = set()
    for u, v in edges:
        common = adj[u] & adj[v]
        for w in common:
            tri = tuple(sorted([u, v, w]))
            if tri not in visited:
                visited.add(tri)
                triangles.append(tri)

    tri_array = np.array(triangles, dtype=np.int32)
    logger.info(
        f"顔メッシュ三角形数: {len(tri_array)} "
        f"（エッジ数: {len(edges)}）"
    )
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
        shape (N, 3) の入力点群（RGBカメラ正規化座標）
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
    # landmarks: (N, 3) → cam_coords: (N, 3)
    cam_coords = (R @ landmarks.T).T + t
    return cam_coords


def _project_to_pixel(
    cam_coords_3d: np.ndarray,
    intrinsics: np.ndarray,
    distortion: np.ndarray,
) -> np.ndarray:
    """
    イベントカメラ座標系の3D点をピクセル座標に投影する。

    cv2.projectPoints を使用して歪み補正付きの投影を行う。
    すでにカメラ座標系に変換済みのため、rvec, tvec はゼロを渡す。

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

    # カメラ座標系への変換は完了済みのため、外部パラメータはゼロ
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
    1. ランドマークをイベントカメラ座標系3D座標に変換（剛体変換）
    2. 3D座標をピクセル座標 (u, v) に投影（cv2.projectPoints）
    3. scipy.spatial.Delaunay でピクセル座標から三角形分割を生成
    4. matplotlib.tri.LinearTriInterpolator で各三角形内部を
       重心座標系による線形補間でベクトル化して塗りつぶす

    Note:
        mediapipe の FACEMESH_TESSELATION 由来の三角形は、投影後の2D座標
        によって交差する三角形が生じ、matplotlib の TrapezoidMapTriFinder
        が失敗するケースがある。そのため、投影した2Dピクセル座標に対して
        scipy.spatial.Delaunay で新たに三角形分割を行う方式を採用する。
        これにより補間品質を維持しつつ安定した動作を保証する。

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
        使用しない（後方互換のために残している）

    Returns
    -------
    np.ndarray
        shape (image_height, image_width, 3) のポジションバッファ。
        各ピクセルに (X, Y, Z) が格納される。顔外は np.nan。
    """
    from scipy.spatial import Delaunay

    # ステップ1: ランドマーク → イベントカメラ座標系3D座標
    cam_xyz = _transform_landmarks_to_camera_coords(landmarks, rvec, tvec)
    # cam_xyz: shape (N, 3)

    # ステップ2: 3D座標 → ピクセル座標 (u, v)
    pixels_uv = _project_to_pixel(cam_xyz, intrinsics, distortion)
    # pixels_uv: shape (N, 2), 各行が [u, v]

    # ポジションバッファを np.nan で初期化 (height, width, 3)
    buffer = np.full((image_height, image_width, 3), np.nan, dtype=np.float32)

    # 全ランドマークの u, v 座標を取得
    u_coords = pixels_uv[:, 0]  # u = 列方向（水平）
    v_coords = pixels_uv[:, 1]  # v = 行方向（垂直）

    # ステップ3: scipy.spatial.Delaunay でピクセル座標から三角形分割を生成
    # MediaPipe 由来の三角形インデックスは投影後の2D座標で交差が生じることがあり
    # matplotlib の TrapezoidMapTriFinder が失敗するため、Delaunay を使用する
    points_2d = np.column_stack([u_coords, v_coords])
    try:
        dt = Delaunay(points_2d)
    except Exception as e:
        logger.warning(f"Delaunay 三角形分割エラー (フレームをスキップ): {e}")
        return buffer

    # ステップ4: matplotlib Triangulation + LinearTriInterpolator でベクトル化補間
    try:
        triang = mtri.Triangulation(u_coords, v_coords, triangles=dt.simplices)
    except Exception as e:
        logger.warning(f"Triangulation 構築エラー (フレームをスキップ): {e}")
        return buffer

    # 補間対象ピクセルのグリッドを生成
    # meshgrid: u=列方向 (0..width-1), v=行方向 (0..height-1)
    grid_u, grid_v = np.meshgrid(
        np.arange(image_width, dtype=np.float32),
        np.arange(image_height, dtype=np.float32),
    )
    flat_u = grid_u.ravel()  # shape: (image_height * image_width,)
    flat_v = grid_v.ravel()

    # X, Y, Z 各チャンネルについて LinearTriInterpolator で補間
    for ch, values in enumerate([cam_xyz[:, 0], cam_xyz[:, 1], cam_xyz[:, 2]]):
        try:
            interp = mtri.LinearTriInterpolator(triang, values.astype(np.float64))
        except Exception as e:
            logger.warning(f"LinearTriInterpolator 構築エラー (チャンネル {ch}): {e}")
            return buffer
        result = interp(flat_u, flat_v)  # 戻り値: masked array

        # マスクされていない（顔メッシュ内）ピクセルのみバッファに書き込む
        valid_mask = ~np.ma.getmaskarray(result)
        buffer_ch_flat = buffer[:, :, ch].ravel()
        buffer_ch_flat[valid_mask] = result.data[valid_mask].astype(np.float32)
        buffer[:, :, ch] = buffer_ch_flat.reshape(image_height, image_width)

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

    sync_log に存在するフレームインデックスのうち、landmarks_per_frame に
    データが存在するフレームのみ処理する。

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
        バッファ幅（ピクセル）
    image_height : int
        バッファ高さ（ピクセル）

    Returns
    -------
    dict[int, np.ndarray]
        フレームインデックス → shape (image_height, image_width, 3) のポジションバッファ
    """
    # 三角形リストをキャッシュしてループ外で1度だけ取得
    triangles = get_face_triangles()
    buffers: dict[int, np.ndarray] = {}

    # sync_log に存在するフレームインデックスと landmarks の積集合を処理対象とする
    valid_frame_indices = set(sync_log["frame_index"].astype(int).tolist())
    frames_to_process = sorted(
        fi for fi in landmarks_per_frame.keys() if fi in valid_frame_indices
    )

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

        # 10フレームごとに進捗と有効ピクセル率をログ出力
        if (i + 1) % 10 == 0 or (i + 1) == total:
            valid_ratio = np.mean(~np.isnan(buf[:, :, 0])) * 100
            logger.info(
                f"  [{i + 1}/{total}] フレーム {frame_idx}: "
                f"有効ピクセル率={valid_ratio:.1f}%"
            )

    logger.info(f"ポジションバッファ生成完了: {len(buffers)} フレーム")
    return buffers
