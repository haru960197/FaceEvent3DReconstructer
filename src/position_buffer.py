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


def _fix_winding_order(triangles: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """
    ランドマークの3D座標から頭部中心を推定し、すべての三角形の法線が
    外側（顔の表面から外向き）を向くように頂点の巻き順を統一する。
    
    MediaPipe の Z 軸は「奥が正、手前が負」であるため、中心から表面への
    ベクトル（外向き）と外積の向きを比較する。
    """
    head_center = np.mean(landmarks, axis=0)
    consistent_triangles = []
    for tri in triangles:
        i0, i1, i2 = tri
        A, B, C = landmarks[i0], landmarks[i1], landmarks[i2]
        outward_vec = (A + B + C) / 3.0 - head_center
        N = np.cross(B - A, C - A)
        # 内積が負であれば法線が内側を向いているため、頂点順序を逆転する
        if np.dot(N, outward_vec) < 0:
            consistent_triangles.append([i0, i2, i1])
        else:
            consistent_triangles.append([i0, i1, i2])
    return np.array(consistent_triangles, dtype=np.int32)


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
    バックフェースカリングとZバッファ法を用いた自前ラスタライザを使用。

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
        使用する三角形インデックス。Noneの場合はデフォルトを取得。

    Returns
    -------
    np.ndarray
        shape (image_height, image_width, 3) のポジションバッファ。
    """
    if triangles is None:
        triangles = get_face_triangles()

    # 巻き順の統一
    triangles = _fix_winding_order(triangles, landmarks)

    # ステップ1: ランドマーク → イベントカメラ座標系3D座標
    cam_xyz = _transform_landmarks_to_camera_coords(landmarks, rvec, tvec)

    # ステップ2: 3D座標 → ピクセル座標 (u, v)
    pixels_uv = _project_to_pixel(cam_xyz, intrinsics, distortion)

    # バッファの初期化
    z_buffer = np.full((image_height, image_width), np.inf, dtype=np.float32)
    pos_buffer = np.full((image_height, image_width, 3), np.nan, dtype=np.float32)

    # ステップ3: ソフトウェアラスタライズ
    # 画像全体のメッシュグリッドを一度に作成しておく
    grid_x, grid_y = np.meshgrid(
        np.arange(image_width, dtype=np.float32),
        np.arange(image_height, dtype=np.float32)
    )

    for tri in triangles:
        i0, i1, i2 = tri
        A3, B3, C3 = cam_xyz[i0], cam_xyz[i1], cam_xyz[i2]
        
        # 3.1 バックフェース・カリング
        # イベントカメラ座標系での法線ベクトル N を計算
        N = np.cross(B3 - A3, C3 - A3)
        
        # 法線ベクトルのZ成分を確認し、カメラ側（手前）を向いていない三角形を除外。
        # カメラは Z=-0.8付近におり、物体からカメラへのベクトルは +Z 方向となるため、
        # N.z > 0 が「カメラ側を向いている」ことになります。
        # N.z <= 0 の場合（あるいは透視投影を考慮した内積で判定する場合）はカリングします。
        # より正確な透視投影カリングとして N とカメラ視線 V の内積を使用します。
        V = (A3 + B3 + C3) / 3.0  # カメラは原点
        if np.dot(N, V) > 0:
            continue
            
        # N.z のみの簡易判定を使用する場合は以下の条件を使用：
        # if N[2] <= 0: continue

        # 3.2 2Dバウンディングボックスの取得
        u0, v0 = pixels_uv[i0]
        u1, v1 = pixels_uv[i1]
        u2, v2 = pixels_uv[i2]

        min_x = int(np.floor(min(u0, u1, u2)))
        max_x = int(np.ceil(max(u0, u1, u2)))
        min_y = int(np.floor(min(v0, v1, v2)))
        max_y = int(np.ceil(max(v0, v1, v2)))

        min_x = max(0, min_x)
        max_x = min(image_width - 1, max_x)
        min_y = max(0, min_y)
        max_y = min(image_height - 1, max_y)

        if min_x > max_x or min_y > max_y:
            continue

        # bbox内部のピクセル座標
        xx = grid_x[min_y:max_y+1, min_x:max_x+1]
        yy = grid_y[min_y:max_y+1, min_x:max_x+1]

        # 3.3 重心座標系の計算
        denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
        if abs(denom) < 1e-6:
            continue

        w0 = ((v1 - v2) * (xx - u2) + (u2 - u1) * (yy - v2)) / denom
        w1 = ((v2 - v0) * (xx - u2) + (u0 - u2) * (yy - v2)) / denom
        w2 = 1.0 - w0 - w1

        # ピクセルが三角形内部にあるかの判定マスク
        inside_mask = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        
        if not np.any(inside_mask):
            continue

        # 内部にあるピクセルのみ抽出
        w0_in = w0[inside_mask]
        w1_in = w1[inside_mask]
        w2_in = w2[inside_mask]

        # 3.4 補間された Z_interp を計算
        z_interp = w0_in * A3[2] + w1_in * B3[2] + w2_in * C3[2]
        
        # Zバッファ比較用の「深度」を定義
        # Z座標の絶対値（カメラ原点からの距離）を使用
        depth = np.abs(z_interp)

        # bbox部分の現在のZバッファを取得
        current_z_bbox = z_buffer[min_y:max_y+1, min_x:max_x+1]
        current_z_in = current_z_bbox[inside_mask]

        # 3.5 [重要] Z_interp が現在のZバッファより手前（距離が小さい）なら更新
        update_mask = depth < current_z_in

        if np.any(update_mask):
            # 更新が必要なピクセルのみの重み
            w0_up = w0_in[update_mask]
            w1_up = w1_in[update_mask]
            w2_up = w2_in[update_mask]

            x_interp = w0_up * A3[0] + w1_up * B3[0] + w2_up * C3[0]
            y_interp = w0_up * A3[1] + w1_up * B3[1] + w2_up * C3[1]
            z_up = z_interp[update_mask]
            d_up = depth[update_mask]

            # 2D配列にインデックスで書き込むため、相対インデックスを絶対座標に変換
            y_indices, x_indices = np.where(inside_mask)
            # update_mask でさらに絞り込み
            y_indices = y_indices[update_mask] + min_y
            x_indices = x_indices[update_mask] + min_x

            # Zバッファとポジションバッファの更新
            z_buffer[y_indices, x_indices] = d_up
            pos_buffer[y_indices, x_indices, 0] = x_interp
            pos_buffer[y_indices, x_indices, 1] = y_interp
            pos_buffer[y_indices, x_indices, 2] = z_up

    return pos_buffer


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
