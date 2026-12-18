"""One camera definition for the hair benchmark.

World: metres, +Z up, the face looks toward -Y, +X is the character's left.
Camera: OpenCV world-to-camera, ``x_cam = R @ x_world + t``; x right, y down, z forward.

Image coordinates are continuous: pixel ``(i, j)`` covers ``[i, i+1) x [j, j+1)`` and its centre is
``(i + 0.5, j + 0.5)``. Under this convention the principal point of a centred camera is exactly
``(width / 2, height / 2)`` (the legacy cases store ``cx = 384`` for 768 px), resizing an image multiplies
``K`` by the scale factor exactly, and Blender's camera (principal point at the image centre, moved by
sensor shifts) is the same model. A rasteriser that evaluates a splat at integer coordinates instead of
pixel centres draws everything half a pixel late; ``pixel_center`` is the place to sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int

    @classmethod
    def from_view(cls, view: dict) -> "Camera":
        k = np.asarray(view["K"], dtype=np.float64)
        r = np.asarray(view["R"], dtype=np.float64)
        t = np.asarray(view["t"], dtype=np.float64).reshape(3)
        if k.shape != (3, 3) or r.shape != (3, 3):
            raise ValueError("camera K and R must be 3x3")
        if not np.allclose(r @ r.T, np.eye(3), atol=1e-5) or np.linalg.det(r) < 0:
            raise ValueError("camera R is not a proper rotation")
        return cls(K=k, R=r, t=t, width=int(view["width"]), height=int(view["height"]))

    @property
    def position(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) -> continuous image coordinates (N, 2) and camera depth (N,) in metres."""
        p = np.asarray(pts_world, dtype=np.float64) @ self.R.T + self.t
        z = p[:, 2]
        uv = np.stack([self.K[0, 0] * p[:, 0] / z + self.K[0, 2], self.K[1, 1] * p[:, 1] / z + self.K[1, 2]], axis=1)
        return uv, z

    def backproject(self, uv: np.ndarray, z: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        p = np.stack([(uv[:, 0] - self.K[0, 2]) / self.K[0, 0] * z, (uv[:, 1] - self.K[1, 2]) / self.K[1, 1] * z, z], axis=1)
        return (p - self.t) @ self.R

    def rescaled(self, width: int, height: int) -> "Camera":
        sx, sy = width / self.width, height / self.height
        k = self.K.copy()
        k[0, :] *= sx
        k[1, :] *= sy
        return Camera(K=k, R=self.R, t=self.t, width=int(width), height=int(height))

    @staticmethod
    def pixel_index(uv: np.ndarray) -> np.ndarray:
        return np.floor(np.asarray(uv, dtype=np.float64)).astype(np.int64)

    @staticmethod
    def pixel_center(index: np.ndarray) -> np.ndarray:
        return np.asarray(index, dtype=np.float64) + 0.5

    def blender_params(self, sensor_width_mm: float = 36.0) -> dict:
        """Blender camera settings that reproduce this camera (horizontal sensor fit, square pixels)."""
        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        if abs(fx - fy) > 1e-6 * fx:
            raise ValueError("Blender mapping needs square pixels (fx == fy); set a pixel aspect ratio instead")
        m = np.eye(4)
        m[:3, :3] = self.R.T @ np.diag([1.0, -1.0, -1.0])
        m[:3, 3] = self.position
        return {
            "sensor_fit": "HORIZONTAL",
            "sensor_width_mm": float(sensor_width_mm),
            "lens_mm": fx * sensor_width_mm / self.width,
            "shift_x": (self.width * 0.5 - float(self.K[0, 2])) / self.width,
            "shift_y": (float(self.K[1, 2]) - self.height * 0.5) / self.width,
            "matrix_world": m.tolist(),
            "resolution": [int(self.width), int(self.height)],
        }


def _axis_rotation(axis, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle_rad) * k + (1.0 - np.cos(angle_rad)) * (k @ k)


def orbit_camera(cam: Camera, center, *, yaw_deg: float, pitch_deg: float = 0.0) -> Camera:
    """``cam`` moved rigidly around ``center``: first raised by ``pitch_deg``, then turned by ``yaw_deg`` about +Z.

    Positive yaw is counter-clockwise seen from above, so a camera in front of the face (-Y) moves toward
    the character's left (+X), the sign ``protocol.camera_yaw_deg`` reports. Distance to ``center`` and the
    pixel ``center`` projects to are unchanged.
    """
    c = np.asarray(center, dtype=np.float64)
    q = _axis_rotation([0.0, 0.0, 1.0], np.radians(yaw_deg)) @ _axis_rotation(np.asarray(cam.R, dtype=np.float64)[0], -np.radians(pitch_deg))
    r = np.asarray(cam.R, dtype=np.float64) @ q.T
    t = np.asarray(cam.R, dtype=np.float64) @ (c - q.T @ c) + np.asarray(cam.t, dtype=np.float64)
    return Camera(K=np.asarray(cam.K, dtype=np.float64), R=r, t=t, width=cam.width, height=cam.height)
