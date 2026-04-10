from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FamilyInfo:
    isa_family: str
    vendor: str
    model_family: str
    simd_name: str
    backend_family: str = "ort_cpu"
    blas_family: str = "unknown"


@dataclass(frozen=True)
class GlobalCalibration:
    beta_mem: float = 1.0
    beta_compute: float = 1.0
    beta_ctrl: float = 1.0
    beta_tile: float = 1.0

    def to_dict(self) -> dict[str, float]:
        return {
            "beta_mem": float(self.beta_mem),
            "beta_compute": float(self.beta_compute),
            "beta_ctrl": float(self.beta_ctrl),
            "beta_tile": float(self.beta_tile),
        }


DEFAULT_CALIBRATION = GlobalCalibration()
DEFAULT_PAGE_SIZE_BYTES = 4096


def as_jsonable_dataclass(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return value

