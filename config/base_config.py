from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class BaseConfig:
    """
    全局基础配置。
    """
    project_name: str = "factor_fusion_simulation"
    seed: int = 42
    device: str = "cuda"
    output_root: Path = field(default_factory=lambda: Path("outputs"))
    log_level: str = "INFO"
    save_logs: bool = True
    save_figures: bool = True
    save_tables: bool = True
    save_checkpoints: bool = True

    def ensure_dirs(self) -> None:
        """
        创建输出目录。
        """
        self.output_root.mkdir(parents=True, exist_ok=True)
        (self.output_root / "logs").mkdir(parents=True, exist_ok=True)
        (self.output_root / "figures").mkdir(parents=True, exist_ok=True)
        (self.output_root / "tables").mkdir(parents=True, exist_ok=True)
        (self.output_root / "checkpoints").mkdir(parents=True, exist_ok=True)