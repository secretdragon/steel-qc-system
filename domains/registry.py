"""业务域注册：钢材缺陷 / 道路缝隙共用级联流水线，按 domain 切换配置。"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DomainConfig:
    key: str
    title: str
    classes: tuple[str, ...]
    # cls -> (defect_type, location, cause, suggestion) 中文质检报告模板
    defect_kb: dict[str, tuple[str, str, str, str]]
    data_yaml: str
    det_model: str
    local_engine: str
    expert_role: str
    image_noun: str
    sft_user_prompt: str

    @property
    def nc(self) -> int:
        return len(self.classes)

    @property
    def trt_output_channels(self) -> int:
        return 4 + self.nc

    def det_model_resolved(self) -> str:
        env = os.getenv(f"QC_DET_MODEL_{self.key.upper()}")
        return env or self.det_model

    def local_engine_resolved(self) -> str:
        env = os.getenv(f"QC_LOCAL_ENGINE_{self.key.upper()}")
        return env or self.local_engine

    def known_defect_terms(self) -> set[str]:
        terms = set(self.classes)
        for cls, (name, *_rest) in self.defect_kb.items():
            terms.add(name)
            terms.add(cls)
        return terms


STEEL = DomainConfig(
    key="steel",
    title="钢材表面缺陷",
    classes=(
        "crazing", "inclusion", "patches",
        "pitted_surface", "rolled-in_scale", "scratches",
    ),
    defect_kb={
        "crazing": ("龟裂", "表面网状裂纹", "冷却不均/应力集中", "调整冷却工艺，复检表面应力"),
        "inclusion": ("夹杂", "非金属夹杂物", "炼钢洁净度不足", "提升钢水洁净度，加强精炼"),
        "patches": ("斑块", "局部色差斑块", "氧化或脱碳不均", "检查加热炉气氛与温度"),
        "pitted_surface": ("麻点", "密集点蚀凹坑", "酸洗或氧化皮残留", "优化酸洗与除鳞工序"),
        "rolled-in_scale": ("压入氧化铁皮", "氧化皮压入表面", "除鳞不彻底", "加强高压水除鳞"),
        "scratches": ("划痕", "线状机械划伤", "辊面/导卫划伤", "检查辊面与导卫，修磨"),
    },
    data_yaml="data/neu_yolo/data.yaml",
    det_model="yolo_trt",
    local_engine="model_repository/yolo_trt/1/model.plan",
    expert_role="钢材表面质检专家",
    image_noun="钢材图像",
    sft_user_prompt=(
        "<image>你是钢材质检专家，分析缺陷并只输出JSON质检报告，"
        "字段：defect_type, location, severity(low/medium/high), cause, suggestion"
    ),
)

# RDD 标准四类路面病害（含纵向/横向/网状裂缝，覆盖「道路缝隙」场景）
ROAD = DomainConfig(
    key="road",
    title="道路路面缝隙/病害",
    classes=(
        "longitudinal_crack",
        "transverse_crack",
        "alligator_crack",
        "pothole",
    ),
    defect_kb={
        "longitudinal_crack": (
            "纵向裂缝", "沿行车方向延伸的线状缝隙", "温度应力与荷载疲劳",
            "开槽灌缝或局部铣刨重铺",
        ),
        "transverse_crack": (
            "横向裂缝", "垂直于行车方向的线状缝隙", "基层反射裂缝或材料收缩",
            "灌缝处理并排查基层病害",
        ),
        "alligator_crack": (
            "网状裂缝", "块状龟裂缝隙群", "沥青老化、水损害或重载磨耗",
            "局部铣刨加铺，必要时加固基层",
        ),
        "pothole": (
            "路面坑洞", "面层局部缺失形成的凹陷", "裂缝渗水导致材料剥离",
            "开挖补洞并修复周边裂缝",
        ),
    },
    data_yaml="data/road_yolo/data.yaml",
    det_model="yolo_trt_road",
    local_engine="model_repository/yolo_trt_road/1/model.plan",
    expert_role="道路路面巡检专家",
    image_noun="道路图像",
    sft_user_prompt=(
        "<image>你是道路路面巡检专家，分析缝隙/病害并只输出JSON巡检报告，"
        "字段：defect_type, location, severity(low/medium/high), cause, suggestion"
    ),
)

DOMAINS: dict[str, DomainConfig] = {
    STEEL.key: STEEL,
    ROAD.key: ROAD,
}

DEFAULT_DOMAIN = os.getenv("QC_DEFAULT_DOMAIN", "steel")


def get_domain(key: str | None = None) -> DomainConfig:
    k = (key or DEFAULT_DOMAIN).strip().lower()
    if k not in DOMAINS:
        known = ", ".join(sorted(DOMAINS))
        raise ValueError(f"未知业务域 {key!r}，可选: {known}")
    return DOMAINS[k]


def list_domains() -> list[str]:
    return sorted(DOMAINS)
