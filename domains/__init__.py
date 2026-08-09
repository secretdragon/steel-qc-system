"""业务域注册表：钢材缺陷 / 道路缝隙等场景共用同一套级联流水线。"""
from __future__ import annotations

from .registry import DEFAULT_DOMAIN, DomainConfig, get_domain, list_domains

__all__ = ["DEFAULT_DOMAIN", "DomainConfig", "get_domain", "list_domains"]
