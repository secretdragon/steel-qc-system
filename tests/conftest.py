"""pytest 公共夹具。强制开启 MOCK 模式，使测试无需 GPU/大模型即可跑通。"""
from __future__ import annotations

import os

# 必须在导入 gateway 之前设置，使 Settings 读到 MOCK=1
os.environ.setdefault("QC_MOCK", "1")

import hashlib

import pytest


@pytest.fixture
def fake_image_bytes():
    """生成一张确定性的伪图像字节（不依赖真实图片）。"""
    return b"FAKE_PNG_" + hashlib.sha256(b"sample-defect").digest()


@pytest.fixture
def many_fake_images():
    """生成一批内容不同的伪图像，用于覆盖触发/不触发两种分支。"""
    return [b"img_%d_" % i + hashlib.sha256(str(i).encode()).digest() for i in range(20)]


@pytest.fixture
def client():
    """FastAPI 测试客户端（同步封装）。"""
    from fastapi.testclient import TestClient

    from gateway.main import app

    return TestClient(app)
