"""认证测试：QC_API_KEY 的三种行为（无鉴权放行 / 缺key拒绝 / 正确key放行）。

通过子进程隔离重载 settings：API_KEY 在 import 时读取环境变量，
故每种场景用独立的环境变量启动 TestClient。
"""
from __future__ import annotations

import hashlib
import importlib
import os

import pytest


def _fresh_client(api_key: str | None):
    """在指定 QC_API_KEY 下重新加载 gateway，返回 TestClient。"""
    os.environ["QC_MOCK"] = "1"
    if api_key is None:
        os.environ.pop("QC_API_KEY", None)
    else:
        os.environ["QC_API_KEY"] = api_key

    # 重新加载 config 与 main，使 settings.API_KEY 反映当前环境
    import gateway.config as config
    importlib.reload(config)
    import gateway.main as main
    importlib.reload(main)

    from fastapi.testclient import TestClient
    return TestClient(main.app)


@pytest.fixture
def img():
    return b"FAKE_" + hashlib.sha256(b"x").digest()


def test_no_key_allows_all(img):
    """未配置 QC_API_KEY：业务端点放行（开发/内网）。"""
    client = _fresh_client(None)
    r = client.post("/inspect", files={"file": ("a.png", img, "image/png")})
    assert r.status_code == 200


def test_key_required_when_configured(img):
    """配置 QC_API_KEY 后：缺 key 返回 401。"""
    client = _fresh_client("secret-key-123")
    r = client.post("/inspect", files={"file": ("a.png", img, "image/png")})
    assert r.status_code == 401


def test_wrong_key_rejected(img):
    """配置后：错误 key 返回 401。"""
    client = _fresh_client("secret-key-123")
    r = client.post(
        "/inspect",
        files={"file": ("a.png", img, "image/png")},
        headers={"X-API-Key": "wrong"},
    )
    assert r.status_code == 401


def test_correct_key_allows(img):
    """配置后：正确 key 放行。"""
    client = _fresh_client("secret-key-123")
    r = client.post(
        "/inspect",
        files={"file": ("a.png", img, "image/png")},
        headers={"X-API-Key": "secret-key-123"},
    )
    assert r.status_code == 200


def test_healthz_never_requires_key():
    """/healthz 始终不鉴权（供探针/LB）。"""
    client = _fresh_client("secret-key-123")
    r = client.get("/healthz")
    assert r.status_code == 200


def teardown_module(module):
    """恢复环境，避免污染其他测试模块。"""
    os.environ.pop("QC_API_KEY", None)
    import gateway.config as config
    importlib.reload(config)
    import gateway.main as main
    importlib.reload(main)
