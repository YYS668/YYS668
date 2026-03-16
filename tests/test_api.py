import pytest
from fastapi.testclient import TestClient
from server.dialogue_server import app

client = TestClient(app)

def test_health_check():
    """测试健康检查接口"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["code"] == 200
    assert response.json()["data"]["status"] == "healthy"

def test_dialogue_api():
    """测试对话接口"""
    response = client.post(
        "/api/dialogue",
        json={"query": "如何学习Python？", "max_length": 512, "temperature": 0.7}
    )
    assert response.status_code == 200
    assert response.json()["code"] == 200
    assert "response" in response.json()["data"]