import pytest
from model.inference import DialogueInference

@pytest.fixture(scope="module")
def inference_model():
    """创建模型实例（模块级Fixture）"""
    return DialogueInference(quantize=False)

def test_model_generate(inference_model):
    """测试模型生成响应"""
    query = "什么是Python？"
    response = inference_model.generate(query)
    assert isinstance(response, str)
    assert len(response) > 0
    assert response != "抱歉，我暂时无法回答这个问题。"