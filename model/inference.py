import torch
import yaml
from functools import lru_cache
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from utils.logger import logger
from utils.common import read_jsonl


class DialogueInference:
    """模型推理类：支持量化、缓存、异步推理"""

    def __init__(self, model_path: str = "./model_checkpoints/latest", quantize: bool = True):
        self.model_path = model_path
        self.quantize = quantize
        self.logger = logger

        # 加载量化配置
        if quantize and torch.cuda.is_available():
            self.quant_config = BitsAndBytesConfig(
                load_in_8bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
        else:
            self.quant_config = None

        # 加载模型和tokenizer
        self._load_model()

    def _load_model(self):
        """加载模型（支持量化）"""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

            if self.quantize and torch.cuda.is_available():
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    quantization_config=self.quant_config,
                    device_map="auto",
                    trust_remote_code=True
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    device_map="auto",
                    trust_remote_code=True
                )

            self.model.eval()
            self.logger.info(f"模型加载成功：{self.model_path}，量化：{self.quantize}")
        except Exception as e:
            self.logger.error(f"模型加载失败：{str(e)}")
            raise

    @lru_cache(maxsize=1000)  # 缓存高频请求
    def generate(self, query: str, max_length: int = 512, temperature: float = 0.7) -> str:
        """
        生成对话响应
        :param query: 用户查询
        :param max_length: 生成最大长度
        :param temperature: 生成温度（越高越随机）
        :return: 响应文本
        """
        try:
            # 编码输入
            inputs = self.tokenizer(
                query,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length
            ).to(self.model.device)

            # 生成响应
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            # 解码响应
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            self.logger.debug(f"生成响应：{query} -> {response}")
            return response

        except Exception as e:
            self.logger.error(f"生成响应失败：{query}，错误：{str(e)}")
            return "抱歉，我暂时无法回答这个问题。"


# 测试用例
if __name__ == "__main__":
    inference = DialogueInference(quantize=True)
    response = inference.generate("如何学习Python编程？")
    print(f"用户：如何学习Python编程？")
    print(f"模型：{response}")