import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer


class DialogueModel(nn.Module):
    """基于BERT的对话生成模型（简化版）"""

    def __init__(self, pretrained_model_name: str = "bert-base-chinese", num_classes: int = 1024):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained_model_name)
        self.tokenizer = BertTokenizer.from_pretrained(pretrained_model_name)
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_classes)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask=None, labels=None):
        """前向传播：返回logits和loss（如果提供labels）"""
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.fc(pooled_output)

        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)

        return {"logits": logits, "loss": loss}

    def generate_response(self, query: str, max_length: int = 512) -> str:
        """生成对话响应（简化版）"""
        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )

        with torch.no_grad():
            outputs = self.forward(**inputs)

        # 简化版生成逻辑（实际场景建议用transformers生成器）
        response_ids = outputs["logits"].argmax(dim=-1)
        response = self.tokenizer.decode(response_ids[0], skip_special_tokens=True)
        return response


# 测试用例
if __name__ == "__main__":
    model = DialogueModel()
    response = model.generate_response("什么是Python？")
    print(f"模型响应：{response}")