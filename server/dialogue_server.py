import os
import yaml
import uvicorn
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator
from dotenv import load_dotenv
from model.inference import DialogueInference
from utils.logger import logger

# 加载环境变量和配置
load_dotenv()
with open("./configs/server.yaml", "r", encoding="utf-8") as f:
    server_config = yaml.safe_load(f)

# 初始化FastAPI应用
app = FastAPI(
    title="Dialogue API",
    description="AI对话系统API接口",
    version="1.0.0"
)

# 跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 接入Prometheus监控
Instrumentator().instrument(app).expose(app)

# 全局模型实例（单例）
model = None


def get_model():
    """依赖注入：获取模型实例"""
    global model
    if model is None:
        model = DialogueInference(
            model_path=os.getenv("MODEL_PATH", "./model_checkpoints/latest"),
            quantize=server_config["quantize"]
        )
    return model


# 请求/响应模型
class DialogueRequest(BaseModel):
    query: str = Field(..., description="用户查询", min_length=1, max_length=1000)
    max_length: int = Field(512, description="生成最大长度", ge=10, le=1024)
    temperature: float = Field(0.7, description="生成温度", ge=0.1, le=1.0)


class DialogueResponse(BaseModel):
    code: int = Field(200, description="状态码")
    msg: str = Field("success", description="状态信息")
    data: dict = Field(..., description="响应数据")


# 健康检查接口
@app.get("/health", response_model=DialogueResponse)
async def health_check():
    """健康检查接口"""
    return {
        "code": 200,
        "msg": "success",
        "data": {"status": "healthy", "version": "1.0.0"}
    }


# 对话接口
@app.post("/api/dialogue", response_model=DialogueResponse)
async def dialogue(
        request: DialogueRequest,
        model: DialogueInference = Depends(get_model)
):
    """对话生成接口"""
    try:
        # 生成响应
        response = model.generate(
            query=request.query,
            max_length=request.max_length,
            temperature=request.temperature
        )

        return {
            "code": 200,
            "msg": "success",
            "data": {
                "query": request.query,
                "response": response
            }
        }

    except Exception as e:
        logger.error(f"对话接口异常：{str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"服务器内部错误：{str(e)}"
        )


# 启动服务
if __name__ == "__main__":
    uvicorn.run(
        app,
        host=server_config["host"],
        port=server_config["port"],
        workers=server_config["workers"]
    )