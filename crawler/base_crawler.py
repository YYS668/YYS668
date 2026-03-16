import asyncio
import aiohttp
from datetime import datetime
from fake_useragent import UserAgent
from utils.logger import logger


class BaseCrawler:
    """基础异步爬虫类：封装通用请求逻辑、反反爬、并发控制"""

    def __init__(self, proxy: str = None, max_concurrent: int = 10):
        self.proxy = proxy
        self.max_concurrent = max_concurrent
        self.ua = UserAgent()
        self.semaphore = asyncio.Semaphore(max_concurrent)  # 并发控制信号量
        self.logger = logger

    async def fetch(self, url: str) -> str | None:
        """异步请求单个URL，返回响应文本"""
        async with self.semaphore:
            headers = {
                "User-Agent": self.ua.random,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                "Referer": "https://www.runoob.com/",
                "Cache-Control": "no-cache"
            }

            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
                    async with session.get(
                            url,
                            headers=headers,
                            proxy=self.proxy,
                            allow_redirects=True
                    ) as resp:
                        if resp.status == 200:
                            return await resp.text()
                        else:
                            self.logger.warning(f"请求失败：{url}，状态码：{resp.status}")
                            return None
            except aiohttp.ClientError as e:
                self.logger.error(f"网络错误：{url}，错误：{str(e)}")
                return None
            except asyncio.TimeoutError:
                self.logger.error(f"请求超时：{url}")
                return None
            except Exception as e:
                self.logger.error(f"未知错误：{url}，错误：{str(e)}")
                return None

    def get_crawl_time(self) -> str:
        """返回当前爬取时间（格式化）"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")