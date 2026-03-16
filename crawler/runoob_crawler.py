import asyncio
from typing import List, Dict
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from .base_crawler import BaseCrawler
from utils.common import read_txt, write_txt, write_jsonl
from utils.logger import logger


# 爬取数据Schema
class CrawledData(BaseModel):
    title: str = Field(..., description="文章标题")
    content: str = Field(..., description="文章正文")
    url: str = Field(..., description="来源URL")
    crawl_time: str = Field(..., description="爬取时间")


class RunoobCrawler(BaseCrawler):
    """Runoob网站爬虫：定制解析逻辑、增量爬取"""

    def __init__(self, proxy: str = None, max_concurrent: int = 10):
        super().__init__(proxy, max_concurrent)
        self.crawled_urls_path = "./data/crawled_urls.txt"
        self.crawled_urls = set(read_txt(self.crawled_urls_path))  # 已爬取URL集合
        self.logger = logger

    def parse_html(self, html: str, url: str) -> CrawledData | None:
        """解析Runoob页面HTML，提取标题和正文"""
        try:
            soup = BeautifulSoup(html, "html.parser")

            # 提取标题
            title_elem = soup.find("h1", class_="article-title") or soup.find("h1")
            title = title_elem.get_text(strip=True) if title_elem else "未知标题"

            # 提取正文（Runoob文章正文通常在article标签）
            content_elem = soup.find("article") or soup.find("div", class_="content")
            if not content_elem:
                self.logger.warning(f"未找到正文：{url}")
                return None

            # 清理正文（移除广告、导航等无关标签）
            for ad in content_elem.find_all(["div", "span"], class_=["ad", "nav", "footer"]):
                ad.decompose()
            content = content_elem.get_text(strip=True, separator="\n")

            # 数据校验
            data = CrawledData(
                title=title,
                content=content,
                url=url,
                crawl_time=self.get_crawl_time()
            )
            return data
        except Exception as e:
            self.logger.error(f"解析失败：{url}，错误：{str(e)}")
            return None

    async def crawl_url(self, url: str) -> Dict | None:
        """爬取单个URL并解析，返回标准化数据"""
        if url in self.crawled_urls:
            self.logger.info(f"URL已爬取，跳过：{url}")
            return None

        html = await self.fetch(url)
        if not html:
            return None

        parsed_data = self.parse_html(html, url)
        if parsed_data:
            self.crawled_urls.add(url)  # 标记为已爬取
            return parsed_data.model_dump()
        return None

    async def batch_crawl(self, urls: List[str], output_path: str = "./data/training_data/raw_data.jsonl") -> List[
        Dict]:
        """批量爬取URL列表，保存到jsonl文件"""
        if not urls:
            self.logger.warning("爬取URL列表为空")
            return []

        # 异步执行批量爬取
        tasks = [self.crawl_url(url) for url in urls]
        results = await asyncio.gather(*tasks)

        # 过滤None值，保留有效数据
        valid_data = [res for res in results if res is not None]

        if valid_data:
            # 追加写入爬取结果
            existing_data = read_txt(output_path)
            write_jsonl(output_path, existing_data + valid_data)
            # 更新已爬取URL记录
            write_txt(self.crawled_urls_path, list(self.crawled_urls))
            self.logger.info(f"批量爬取完成：共{len(urls)}个URL，有效数据{len(valid_data)}条")
        else:
            self.logger.warning("批量爬取无有效数据")

        return valid_data


# 测试用例
if __name__ == "__main__":
    # 爬取示例URL
    crawler = RunoobCrawler(proxy=None, max_concurrent=5)
    test_urls = ["https://www.runoob.com/python/python-tutorial.html"]
    asyncio.run(crawler.batch_crawl(test_urls))