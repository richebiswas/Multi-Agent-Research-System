import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os  #folder and file management
from dotenv import load_dotenv
from rich import print
from langchain_core.tools import tool
load_dotenv()

tavily= TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str)-> str:
    """
    Use this tool to search the web for recent and reliable information on a topic. 
    Return Titles, URLs, and snippets.
    Input should be a search query.
    Output will be a string containing the search results.
    """

    results= tavily.search(query=query, max_results=5)
    out=[]
    for r in results['results']:
        out.append(
        f"Title:{r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n")


    return "\n-----\n".join(out)


# web scraping tool to scrape and return clean text content from a given URL for deeper reading.
@tool
def scrape_url(url: str) -> str:  
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()  #not taking nav and footer content as they are not relevant to the main content
        return soup.get_text(separator=" ", strip=True)[:3000] # taking only 3000 characters to avoid overwhelming the output
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"
