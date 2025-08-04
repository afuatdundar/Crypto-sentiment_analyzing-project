import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

class WebSearchAgent:
    def __init__(self, mandatory_urls: list = None):
        self.ddgs = DDGS()
        self.mandatory_urls = mandatory_urls if mandatory_urls is not None else []

    def search_web(self, query: str, max_results: int = 5):
        """
        Performs a web search using DuckDuckGo and returns a list of search results.
        Each result includes title, href (URL), and body (snippet).
        """
        try:
            results = self.ddgs.text(keywords=query, max_results=max_results)
            return results
        except Exception as e:
            print(f"Error during web search for '{query}': {e}")
            return []

    def extract_main_content(self, url: str):
        """
        Extracts the main textual content from a given URL.
        Attempts to clean up HTML to get relevant paragraphs and headings.
        """
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
            soup = BeautifulSoup(response.text, 'html.parser')

            # Remove script, style, and other irrelevant tags
            for script_or_style in soup(["script", "style", "header", "footer", "nav", "form", "aside"]):
                script_or_style.decompose()

            # Get text from common content tags
            content_tags = soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li'])
            main_content = "\n".join([tag.get_text(separator=" ", strip=True) for tag in content_tags])

            # Basic cleanup
            main_content = ' '.join(main_content.split()) # Remove extra whitespace
            return main_content
        except requests.exceptions.RequestException as e:
            print(f"Error accessing URL {url}: {e}")
            return None
        except Exception as e:
            print(f"Error extracting content from {url}: {e}")
            return None

    def get_web_information(self, query: str, num_search_results: int = 3):
        """
        Performs a web search, extracts content from the top results,
        and compiles the information, including mandatory URLs.
        """
        compiled_info = []
        processed_urls = set()

        # 1. Process mandatory URLs first
        for url in self.mandatory_urls:
            if url not in processed_urls:
                print(f"Fetching content from mandatory URL: {url}")
                main_content = self.extract_main_content(url)
                if main_content:
                    compiled_info.append({
                        'title': f"Mandatory Source: {url}",
                        'url': url,
                        'snippet': main_content[:100] + "..." if len(main_content) > 100 else main_content,
                        'full_content': main_content
                    })
                    processed_urls.add(url)
                else:
                    print(f"Could not fetch content from mandatory URL: {url}")

        # 2. Perform dynamic web search
        search_results = self.search_web(query, max_results=num_search_results)

        for i, result in enumerate(search_results):
            title = result.get('title', 'No Title')
            url = result.get('href', 'No URL')
            snippet = result.get('body', 'No Snippet')

            if url and url not in processed_urls: # Avoid processing duplicate URLs
                print(f"Fetching content from search result: {url}")
                main_content = self.extract_main_content(url)
                if main_content:
                    compiled_info.append({
                        'title': title,
                        'url': url,
                        'snippet': snippet,
                        'full_content': main_content
                    })
                    processed_urls.add(url)
                else:
                    compiled_info.append({
                        'title': title,
                        'url': url,
                        'snippet': snippet,
                        'full_content': "Could not extract full content."
                    })
            elif url:
                print(f"Skipping duplicate URL: {url}")
        return compiled_info

if __name__ == "__main__":
    # Example usage
    agent = WebSearchAgent()
    test_query = "enflasyon nedir güncel"
    print(f"Searching web for: '{test_query}'")
    web_info = agent.get_web_information(test_query, num_search_results=2)

    if web_info:
        for i, info in enumerate(web_info):
            print(f"\n--- Web Result {i+1} ---")
            print(f"Title: {info['title']}")
            print(f"URL: {info['url']}")
            print(f"Snippet: {info['snippet']}")
            print(f"Full Content (first 200 chars): {info['full_content'][:200]}...")
    else:
        print("No web information found.")
