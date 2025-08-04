import json
from ragmultag.openrouter_client import OpenRouterClient
from ragmultag.web_search_agent import WebSearchAgent
from ragmultag.pdf_retrieval_agent import PDFRetrievalAgent # New import
import os # New import for path handling

class CryptoSentimentAgent:
    def __init__(self, pdf_dir: str = "cryptoyoutube/", api_key: str = None): # Added pdf_dir and api_key parameters
        self.llm_client = OpenRouterClient(api_key=api_key) # Pass api_key to OpenRouterClient
        
        # Define mandatory URLs for web search
        mandatory_web_urls = [
            "https://tr.okx.com/learn/haftalik-arastirma-raporu-13",
            "https://tr.okx.com/learn/haftalik-arastirma-raporu-12"
        ]
        self.web_search_agent = WebSearchAgent(mandatory_urls=mandatory_web_urls)
        self.pdf_retrieval_agent = PDFRetrievalAgent(pdf_dir) # Initialize PDF agent

        # Load PDF index if it exists, otherwise process PDFs
        if not self.pdf_retrieval_agent.load_index():
            print("PDF index not found or failed to load for CryptoSentimentAgent. Processing PDFs...")
            self.pdf_retrieval_agent.process_pdfs()
            if not self.pdf_retrieval_agent.load_index(): # Try loading again after processing
                print("Failed to process and load PDF index for CryptoSentimentAgent. PDF retrieval will not be available.")

    def _analyze_sentiment_from_content(self, content: str, query: str):
        """
        Uses the LLM to analyze the sentiment and extract key opinions from a given text content.
        """
        prompt = f"""
        Analyze the following text content related to cryptocurrency.
        Extract key opinions, predictions, and overall sentiment (bullish, bearish, neutral) regarding the crypto market or specific assets mentioned.
        Focus on insights from traders, analysts, or market commentators.

        User's original query: "{query}"

        Text Content:
        {content[:4000]} # Limit content to fit within prompt token limits

        Please provide a concise summary of the sentiment and key insights in JSON format.
        The JSON should have the following structure:
        {{
            "overall_sentiment": {{
                "bullish_percentage": "X%",
                "bearish_percentage": "Y%",
                "neutral_percentage": "Z%"
            }},
            "key_insights": [
                "Insight 1",
                "Insight 2"
            ],
            "specific_predictions": [
                "Prediction 1",
                "Prediction 2"
            ]
        }}
        If percentages are not directly inferable, provide a qualitative distribution (e.g., "high", "medium", "low" or "majority", "minority") for the percentages, or state "N/A".
        If multiple distinct opinions are present, try to represent them in the key_insights.
        """
        try:
            response = self.llm_client.send_prompt(prompt, max_tokens=500, temperature=0.5)
            return response
        except Exception as e:
            print(f"Error analyzing sentiment with LLM: {e}")
            return "Sentiment analysis failed."

    def get_aggregated_sentiment(self, query: str, num_search_results: int = 5):
        """
        Performs web searches and PDF retrieval for crypto opinions and aggregates sentiment from the results.
        """
        all_insights_content = []

        # 1. Retrieve insights from YouTube transcript PDFs
        print(f"\n[Crypto Sentiment Agent] YouTube transkriptlerinden bilgi alınıyor: '{query}'")
        pdf_chunks = self.pdf_retrieval_agent.retrieve_info(query, k=7) # Retrieve top 7 relevant chunks
        if pdf_chunks:
            for i, chunk in enumerate(pdf_chunks):
                print(f"  - PDF Analiz ediliyor: {chunk['source']} (Chunk ID: {chunk['chunk_id']})")
                if chunk['text'] and len(chunk['text']) > 50:
                    sentiment_analysis = self._analyze_sentiment_from_content(chunk['text'], query)
                    all_insights_content.append(f"Kaynak (YouTube PDF): {chunk['source']} (Sayfa: {chunk['page']})\nAnaliz: {sentiment_analysis}\n")
                else:
                    all_insights_content.append(f"Kaynak (YouTube PDF): {chunk['source']} (Sayfa: {chunk['page']})\nAnaliz: İçerik analizi için yeterli bilgi bulunamadı.\n")
        else:
            print("  - YouTube transkriptlerinde ilgili bilgi bulunamadı.")

        # 2. Perform web searches for crypto opinions
        print(f"\n[Crypto Sentiment Agent] Kripto görüşleri için web araması başlatılıyor: '{query}'")
        search_query = f"kripto piyasası görüşleri {query}" # Broaden search for general sentiment
        web_results = self.web_search_agent.get_web_information(search_query, num_search_results=num_search_results)

        if web_results:
            for i, result in enumerate(web_results):
                print(f"  - Web Analiz ediliyor: {result['title']} ({result['url']})")
                if result['full_content'] and len(result['full_content']) > 50: # Ensure enough content
                    sentiment_analysis = self._analyze_sentiment_from_content(result['full_content'], query)
                    all_insights_content.append(f"Kaynak (Web): {result['title']} ({result['url']})\nAnaliz: {sentiment_analysis}\n")
                else:
                    all_insights_content.append(f"Kaynak (Web): {result['title']} ({result['url']})\nAnaliz: İçerik analizi için yeterli bilgi bulunamadı.\n")
        else:
            print("  - Web'de kripto piyasası görüşleri bulunamadı.")

        if not all_insights_content:
            return "Kripto piyasası görüşleri veya YouTube transkriptlerinde ilgili bilgi bulunamadı."

        final_aggregation_prompt = f"""
        You have gathered various opinions and analyses on the cryptocurrency market from both web sources and YouTube video transcripts.
        Please synthesize these insights into an overall summary, highlighting common themes, divergent views, and any notable predictions.
        Aim to provide a balanced perspective.

        Crucially, analyze the sentiment from all sources and provide a "sentiment matrix" or summary of bullish, bearish, and neutral stances as percentages.
        This sentiment breakdown (bullish %, bearish %, neutral %) MUST always be included in the final response.
        If exact percentages are not directly inferable from the aggregated insights, provide a qualitative distribution (e.g., "majority bullish", "some bearish", "mostly neutral") or state "N/A" for percentages.

        Original user query: "{query}"

        Aggregated Insights from Web and YouTube:
        {"\n".join(all_insights_content)}

        Provide a comprehensive, well-structured response in the same language as the user's query.
        Start with the overall sentiment matrix/summary, then elaborate on key insights.
        """
        try:
            final_summary = self.llm_client.send_prompt(final_aggregation_prompt, max_tokens=1000, temperature=0.7)
            return final_summary
        except Exception as e:
            print(f"Error aggregating final sentiment: {e}")
            return "Kripto piyasası görüşleri özetlenirken bir hata oluştu."

if __name__ == "__main__":
    # Example usage
    sentiment_agent = CryptoSentimentAgent()
    test_query = "Bitcoin ve Ethereum için güncel piyasa görüşleri nelerdir?"
    
    print(f"Kripto piyasası görüşleri aranıyor: '{test_query}'")
    aggregated_sentiment = sentiment_agent.get_aggregated_sentiment(test_query)
    print("\n--- Agregasyon Sonucu ---")
    print(aggregated_sentiment)
