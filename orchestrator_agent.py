import json
from ragmultag.openrouter_client import OpenRouterClient
from ragmultag.pdf_retrieval_agent import PDFRetrievalAgent
from ragmultag.web_search_agent import WebSearchAgent as WebSearchAgent
from ragmultag.crypto_sentiment_agent import CryptoSentimentAgent
import os
 
class OrchestratorAgent:
    def __init__(self, pdf_dir: str):
        # WARNING: Hardcoding API key for demonstration purposes. NOT recommended for production.
        openrouter_api_key = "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"
        self.llm_client = OpenRouterClient(api_key=openrouter_api_key)
        self.pdf_retrieval_agent = PDFRetrievalAgent(pdf_dir)
        self.web_search_agent = WebSearchAgent()
        self.crypto_sentiment_agent = CryptoSentimentAgent(pdf_dir=pdf_dir, api_key=openrouter_api_key)
 
        # Load PDF index if it exists, otherwise process PDFs
        if not self.pdf_retrieval_agent.load_index():
            print("PDF index not found or failed to load. Processing PDFs...")
            self.pdf_retrieval_agent.process_pdfs()
            if not self.pdf_retrieval_agent.load_index(): # Try loading again after processing
                print("Failed to process and load PDF index. PDF retrieval will not be available.")
 
    def _determine_intent_and_route(self, query: str):
        """
        Uses the LLM to determine the intent of the user's query and
        decide which agent(s) to use.
        """
        print("\n[Orchestrator Agent] Niyet tespiti başlatılıyor...")
        prompt = f"""
STRICT INSTRUCTION: Your answer must always be in the same language as the user's question (Turkish or English). If the question is in Turkish, answer in Turkish; if in English, answer in English. Only use the language of the question, do not switch languages
 
You are the orchestrator of a crypto market analysis assistant. Analyze the user's query below.
Query: "{query}"
 
Available Tools/Agents:
1. Crypto_Sentiment_Analysis: Gathers and synthesizes current market views, opinions, and predictions from various online sources (e.g., articles, blogs, forums) and YouTube video transcripts regarding the overall cryptocurrency market or specific crypto assets. Use this if the user asks for general crypto market sentiment, trader opinions, or an overall outlook.

IMPORTANT: If the user's question is NOT related to cryptocurrency (e.g., Bitcoin, Ethereum, altcoins, blockchain, crypto trading, DeFi, NFTs, crypto news, market analysis, price predictions, etc.), do NOT call any agent. Just politely refuse as follows:
- If the question is in Turkish: "Üzgünüm, ben sadece kripto piyasası analizi ve kripto konularında yardımcı olabilirim. Lütfen kripto ile ilgili bir soru sorun."
- If the question is in English: "Sorry, I can only assist with crypto market analysis and crypto-related topics. Please ask a crypto-related question."
And in the JSON, only return "kullanilacak_etmen": "Red".

Please answer in the following format:
{{
  "amac": "What is the user's intent (e.g., crypto market sentiment)",
  "kullanilacak_etmen": "Crypto_Sentiment_Analysis" OR "Red",
  "web_sorgusu": "An optimized query for the Crypto_Sentiment_Analysis agent."
}}
"""
        try:
            response_text = self.llm_client.send_prompt(prompt, max_tokens=200, temperature=0.7)
            if response_text:
                # Attempt to parse JSON, handle potential LLM formatting issues
                try:
                    # Clean up response_text to ensure it's valid JSON
                    # Sometimes LLMs add extra text before/after JSON
                    json_start = response_text.find('{')
                    json_end = response_text.rfind('}') + 1
                    if json_start != -1 and json_end != -1:
                        clean_json_string = response_text[json_start:json_end]
                        return json.loads(clean_json_string)
                    else:
                        print("LLM response did not contain a valid JSON object.")
                        return {"kullanilacak_etmen": "Red", "amac": "JSON parse hatası"}
                except json.JSONDecodeError as e:
                    print(f"JSON decoding error: {e}")
                    print(f"Raw LLM response: {response_text}")
                    return {"kullanilacak_etmen": "Red", "amac": "JSON parse hatası"}
            return {"kullanilacak_etmen": "Red", "amac": "LLM yanıtı alınamadı"}
        except Exception as e:
            print(f"Error determining intent: {e}")
            return {"kullanilacak_etmen": "Red", "amac": "Niyet belirleme hatası"}

    def _generate_final_response(self, original_query: str, context_info: str, temperature: float = 0.7):
        """
        Uses the LLM to generate a final, coherent response based on the
        original query and gathered contextual information.
        """
        prompt = f"""
You are a helpful crypto market analysis assistant. Use the information below to answer the user's question.
User Question: "{original_query}"
 
Provided Contextual Information:
{context_info}
 
Please use the above context to generate a clear, comprehensive, and well-structured answer in the same language as the user's question (Turkish or English).
If the context includes "Kripto Piyasası Görüşleri ve Analizleri", synthesize these diverse opinions into an overall analysis, highlighting common themes, divergent views, and notable predictions. If applicable, provide a summary of bullish/bearish/neutral stances (e.g., "Trader A'ya göre Bitcoin yükselişte, Trader B ise düşüş bekliyor.").
Indicate the source of the information when appropriate (e.g., "Kripto dokümanlarına göre...", "Web'den alınan bilgilere göre...", "Kripto piyasası görüşlerine göre...").
STRICT INSTRUCTION: Your answer must always be in the same language as the user's question (Turkish or English). If the question is in Turkish, answer in Turkish; if in English, answer in English. Only use the language of the question, do not switch languages
"""
        try:
            response = self.llm_client.send_prompt(prompt, max_tokens=1000, temperature=0.7)
            return response
        except Exception as e:
            print(f"Error generating final response: {e}")
            return "Üzgünüm, yanıt oluşturulurken bir hata oluştu."

    def process_query(self, query: str):
        """Main method to process a user query."""
        print(f"\nProcessing user query: '{query}'")
        intent_data = self._determine_intent_and_route(query)
        print(f"[Orchestrator Agent] Tespit edilen niyet ve yönlendirme: {intent_data}")
 
        agent_to_use = intent_data.get("kullanilacak_etmen", "Red")
        web_query = intent_data.get("web_sorgusu", query)
 
        # If not crypto, politely refuse
        if agent_to_use == "Red":
            if any(char in query for char in "çğıöşüÇĞİÖŞÜ"):  # Turkish character check
                return "Üzgünüm, ben sadece kripto piyasası analizi ve kripto konularında yardımcı olabilirim. Lütfen kripto ile ilgili bir soru sorun."
            else:
                return "Sorry, I can only assist with crypto market analysis and crypto-related topics. Please ask a crypto-related question."
 
        context_info = ""
        temperature = 0.7
        # Directly call Crypto_Sentiment_Analysis as it's the only intended agent for crypto queries
        print(f"[Orchestrator Agent] Kripto Duyarlılık Analizi Etmeni çağrılıyor, sorgu: '{web_query}'")
        crypto_sentiment_results = self.crypto_sentiment_agent.get_aggregated_sentiment(web_query)
        if crypto_sentiment_results:
            context_info += "\nKripto Piyasası Görüşleri ve Analizleri:\n"
            context_info += crypto_sentiment_results + "\n"
        else:
            context_info += "Kripto piyasası görüşleri bulunamadı.\n"
        temperature = 0.7 # Keep a balanced temperature for synthesis
        
        print("\n[Orchestrator Agent] Nihai yanıt oluşturuluyor...")
        final_response = self._generate_final_response(query, context_info, temperature=temperature)
        return final_response
 
if __name__ == "__main__":
    # Ensure OPENROUTER_API_KEY is set in your environment variables
    # For testing, you might temporarily set it like this (NOT recommended for production):
    # os.environ["OPENROUTER_API_KEY"] = "sk-or-v1-..."
 
    pdf_folder_path = "cryptoyoutube/"
    orchestrator = OrchestratorAgent(pdf_folder_path)
 
    while True:
        user_input = input("\nSorgunuzu girin (çıkmak için 'exit' yazın): ")
        if user_input.lower() == 'exit':
            break
       
        response = orchestrator.process_query(user_input)
        print("\nNihai Yanıt:")
        print(response)
