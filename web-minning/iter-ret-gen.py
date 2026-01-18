import time
import numpy as np
import faiss
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import google.generativeai as genai
from FlagEmbedding import BGEM3FlagModel
from collections import Counter
import string
import os
import logging
import pickle
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
# --- Configuration & Hyperparameters ---
@dataclass
class IterRetGenConfig:
    # Model Configs
    # retriever_model_name: str = "BAAI/bge-m3"
    retriever_model_name: str = "BAAI/bge-m3"
    llm_model_name: str = "gemini-2.5-flash-lite"
    # llm_model_name: str = "gemini-2.5-flash"
    
    # Algorithm Hyperparameters (from Paper)
    max_iterations: int = 3        # Paper suggests T=2 is optimal [cite: 26]
    top_k: int = 5                 # Paper retrieves top-5 paragraphs 
    
    # FAISS Config
    embedding_dim: int = 1024      # BGE-M3 dimension
    index_path: Optional[str] = '/web-minning/faiss_index.index'  # Path to save/load pre-indexed database
    
    # Generation Config
    temperature: float = 0.0       # Greedy decoding as per paper [cite: 106]

# --- Component 1: Retriever (BGE-M3 + FAISS) ---
class VectorDatabase:
    def __init__(self, config: IterRetGenConfig, documents: List[str]):
        self.config = config
        self.documents = documents
        self.logger = logging.getLogger(__name__)
        
        self.logger.info(f"Loading BGE-M3 Retriever from: {config.retriever_model_name}")
        # use_fp16=True for speed, BGE-M3 supports it
        self.encoder = BGEM3FlagModel(config.retriever_model_name, use_fp16=True)
        self.logger.info("BGE-M3 Retriever loaded successfully")
        
        # Try to load pre-indexed database, otherwise build and save

        print(config.index_path)
        print(self._index_exists(config.index_path))

        if config.index_path and self._index_exists(config.index_path):
            self.logger.info(f"Loading pre-indexed FAISS database from: {config.index_path}")
            self.index, loaded_documents = self._load_index(config.index_path)
            self.documents = loaded_documents
            self.logger.info(f"Loaded FAISS Index with {self.index.ntotal} vectors")
            if len(loaded_documents) != len(documents):
                self.logger.warning(f"Loaded {len(loaded_documents)} documents from index, but {len(documents)} were passed. Using loaded documents.")
        else:
            self.logger.info(f"Building FAISS Index for {len(documents)} documents...")
            self.index = self._build_index(documents)
            self.logger.info("FAISS Index built successfully")
            
            # Save the index if path is provided
            if config.index_path:
                self.logger.info(f"Saving FAISS Index to: {config.index_path}")
                self._save_index(config.index_path, self.index, self.documents)
                self.logger.info("FAISS Index saved successfully")

    def _build_index(self, docs):
        # BGE-M3 Dense Retrieval
        self.logger.debug(f"Encoding {len(docs)} documents with batch_size=12")
        embeddings = self.encoder.encode(docs, batch_size=12)['dense_vecs']
        self.logger.debug(f"Embeddings shape: {embeddings.shape}, dtype: {embeddings.dtype}")
        
        # Convert to float32 and ensure contiguous array (FAISS requirement)
        embeddings = np.ascontiguousarray(embeddings.astype('float32'))
        
        # Using FlatIP (Inner Product) for cosine similarity behavior
        index = faiss.IndexFlatIP(self.config.embedding_dim)
        index.add(embeddings)
        self.logger.info(f"FAISS Index created with {index.ntotal} vectors, dimension: {self.config.embedding_dim}")
        return index
    
    def _index_exists(self, index_path: str) -> bool:
        """Check if pre-indexed database files exist"""
        index_file = f"{index_path}.index"
        docs_file = f"{index_path}.docs.pkl"
        return os.path.exists(index_file) and os.path.exists(docs_file)
    
    def _save_index(self, index_path: str, index: faiss.Index, documents: List[str]):
        """Save FAISS index and documents to disk"""
        index_file = f"{index_path}.index"
        docs_file = f"{index_path}.docs.pkl"
        
        # Create directory if it doesn't exist
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(index, index_file)
        
        # Save documents list
        with open(docs_file, 'wb') as f:
            pickle.dump(documents, f)
    
    def _load_index(self, index_path: str):
        """Load FAISS index and documents from disk"""
        index_file = f"{index_path}.index"
        docs_file = f"{index_path}.docs.pkl"
        
        # Load FAISS index
        index = faiss.read_index(index_file)
        
        # Load documents list
        with open(docs_file, 'rb') as f:
            documents = pickle.load(f)
        
        return index, documents

    def search(self, query: str, k: int = None, return_ids: bool = False):
        """
        Search for documents similar to query.
        
        Args:
            query: Search query
            k: Number of results to return
            return_ids: If True, return (documents, ids, scores). If False, return documents only.
        
        Returns:
            If return_ids=False: List[str] of documents
            If return_ids=True: Tuple of (List[str], List[int], List[float]) - (documents, ids, scores)
        """
        k = k or self.config.top_k
        self.logger.debug(f"Searching for query: '{query[:100]}...' (k={k})")
        
        query_embedding = self.encoder.encode([query])['dense_vecs']
        
        # Convert to float32 and ensure contiguous array (FAISS requirement)
        query_embedding = np.ascontiguousarray(query_embedding.astype('float32'))
        
        D, I = self.index.search(query_embedding, k)
        
        retrieved_docs = [self.documents[i] for i in I[0]]
        retrieved_ids = I[0].tolist()
        scores = D[0].tolist()
        
        self.logger.debug(f"Retrieved {len(retrieved_docs)} documents. Top similarity scores: {scores[:3]}")
        
        if return_ids:
            return retrieved_docs, retrieved_ids, scores
        return retrieved_docs

# --- Component 2: Generator (Gemini) ---
class LLMGenerator:
    def __init__(self, config: IterRetGenConfig, api_key: str):
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initializing LLM Generator with model: {config.llm_model_name}")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(config.llm_model_name)
        self.config = config
        self.logger.info("LLM Generator initialized successfully")

    def generate(self, prompt: str) -> str:
        # Paper uses greedy decoding (temp=0) [cite: 106]
        self.logger.debug(f"Generating response with temperature={self.config.temperature}")
        self.logger.debug(f"Prompt length: {len(prompt)} characters")
        
        generation_config = genai.types.GenerationConfig(
            temperature=self.config.temperature,
            max_output_tokens=4096
        )
        response = self.model.generate_content(prompt, generation_config=generation_config)
        generated_text = response.text.strip()
        self.logger.debug(f"Generated response length: {len(generated_text)} characters")
        return generated_text

# --- Core Logic: SELF-ASK Class ---
class SelfAsk:
    def __init__(self, config: IterRetGenConfig, documents: List[str], api_key: str, doc_metadata: Optional[List[Dict[str, str]]] = None):
        self.logger = logging.getLogger(__name__)
        self.config = config
        self.logger.info(f"Initializing SelfAsk with {len(documents)} documents")
        self.retriever = VectorDatabase(config, documents)
        self.llm = LLMGenerator(config, api_key)
        # Store document metadata (id, title) for retrieval logging
        self.doc_metadata = doc_metadata if doc_metadata else []
        
        # Self-Ask prompt template (few-shot examples)
        self.prompt_template = ['''Question: Ai sống lâu hơn, Muhammad Ali hay Alan Turing?
Are follow up questions needed here: Yes.
Follow up: Muhammad Ali mất khi bao nhiêu tuổi?
Intermediate answer: Muhammad Ali mất khi 74 tuổi.
Follow up: Alan Turing mất khi bao nhiêu tuổi?
Intermediate answer: Alan Turing mất khi 41 tuổi.
So the final answer is: Muhammad Ali

Question: Người sáng lập craigslist sinh năm nào?
Are follow up questions needed here: Yes.
Follow up: Ai là người sáng lập craigslist?
Intermediate answer: Craigslist được sáng lập bởi Craig Newmark.
Follow up: Craig Newmark sinh năm nào?
Intermediate answer: Craig Newmark sinh ngày 6 tháng 12 năm 1952.
So the final answer is: 6 tháng 12 năm 1952

Question: Ai là ông ngoại của George Washington?
Are follow up questions needed here: Yes.
Follow up: Mẹ của George Washington là ai?
Intermediate answer: Mẹ của George Washington là Mary Ball Washington.
Follow up: Cha của Mary Ball Washington là ai?
Intermediate answer: Cha của Mary Ball Washington là Joseph Ball.
So the final answer is: Joseph Ball

Question: ''', 
'''
Are follow up questions needed here:''', ]
        
        self.intermediate = "\nIntermediate answer:"
        self.followup = "Follow up:"
        self.finalans = '\nSo the final answer is:'
        
        self.logger.info("SelfAsk initialized successfully")

    # def _get_answer_from_search(self, question: str) -> Optional[str]:
    #     """Search for answer using vector database"""
    #     retrieved_docs = self.retriever.search(question, k=3)
    #     if retrieved_docs:
    #         # Return the most relevant document as answer
    #         # In practice, you might want to extract a more concise answer
    #         return retrieved_docs[0]
    #     return None

    def _get_answer_from_search(self, question: str):
        docs, ids, scores = self.retriever.search(question, k=3, return_ids=True)

        print("\n================ RETRIEVAL DEBUG ================")
        print("QUERY:", question)
        for i, (doc_id, score, doc) in enumerate(zip(ids, scores, docs)):
            print(f"\n--- DOC {i} (ID: {doc_id}, Score: {score:.4f}) ---")
            print(doc[:800])  # cắt để khỏi spam
        print("=================================================\n")

        # Return the first document and retrieval info
        first_doc = docs[0] if docs else ""
        retrieval_info = {
            "query": question,
            "retrieved_docs": []
        }
        
        # Build retrieval info with id and title from metadata
        for doc_id, score, doc in zip(ids, scores, docs):
            doc_index = int(doc_id)
            doc_info = {
                "doc_index": doc_index,
                "score": float(score),
                "content_preview": doc[:500] + "..." if len(doc) > 500 else doc
            }
            
            # Add id and title from metadata if available
            if doc_index < len(self.doc_metadata):
                metadata = self.doc_metadata[doc_index]
                doc_info["doc_id"] = metadata.get("id", "")
                doc_info["doc_title"] = metadata.get("title", "")
            
            retrieval_info["retrieved_docs"].append(doc_info)
        
        return first_doc, retrieval_info

    # def _extract_question(self, text: str) -> str:
    #     """Extract follow-up question from LLM response"""
    #     if '\n' not in text:
    #         last_line = text
    #     else:
    #         last_line = text.split('\n')[-1]
        
    #     if ':' not in last_line:
    #         return last_line.strip()
    #     else:
    #         after_colon = last_line.split(':')[-1].strip()
    #         if after_colon.startswith(' '):
    #             after_colon = after_colon[1:]
    #         return after_colon

    def _extract_question(self, text: str) -> Optional[str]:
        lines = text.splitlines()
        for line in reversed(lines):
            if line.strip().startswith("Follow up:"):
                return line.split("Follow up:", 1)[1].strip()
        return None

    def _get_last_line(self, text: str) -> str:
        """Get the last line of text"""
        if '\n' not in text:
            return text
        else:
            return text.split('\n')[-1]

    def solve(self, query: str) -> Dict[str, Any]:
        start_time = time.time()
        self.logger.info(f"Starting SelfAsk solve for query: '{query}'")

        # ---- Build initial prompt ----
        cur_prompt = self.prompt_template[0] + query + self.prompt_template[1]

        prompt_history = []
        all_followups = []
        all_intermediate_answers = []
        retrieval_history = []

        # ---- First LLM call ----
        ret_text = self.llm.generate(cur_prompt)

        prompt_history.append({
            "step": 0,
            "prompt": cur_prompt,
            "response": ret_text,
            "type": "initial"
        })

        print("=== RAW LLM OUTPUT (STEP 0) ===")
        print(ret_text)
        print("================================")

        iteration = 0
        max_iterations = self.config.max_iterations

        # ---- Main Self-Ask loop ----
        while iteration < max_iterations:
            iteration += 1

            # 1. Extract follow-up question
            followup_question = self._extract_question(ret_text)
            if followup_question is None:
                self.logger.info("No more follow-up questions found.")
                break

            if followup_question in all_followups:
                self.logger.warning("Repeated follow-up detected. Stopping loop.")
                break

            all_followups.append(followup_question)
            self.logger.info(f"[Iter {iteration}] Follow-up: {followup_question}")

            # 2. Retrieve answer from vector DB
            external_answer, retrieval_info = self._get_answer_from_search(followup_question)
            # Save retrieval info
            retrieval_history.append(retrieval_info)
            
            if external_answer is None or external_answer == "":
                external_answer = ""
                self.logger.warning("No retrieval answer found.")
            else:
                # Increase limit to 1000 chars to preserve more context
                if len(external_answer) > 1000:
                    external_answer = external_answer[:1000] + "..."

            all_intermediate_answers.append(external_answer)

            # 3. Append to prompt
            cur_prompt += f"\nFollow up: {followup_question}"
            cur_prompt += f"{self.intermediate} {external_answer}"

            # 4. Generate next step
            ret_text = self.llm.generate(cur_prompt)

            prompt_history.append({
                "step": iteration,
                "prompt": cur_prompt,
                "response": ret_text,
                "type": "followup",
                "followup_question": followup_question,
                "intermediate_answer": external_answer
            })

            print(f"=== RAW LLM OUTPUT (STEP {iteration}) ===")
            print(ret_text)
            print("================================")

            # 5. Stop if final answer is produced
            if self.finalans in ret_text:
                self.logger.info("Final answer detected. Stopping Self-Ask loop.")
                break

        # ---- Ensure final answer exists ----
        if self.finalans not in ret_text:
            # Add instruction to ensure short answer format
            cur_prompt += self.finalans + " "
            ret_text = self.llm.generate(cur_prompt)

            prompt_history.append({
                "step": iteration + 1,
                "prompt": cur_prompt,
                "response": ret_text,
                "type": "final"
            })

        # Extract final answer from the last response, not from the full prompt
        final_answer = self._extract_final_answer(ret_text)

        latency = time.time() - start_time
        self.logger.info(
            f"SelfAsk completed in {latency:.2f}s | "
            f"Follow-ups: {len(all_followups)}"
        )

        return {
            "final_answer": final_answer,
            "full_response": cur_prompt,
            "followup_questions": all_followups,
            "intermediate_answers": all_intermediate_answers,
            "retrieval_history": retrieval_history,
            "prompt_history": prompt_history,
            "latency": latency
        }


    def _extract_final_answer(self, response_text: str) -> str:
        """Extract the final answer from the LLM response"""
        if not response_text or not response_text.strip():
            return ""
        
        # Look for "So the final answer is:" in the response
        if self.finalans in response_text:
            parts = response_text.split(self.finalans)
            if len(parts) > 1:
                answer = parts[-1].strip()
                # Remove any trailing newlines and clean up
                answer = answer.split('\n')[0].strip()
                # Remove trailing period if present
                if answer.endswith('.'):
                    answer = answer[:-1].strip()
                return answer
        
        # If no "So the final answer is:" found, try to find a short answer
        # Look for patterns like "X ngày", "X đồng", numbers, etc.
        lines = [line.strip() for line in response_text.split('\n') if line.strip()]
        
        # First, try to find a short line (likely the answer)
        for line in reversed(lines):
            # Skip very long lines (likely explanations)
            if len(line) > 150:
                continue
            # Look for common answer patterns
            if any(keyword in line.lower() for keyword in ['ngày', 'đồng', 'tháng', 'năm', 'giờ', 'phút']):
                # Clean up the answer
                answer = line.strip()
                if answer.endswith('.'):
                    answer = answer[:-1].strip()
                return answer
        
        # If still no answer, try to extract from the last short line
        for line in reversed(lines):
            if len(line) <= 100:  # Short line might be the answer
                answer = line.strip()
                if answer.endswith('.'):
                    answer = answer[:-1].strip()
                return answer
        
        # Last resort: return the last line
        if lines:
            return lines[-1]
        
        return ""

# --- Evaluation Metrics ---
class Evaluator:
    def normalize_answer(self, s):
        """Lower text and remove punctuation, articles and extra whitespace."""
        def remove_articles(text):
            return " ".join([word for word in text.split() if word not in ["a", "an", "the"]])
        def white_space_fix(text):
            return " ".join(text.split())
        def remove_punc(text):
            exclude = set(string.punctuation)
            return "".join(ch for ch in text if ch not in exclude)
        def lower(text):
            return text.lower()
        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def exact_match_score(self, prediction, ground_truth):
        return (self.normalize_answer(prediction) == self.normalize_answer(ground_truth))

    def f1_score(self, prediction, ground_truth):
        prediction_tokens = self.normalize_answer(prediction).split()
        ground_truth_tokens = self.normalize_answer(ground_truth).split()
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0: return 0
        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1

    def model_based_accuracy(self, prediction, ground_truth, llm_generator):
        # Implementation of Acc† (Section 4.2 in paper) 
        prompt = f"""
        Question: (Implicit in context)
        Prediction: {prediction}
        Ground-truth Answer: {ground_truth}
        
        Does the Prediction imply the Ground-truth Answer? Output Yes or No:
        """
        judgment = llm_generator.generate(prompt)
        return 1 if "yes" in judgment.lower() else 0

    def evaluate(self, results, ground_truths, llm_generator):
        logger = logging.getLogger(__name__)
        logger.info(f"Starting evaluation on {len(results)} results")
        metrics = {"EM": [], "F1": [], "Acc_dagger": [], "Latency": []}
        
        for idx, (res, gt) in enumerate(zip(results, ground_truths)):
            pred = res['final_answer']
            em = self.exact_match_score(pred, gt)
            f1 = self.f1_score(pred, gt)
            metrics["EM"].append(em)
            metrics["F1"].append(f1)
            # Acc† requires LLM call
            logger.debug(f"Evaluating result {idx+1}/{len(results)}: EM={em}, F1={f1:.3f}")
            acc_dagger = 0
            acc_dagger = self.model_based_accuracy(pred, gt, llm_generator)
            metrics["Acc_dagger"].append(acc_dagger)
            metrics["Latency"].append(res['latency'])
            
        final_metrics = {k: np.mean(v) for k, v in metrics.items()}
        logger.info(f"Evaluation completed. Final metrics: {final_metrics}")
        return final_metrics

# --- Example Usage ---
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Mock Data
    # my_documents = [
    #     "The 2015 AFL Rising Star award was won by Jesse Hogan.",
    #     "Jesse Hogan is a professional Australian rules footballer.",
    #     "Jesse Hogan is 195 cm tall.",
    #     "The AFL Rising Star is an annual award given to a standout young player."
    # ]
    import json
    document_file_path = 'web-minning\dichvucong_iHanoi_v1.0.jsonl'
    my_documents = []
    doc_metadata = []  # Store id and title for each document
    with open(document_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            my_documents.append(data['contents'])
            # Store metadata (id, title) for retrieval logging
            doc_metadata.append({
                "id": data.get('id', ''),
                "title": data.get('title', '')
            })
    print(len(my_documents))
    print(my_documents[0])
    
    # Set index path based on document file (saves to same directory)
    # index_path = os.path.join(os.path.dirname(document_file_path), 'faiss_index')
    index_path = 'faiss/filted/faiss_index'
    my_config = IterRetGenConfig(index_path=index_path)
    
    # Initialize
    # Replace with your actual API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set. Please set it in your .env file.")
    
    # Use SelfAsk instead of IterRetGen
    self_ask = SelfAsk(my_config, my_documents, api_key=api_key, doc_metadata=doc_metadata)
    
    # Run - Test với 1 item đầu tiên thôi
    with open(
        'web-minning\multi_hop_ihanoi_v1.0.json',
        'r',
        encoding='utf-8'
    ) as f:
        data = json.load(f)

    # Chỉ test với item đầu tiên
    
    # Uncomment để chạy tất cả items:
    for i,item in enumerate(data[:4]):
        query = item['multi_hop_question']
        result = self_ask.solve(query)
        print(f"Final Answer: {result['final_answer']}")
        print(f"Time Taken: {result['latency']:.2f}s")
        item['final_answer'] = result['final_answer']
        item['latency'] = result['latency']
        item['followup_questions'] = result['followup_questions']
        item['intermediate_answers'] = result['intermediate_answers']
        item['prompt_history'] = result['prompt_history']  # Lưu lịch sử prompts
        item['retrieval_history'] = result['retrieval_history']
        os.makedirs('result_iter', exist_ok=True)
        with open(f'result_iter/result_{i}.json', 'w', encoding='utf-8') as f:
            json.dump(item, f, indent=4, ensure_ascii=False)