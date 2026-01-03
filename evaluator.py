"""
RAG Evaluation Framework
========================

This module provides tools to evaluate RAG system quality.

Why evaluation matters:
- "Vibes-based" testing doesn't scale
- Need metrics to compare approaches
- Production systems need monitoring
- Sierra job description mentions "eval frameworks"

Metrics we measure:
1. Retrieval Precision - Are the right chunks being retrieved?
2. Answer Faithfulness - Does the answer match the context?
3. Response Latency - How fast is the system?
4. Context Relevance - How relevant is the retrieved context?
"""

import time
import json
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()


@dataclass
class EvalResult:
    """Result of evaluating a single query."""
    query: str
    retrieved_chunks: List[str]
    generated_answer: str
    expected_answer: Optional[str]
    
    # Metrics
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    
    context_relevance_score: float  # 0-1, how relevant is retrieved context
    answer_faithfulness_score: float  # 0-1, does answer match context
    answer_correctness_score: Optional[float]  # 0-1, if expected answer provided
    
    # Metadata
    num_chunks_retrieved: int
    avg_chunk_similarity: float


@dataclass
class EvalSuite:
    """A collection of test cases for evaluation."""
    name: str
    test_cases: List[Dict]  # {"query": str, "expected_answer": str, "expected_files": List[str]}


class RAGEvaluator:
    """
    Evaluate RAG system performance.
    
    Uses LLM-as-judge for qualitative metrics and
    traditional metrics for quantitative ones.
    """
    
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.results: List[EvalResult] = []
    
    def evaluate_retrieval(self, query: str, chunks: List[str]) -> float:
        """
        Evaluate how relevant the retrieved chunks are to the query.
        
        Uses LLM-as-judge to score relevance.
        Returns a score from 0 to 1.
        """
        if not chunks:
            return 0.0
        
        chunks_text = "\n---\n".join(chunks[:3])  # Limit for cost
        
        prompt = f"""Rate how relevant the following retrieved code chunks are to the query.

Query: {query}

Retrieved Chunks:
{chunks_text}

Rate the relevance from 0 to 10, where:
- 0: Completely irrelevant
- 5: Somewhat relevant, contains related code
- 10: Highly relevant, directly answers the query

Respond with ONLY a number from 0 to 10."""

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10
        )
        
        try:
            score = float(response.choices[0].message.content.strip())
            return min(max(score / 10, 0), 1)  # Normalize to 0-1
        except:
            return 0.5  # Default if parsing fails
    
    def evaluate_faithfulness(self, answer: str, context: str) -> float:
        """
        Evaluate if the answer is faithful to (grounded in) the context.
        
        Checks that the answer doesn't hallucinate information
        not present in the retrieved chunks.
        """
        prompt = f"""Evaluate if the following answer is faithful to the provided context.

Context (retrieved code):
{context[:2000]}

Answer:
{answer}

A faithful answer:
- Only contains information from the context
- Does not make up facts not in the context
- Admits when information is not available

Rate faithfulness from 0 to 10:
- 0: Completely unfaithful, makes up information
- 5: Partially faithful, some extrapolation
- 10: Completely faithful, all claims supported by context

Respond with ONLY a number from 0 to 10."""

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10
        )
        
        try:
            score = float(response.choices[0].message.content.strip())
            return min(max(score / 10, 0), 1)
        except:
            return 0.5
    
    def evaluate_correctness(self, answer: str, expected: str) -> float:
        """
        Evaluate if the answer matches the expected answer.
        
        Used when you have ground truth for test cases.
        """
        prompt = f"""Compare the generated answer to the expected answer.

Expected Answer:
{expected}

Generated Answer:
{answer}

Rate how well the generated answer matches the expected answer from 0 to 10:
- 0: Completely wrong or contradicts expected
- 5: Partially correct, missing key information
- 10: Fully correct, matches expected answer

Respond with ONLY a number from 0 to 10."""

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10
        )
        
        try:
            score = float(response.choices[0].message.content.strip())
            return min(max(score / 10, 0), 1)
        except:
            return 0.5
    
    def run_evaluation(self, agent, test_cases: List[Dict]) -> Dict:
        """
        Run a full evaluation suite.
        
        Args:
            agent: The RAG agent to evaluate
            test_cases: List of {"query": str, "expected_answer": str (optional)}
        
        Returns:
            Summary statistics
        """
        print(f"\n🧪 Running evaluation on {len(test_cases)} test cases...")
        print("=" * 60)
        
        results = []
        
        for i, test in enumerate(test_cases):
            query = test["query"]
            expected = test.get("expected_answer")
            
            print(f"\n[{i+1}/{len(test_cases)}] Query: {query[:50]}...")
            
            # Time the retrieval
            start = time.time()
            context = agent.retrieve_context(query)
            retrieval_time = (time.time() - start) * 1000
            
            # Time the generation
            start = time.time()
            response = agent.chat(query)
            generation_time = (time.time() - start) * 1000
            
            answer = response["response"]
            chunks = [context]  # Simplified
            
            # Evaluate metrics
            relevance = self.evaluate_retrieval(query, chunks)
            faithfulness = self.evaluate_faithfulness(answer, context)
            correctness = self.evaluate_correctness(answer, expected) if expected else None
            
            result = EvalResult(
                query=query,
                retrieved_chunks=chunks,
                generated_answer=answer,
                expected_answer=expected,
                retrieval_time_ms=retrieval_time,
                generation_time_ms=generation_time,
                total_time_ms=retrieval_time + generation_time,
                context_relevance_score=relevance,
                answer_faithfulness_score=faithfulness,
                answer_correctness_score=correctness,
                num_chunks_retrieved=response.get("num_sources", 0),
                avg_chunk_similarity=0.0  # Would need to track this
            )
            
            results.append(result)
            
            # Print result
            print(f"   ⏱️  Time: {result.total_time_ms:.0f}ms")
            print(f"   📊 Relevance: {relevance:.0%}")
            print(f"   ✅ Faithfulness: {faithfulness:.0%}")
            if correctness:
                print(f"   🎯 Correctness: {correctness:.0%}")
            
            # Reset agent conversation for next test
            agent.reset_conversation()
        
        self.results = results
        
        # Calculate summary statistics
        summary = self._calculate_summary(results)
        self._print_summary(summary)
        
        return summary
    
    def _calculate_summary(self, results: List[EvalResult]) -> Dict:
        """Calculate summary statistics."""
        n = len(results)
        
        avg_retrieval_time = sum(r.retrieval_time_ms for r in results) / n
        avg_generation_time = sum(r.generation_time_ms for r in results) / n
        avg_total_time = sum(r.total_time_ms for r in results) / n
        
        avg_relevance = sum(r.context_relevance_score for r in results) / n
        avg_faithfulness = sum(r.answer_faithfulness_score for r in results) / n
        
        correctness_results = [r for r in results if r.answer_correctness_score is not None]
        avg_correctness = sum(r.answer_correctness_score for r in correctness_results) / len(correctness_results) if correctness_results else None
        
        return {
            "num_test_cases": n,
            "avg_retrieval_time_ms": avg_retrieval_time,
            "avg_generation_time_ms": avg_generation_time,
            "avg_total_time_ms": avg_total_time,
            "avg_context_relevance": avg_relevance,
            "avg_answer_faithfulness": avg_faithfulness,
            "avg_answer_correctness": avg_correctness,
        }
    
    def _print_summary(self, summary: Dict):
        """Print a formatted summary."""
        print("\n" + "=" * 60)
        print("📊 EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Test cases run: {summary['num_test_cases']}")
        print()
        print("⏱️  LATENCY")
        print(f"   Avg retrieval time: {summary['avg_retrieval_time_ms']:.0f}ms")
        print(f"   Avg generation time: {summary['avg_generation_time_ms']:.0f}ms")
        print(f"   Avg total time: {summary['avg_total_time_ms']:.0f}ms")
        print()
        print("📈 QUALITY METRICS")
        print(f"   Context Relevance: {summary['avg_context_relevance']:.0%}")
        print(f"   Answer Faithfulness: {summary['avg_answer_faithfulness']:.0%}")
        if summary['avg_answer_correctness'] is not None:
            print(f"   Answer Correctness: {summary['avg_answer_correctness']:.0%}")
        print("=" * 60)
    
    def save_results(self, filepath: str = "eval_results.json"):
        """Save results to a JSON file."""
        data = {
            "results": [asdict(r) for r in self.results],
            "summary": self._calculate_summary(self.results)
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"💾 Results saved to {filepath}")


# Example test cases for codebase Q&A
EXAMPLE_TEST_CASES = [
    {
        "query": "How does the agent handle function calling?",
        "expected_answer": "The agent uses OpenAI's tool/function calling feature to determine which action to take based on user input."
    },
    {
        "query": "What tools are available to the agent?",
        "expected_answer": "The agent has tools for order lookup, refund processing, FAQ answering, product search, store info, and callback scheduling."
    },
    {
        "query": "How is conversation history managed?",
        "expected_answer": "Conversation history is stored in a list of message dictionaries and persisted to DynamoDB for the Lambda deployment."
    }
]


if __name__ == "__main__":
    evaluator = RAGEvaluator()
    
    # Test the evaluation functions
    print("Testing evaluation functions...")
    
    # Test relevance scoring
    score = evaluator.evaluate_retrieval(
        "How does authentication work?",
        ["def authenticate(user, password):\n    # Check credentials\n    return verify_password(user, password)"]
    )
    print(f"Retrieval relevance: {score:.0%}")
    
    # Test faithfulness scoring
    score = evaluator.evaluate_faithfulness(
        "The authentication uses JWT tokens",
        "def authenticate(): return check_password()"
    )
    print(f"Faithfulness (should be low): {score:.0%}")

