from __future__ import annotations

import json
import requests
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Protocol, Tuple

from src.embeddings.chunker import ArticleChunk
from src.rag.retriever import TwoStageRetriever

if TYPE_CHECKING:
    from src.rag.student_profile import StudentProfile


# ── Output schema ─────────────────────────────────────────────────────────────

@dataclass
class RAGOutput:
    title: str
    summary: str
    new_vocab: List[Dict[str, str]]  # [{"word": "...", "definition": "..."}]
    difficulty_rating: float         # 1.0–5.0
    rationale: str
    coverage_ratio: float
    source_chunk_ids: List[str] = field(default_factory=list)


# ── Generator protocol ────────────────────────────────────────────────────────

class Generator(Protocol):
    """All generators must satisfy this interface."""
    def generate(
        self,
        query: str,
        context_chunks: List[ArticleChunk],
        new_words: List[str],
        vocab_level: str,
    ) -> RAGOutput: ...


# ── Ollama generator (LOCAL) ──────────────────────────────────────────────────

class OllamaGenerator:
    """
    Calls a locally running Ollama instance via its REST API.

    Setup:
        ollama serve          # start the server (separate terminal)
        ollama pull llama3.1  # download the model once

    SCHOOL: replace this class with LLaMAGenerator (stub at bottom of file)
    once the fine-tuned LoRA adapter is ready.
    """

    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.3,
        timeout: int = 120,
    ):
        self.model = model
        self.url = f"{base_url}/api/generate"
        self.temperature = temperature
        self.timeout = timeout

    def _build_prompt(
        self,
        query: str,
        context_chunks: List[ArticleChunk],
        new_words: List[str],
        vocab_level: str,
    ) -> str:
        passages = "\n\n".join(
            f"[Article: {c.title}]\n{c.text[:600]}" for c in context_chunks[:3]
        )
        new_word_list = ", ".join(new_words[:15]) if new_words else "none"

        return f"""You are a vocabulary-aware reading recommender for language learners.
Given a student's query and retrieved article passages, produce a structured JSON recommendation.

Student vocabulary level: {vocab_level}
Student query / interest: {query}
New words this student would encounter: {new_word_list}

Article passages:
{passages}

Respond ONLY with valid JSON in exactly this format (no extra text before or after):
{{
  "summary": "2-3 sentence summary of the article",
  "new_vocab": [
    {{"word": "example", "definition": "brief contextual definition"}}
  ],
  "difficulty_rating": 2.5,
  "rationale": "why this article is a good next read for this student"
}}"""

    def generate(
        self,
        query: str,
        context_chunks: List[ArticleChunk],
        new_words: List[str],
        vocab_level: str,
    ) -> RAGOutput:
        top = context_chunks[0]
        prompt = self._build_prompt(query, context_chunks, new_words, vocab_level)

        try:
            resp = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": self.temperature},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            raw_text = resp.json().get("response", "").strip()

            # Extract JSON block even if the model adds preamble text
            start = raw_text.find("{")
            end   = raw_text.rfind("}") + 1
            if start == -1 or end == 0:
                raise ValueError("No JSON object found in model response")
            parsed = json.loads(raw_text[start:end])

            return RAGOutput(
                title=top.title,
                summary=parsed.get("summary", ""),
                new_vocab=parsed.get("new_vocab", []),
                difficulty_rating=float(parsed.get("difficulty_rating", 3.0)),
                rationale=parsed.get("rationale", ""),
                coverage_ratio=top.coverage_ratio.get(vocab_level, 0.0),
                source_chunk_ids=[c.chunk_id for c in context_chunks],
            )

        except (requests.RequestException, json.JSONDecodeError, KeyError, ValueError) as e:
            print(f"[OllamaGenerator] Warning: fell back to template ({e})")
            return TemplateGenerator().generate(query, context_chunks, new_words, vocab_level)


# ── Template generator (no model required) ───────────────────────────────────

class TemplateGenerator:
    """
    Rule-based fallback — use this to test the pipeline before any model is set up.
    Produces valid, parseable output so retrieval and reranking can be verified
    independently of the generative component.
    """

    def generate(
        self,
        query: str,
        context_chunks: List[ArticleChunk],
        new_words: List[str],
        vocab_level: str,
    ) -> RAGOutput:
        top = context_chunks[0]
        summary = " ".join(top.text.split()[:80]) + "..."
        new_vocab = [
            {"word": w, "definition": "(definition pending model)"}
            for w in new_words[:10]
        ]
        ratio = top.coverage_ratio.get(vocab_level, 0.0)
        difficulty = round(1 + 4 * (1 - ratio), 1)
        return RAGOutput(
            title=top.title,
            summary=summary,
            new_vocab=new_vocab,
            difficulty_rating=max(1.0, min(5.0, difficulty)),
            rationale=(
                f"Matches your interest in '{query}'. "
                f"At {ratio:.0%} coverage it introduces {len(new_words)} learnable new words."
            ),
            coverage_ratio=ratio,
            source_chunk_ids=[c.chunk_id for c in context_chunks],
        )


# ── SCHOOL: LLaMA generator via llama-cpp-python ─────────────────────────────

class LLaMAGenerator:
    """
    Runs inference via llama-cpp-python with full GPU offload.

    Sets CUDA_VISIBLE_DEVICES="0" and verifies the GPU with torch before
    loading the model, matching the school GPU setup pattern.

    Setup:
        pip install llama-cpp-python torch
        # The GGUF weights are downloaded automatically from HuggingFace Hub.

    Usage (run_rag.py):
        python scripts/run_rag.py --query "..." --level intermediate \\
            --generator llama --device cuda
    """

    def __init__(
        self,
        repo_id: str = "bartowski/Llama-3.2-3B-Instruct-GGUF",
        filename: str = "Llama-3.2-3B-Instruct-IQ3_M.gguf",
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
    ):
        import os
        import torch
        import llama_cpp
        from llama_cpp import Llama

        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

        if torch.cuda.is_available():
            print(
                f"[LLaMAGenerator] GPU: "
                f"{torch.cuda.get_device_name(torch.cuda.current_device())}"
            )
        else:
            print("[LLaMAGenerator] Warning: CUDA not available — running on CPU")

        print(
            f"[LLaMAGenerator] GPU offload supported: "
            f"{llama_cpp.llama_supports_gpu_offload()}"
        )

        self.llm = Llama.from_pretrained(
            repo_id=repo_id,
            filename=filename,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            low_vram=False,
        )

    def _build_prompt(
        self,
        query: str,
        context_chunks: List[ArticleChunk],
        new_words: List[str],
        vocab_level: str,
    ) -> str:
        passages = "\n\n".join(
            f"[Article: {c.title}]\n{c.text[:600]}" for c in context_chunks[:3]
        )
        new_word_list = ", ".join(new_words[:15]) if new_words else "none"
        return f"""You are a vocabulary-aware reading recommender for language learners.
Given a student's query and retrieved article passages, produce a structured JSON recommendation.

Student vocabulary level: {vocab_level}
Student query / interest: {query}
New words this student would encounter: {new_word_list}

Article passages:
{passages}

Respond ONLY with valid JSON in exactly this format (no extra text before or after):
{{
  "summary": "2-3 sentence summary of the article",
  "new_vocab": [
    {{"word": "example", "definition": "brief contextual definition"}}
  ],
  "difficulty_rating": 2.5,
  "rationale": "why this article is a good next read for this student"
}}"""

    def generate(
        self,
        query: str,
        context_chunks: List[ArticleChunk],
        new_words: List[str],
        vocab_level: str,
    ) -> RAGOutput:
        top = context_chunks[0]
        prompt = self._build_prompt(query, context_chunks, new_words, vocab_level)

        resp = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}]
        )

        try:
            raw_text = resp["choices"][0]["message"]["content"].strip()
            start = raw_text.find("{")
            end   = raw_text.rfind("}") + 1
            if start == -1 or end == 0:
                raise ValueError("No JSON object found in model response")
            parsed = json.loads(raw_text[start:end])
            return RAGOutput(
                title=top.title,
                summary=parsed.get("summary", ""),
                new_vocab=parsed.get("new_vocab", []),
                difficulty_rating=float(parsed.get("difficulty_rating", 3.0)),
                rationale=parsed.get("rationale", ""),
                coverage_ratio=top.coverage_ratio.get(vocab_level, 0.0),
                source_chunk_ids=[c.chunk_id for c in context_chunks],
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            print(f"[LLaMAGenerator] Warning: fell back to template ({e})")
            return TemplateGenerator().generate(query, context_chunks, new_words, vocab_level)


# ── Pipeline orchestrator ─────────────────────────────────────────────────────

class RAGPipeline:
    def __init__(
        self,
        retriever: TwoStageRetriever,
        generator: Generator,
        coverage_window: Tuple[float, float] = (0.85, 0.97),
    ):
        self.retriever = retriever
        self.generator = generator
        self.coverage_window = coverage_window

    def recommend(
        self,
        query: str,
        vocab_level: str,
        top_k: int = 5,
        student_profile: Optional["StudentProfile"] = None,
        mark_as_read: bool = False,
    ) -> List[RAGOutput]:
        ranked = self.retriever.retrieve(
            query=query,
            vocab_level=vocab_level,
            coverage_window=self.coverage_window,
            student_profile=student_profile,
        )

        # De-duplicate: keep the highest-scoring chunk per article
        seen: Dict[str, Tuple[ArticleChunk, float]] = {}
        for chunk, score in ranked:
            if chunk.article_id not in seen or score > seen[chunk.article_id][1]:
                seen[chunk.article_id] = (chunk, score)

        outputs: List[RAGOutput] = []
        for chunk, _ in list(seen.values())[:top_k]:
            # Use profile-filtered new words if profile is available
            if student_profile is not None:
                new_words = student_profile.get_remaining_new_words(chunk)
            else:
                new_words = chunk.new_words.get(vocab_level, [])

            output = self.generator.generate(
                query=query,
                context_chunks=[chunk],
                new_words=new_words,
                vocab_level=vocab_level,
            )
            outputs.append(output)

            # Simulate vocab growth: add new words to student's known list
            if mark_as_read and student_profile is not None:
                student_profile.mark_as_read(chunk)

        return outputs
