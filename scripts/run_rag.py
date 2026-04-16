"""
Query the RAG pipeline and display recommendations.

Usage
-----
Template generator (no model needed):
    python scripts/run_rag.py --query "space exploration and black holes" --level intermediate --generator template --no-cross-encoder

Ollama:
    python scripts/run_rag.py --query "history of ancient civilizations" --level beginner --ollama-model llama3.1:8b

Vocabulary growth simulation:
    python scripts/run_rag.py --query "space and physics" --level intermediate --simulate-growth --generator template --no-cross-encoder

School (GPU, fine-tuned model):
    python scripts/run_rag.py --query "..." --level intermediate --device cuda --generator llama
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.embedder import ArticleEmbedder
from src.embeddings.vector_store import FAISSVectorStore
from src.rag.pipeline import LLaMAGenerator, OllamaGenerator, RAGOutput, RAGPipeline, TemplateGenerator
from src.rag.reranker import VocabAwareReranker
from src.rag.retriever import TwoStageRetriever
from src.rag.student_profile import StudentProfile


def print_result(i: int, r: RAGOutput) -> None:
    print(f"\n[{i}] {r.title}")
    print(f"    Coverage  : {r.coverage_ratio:.1%}  |  Difficulty: {r.difficulty_rating}/5")
    print(f"    Summary   : {r.summary[:300]}")
    if r.new_vocab:
        print(f"    New words ({len(r.new_vocab)}):")
        for v in r.new_vocab[:6]:
            word = v.get("word", "")
            defn = v.get("definition", "")
            print(f"      * {word}: {defn}")
        if len(r.new_vocab) > 6:
            print(f"      ... and {len(r.new_vocab) - 6} more")
    print(f"    Rationale : {r.rationale[:250]}")
    print(f"    Chunks    : {', '.join(r.source_chunk_ids)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Query the vocabulary-aware RAG pipeline.")
    p.add_argument("--index-dir",  default="data/faiss_index")
    p.add_argument("--query",      required=True, help="Student topic of interest")
    p.add_argument("--level",      choices=["beginner", "intermediate", "advanced"],
                   default="intermediate")
    p.add_argument("--top-k",      type=int, default=3)
    p.add_argument("--top-broad",  type=int, default=50)
    p.add_argument("--device",     default="cpu")       # SCHOOL: "cuda"
    p.add_argument("--generator",  choices=["ollama", "template", "llama"], default="ollama")
    p.add_argument("--no-cross-encoder", action="store_true")
    p.add_argument("--simulate-growth",  action="store_true",
                   help="Mark top result as read and re-query to show vocab growth effect")
    p.add_argument("--ollama-model", default="llama3.1:8b")
    p.add_argument("--ollama-url",   default="http://localhost:11434")
    p.add_argument("--llama-repo",   default="bartowski/Llama-3.2-3B-Instruct-GGUF",
                   help="HuggingFace repo ID for the GGUF model")
    p.add_argument("--llama-filename", default="Llama-3.2-3B-Instruct-IQ3_M.gguf",
                   help="GGUF filename inside the repo")
    args = p.parse_args()

    # -- Load index ------------------------------------------------------------
    if not Path(args.index_dir).exists():
        sys.exit(
            f"[run_rag] Index not found at '{args.index_dir}'.\n"
            f"          Run: python scripts/build_index.py"
        )

    store     = FAISSVectorStore.load(args.index_dir)
    embedder  = ArticleEmbedder(device=args.device)
    reranker  = VocabAwareReranker(
        use_cross_encoder=not args.no_cross_encoder,
        device=args.device,
    )
    retriever = TwoStageRetriever(
        store, embedder, reranker,
        top_broad=args.top_broad,
        top_k=args.top_k,
    )

    # -- Generator ------------------------------------------------------------
    if args.generator == "ollama":
        generator = OllamaGenerator(model=args.ollama_model, base_url=args.ollama_url)
    elif args.generator == "llama":
        generator = LLaMAGenerator(
            repo_id=args.llama_repo,
            filename=args.llama_filename,
        )
    else:
        generator = TemplateGenerator()

    pipeline = RAGPipeline(retriever, generator)
    profile  = StudentProfile(base_level=args.level)

    # -- Initial query --------------------------------------------------------
    print(f"\nQuery    : {args.query}")
    print(f"Level    : {args.level}  |  {profile.summary()}")
    print(f"Generator: {args.generator}")
    print("=" * 60)

    results = pipeline.recommend(
        args.query, args.level,
        top_k=args.top_k,
        student_profile=profile,
    )

    if not results:
        print("\nNo articles found within the vocabulary coverage window.")
        return

    for i, r in enumerate(results, 1):
        print_result(i, r)

    # -- Vocabulary growth simulation -----------------------------------------
    if args.simulate_growth and results:
        top_chunk_id = results[0].source_chunk_ids[0]
        chunk_obj = next((c for c in store.chunks if c.chunk_id == top_chunk_id), None)

        if chunk_obj:
            newly_learned = profile.mark_as_read(chunk_obj)
            print(f"\n{'-'*60}")
            print(f"[VOCAB GROWTH] Student read: '{results[0].title}'")
            if newly_learned:
                print(f"  Newly learned : {', '.join(newly_learned)}")
            else:
                print("  No new words (all already known).")
            print(f"  {profile.summary()}")

            print(f"\n[RE-QUERY] Same query with updated vocabulary:")
            print("=" * 60)

            updated = pipeline.recommend(
                args.query, args.level,
                top_k=args.top_k,
                student_profile=profile,
            )
            if updated:
                for i, r in enumerate(updated, 1):
                    print_result(i, r)
            else:
                print("No results after vocabulary update.")


if __name__ == "__main__":
    main()
