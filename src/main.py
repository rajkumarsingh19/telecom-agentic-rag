"""Command-line entry point for ingestion and agent queries."""
import argparse
from src.agent import Agent
from src.ingest import ingest
from src.retriever import DocumentRetriever

def main():
    parser = argparse.ArgumentParser(description="Telecom Agentic RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("ingest", help="Build the local vector store")
    query_parser = subparsers.add_parser("query", help="Ask the agent a question")
    query_parser.add_argument("question", nargs="+", help="Question in natural language")
    search_parser = subparsers.add_parser("search", help="Run retrieval without the LLM")
    search_parser.add_argument("question", nargs="+")
    args = parser.parse_args()

    if args.command == "ingest":
        ingest()
    elif args.command == "query":
        print("\n" + Agent().run(" ".join(args.question)))
    elif args.command == "search":
        for hit in DocumentRetriever().search(" ".join(args.question)):
            print(f"\n[{hit['source']}] distance={hit['distance']:.4f}\n{hit['text']}")

if __name__ == "__main__":
    main()
