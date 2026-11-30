"""Command-line interface: use Company Brain Lite without the browser.

Examples (run from the project folder)::

    python -m brainlite search sample_docs "How many vacation days?"
    python -m brainlite ask sample_docs "Who owns payments and when is launch?"
    python -m brainlite stats sample_docs
    python -m brainlite eval sample_docs eval/sample_questions.csv
    python -m brainlite search sample_docs "expenses" --csv results.csv

Every command takes the path of the folder to search as its first argument,
so the program does not have to be started inside that folder.
"""

import argparse
import sys
import textwrap

import pandas as pd

from brainlite.analytics import (files_by_type, overview_numbers,
                                 passages_per_file, top_terms)
from brainlite.brain import CompanyBrain
from brainlite.config import Settings
from brainlite.text_utils import shorten


WRAP_WIDTH = 88


def build_parser():
    """Create the argument parser with one sub-command per feature."""
    parser = argparse.ArgumentParser(
        prog="brainlite", description="Ask questions to a folder of "
        "PDF, TXT and Markdown files and get the exact source back.")
    parser.add_argument("--chunk-words", type=int, default=120,
                        help="passage length in words (default 120)")
    parser.add_argument("--no-cache", action="store_true",
                        help="re-read every file instead of using the cache")
    commands = parser.add_subparsers(dest="command", required=True)
    add_search_command(commands)
    add_ask_command(commands)
    folder_help = "folder with the documents"
    stats = commands.add_parser("stats", help="statistics about a folder")
    stats.add_argument("folder", help=folder_help)
    evaluation = commands.add_parser("eval", help="measure search quality")
    evaluation.add_argument("folder", help=folder_help)
    evaluation.add_argument("questions", help="CSV file with test questions")
    evaluation.add_argument("--sweep", action="store_true",
                            help="also compare several passage sizes")
    return parser


def add_search_command(commands):
    """Register the ``search`` sub-command."""
    search = commands.add_parser("search", help="find passages")
    search.add_argument("folder", help="folder with the documents")
    search.add_argument("query", help="question or keywords (use quotes)")
    search.add_argument("-k", "--top-k", type=int, default=5,
                        help="number of results (default 5)")
    search.add_argument("--csv", help="also save the results to this CSV")


def add_ask_command(commands):
    """Register the ``ask`` sub-command."""
    ask = commands.add_parser("ask", help="get a written, cited answer")
    ask.add_argument("folder", help="folder with the documents")
    ask.add_argument("question", help="your question (use quotes)")
    ask.add_argument("--ai", "--claude", action="store_true", dest="ai",
                     help="let an AI model research the question; the key "
                          "comes from --key or GEMINI_API_KEY, GROQ_API_KEY,"
                          " ANTHROPIC_API_KEY... (falls back to offline)")
    ask.add_argument("--key", help="API key (Gemini keys are free)")
    ask.add_argument("--model", help="override the provider's default model")
    ask.add_argument("--trace", action="store_true",
                     help="show every step the agent took")


def print_block(text, indent="    "):
    """Print text wrapped to the terminal width with an indent."""
    print(textwrap.fill(" ".join(text.split()), WRAP_WIDTH,
                        initial_indent=indent, subsequent_indent=indent))


def location(row):
    """Format the source of a result row, e.g. ``handbook.pdf  p. 3``."""
    if str(row["file_name"]).endswith(".pdf"):
        return f"{row['file_name']}  p. {row['page']}"
    section = f"  § {row['section']}" if row["section"] else ""
    return f"{row['file_name']}{section}"


def run_search(brain, arguments):
    """Print the best passages for a query and optionally save a CSV."""
    results = brain.search(arguments.query, arguments.top_k)
    if results.empty:
        print("No passage matches these words. Try other words.")
        return 1
    for _, row in results.iterrows():
        print(f"\n[{row['rank']}] {location(row)}   (score {row['score']})")
        print_block(shorten(row["text"], 420))
    if arguments.csv:
        results.to_csv(arguments.csv, index=False)
        print(f"\nSaved {len(results)} results to {arguments.csv}")
    return 0


def run_ask(brain, arguments):
    """Print the agent's answer, its sources and optionally its trace."""
    result = brain.ask(arguments.question, arguments.ai, arguments.key,
                       model=arguments.model)
    if arguments.trace:
        print("Agent trace:")
        for step in result.steps:
            print_block(f"{step.action:>8}: {step.detail}", "  ")
        print()
    print(f"Answer ({result.answer.method}, confidence "
          f"{result.answer.confidence}):")
    print_block(result.answer.text)
    if result.answer.citations:
        print("\nSources:")
        for citation in result.answer.citations:
            print(f"    [{citation.number}] {citation.label()}")
    return 0


def run_stats(brain, arguments):
    """Print headline numbers, file types, largest files and top words."""
    for name, value in overview_numbers(brain.passages, brain.report).items():
        print(f"{name:>15}: {value}")
    print_skipped(brain.report)
    with pd.option_context("display.width", 120):
        print("\n", files_by_type(brain.passages).to_string(index=False))
        print("\n", passages_per_file(brain.passages).to_string(index=False))
        print("\n", top_terms(brain.passages, 15).to_string(index=False))
    return 0


def run_eval(brain, arguments):
    """Print Recall@k and MRR, per-ranker results and an optional sweep."""
    per_question, summary = brain.evaluate(arguments.questions)
    missed = per_question[~(per_question["found_rank"] <= 3)]
    with pd.option_context("display.width", 140, "display.max_colwidth", 60):
        print(per_question.to_string(index=False))
        print("\nSummary:", {k: round(v, 3) for k, v in summary.items()})
        print(f"Questions not answered in the top 3: {len(missed)}")
        print("\nEach ranker alone vs. fused:")
        print(brain.compare_rankers(arguments.questions).round(3)
              .to_string(index=False))
        if arguments.sweep:
            print("\nPassage size experiment:")
            print(brain.sweep_chunk_sizes(arguments.questions).round(3)
                  .to_string(index=False))
    return 0


def print_skipped(report):
    """Tell the user which files could not be used, and why."""
    for name, reason in report.skipped.items():
        print(f"  skipped {name}: {reason}")


def main(argv=None):
    """Entry point: parse arguments, open the folder, run the command."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    arguments = build_parser().parse_args(argv)
    settings = Settings(chunk_words=arguments.chunk_words,
                        overlap_words=arguments.chunk_words // 4)
    try:
        brain = CompanyBrain.open(arguments.folder, settings,
                                  use_cache=not arguments.no_cache)
    except FileNotFoundError as error:
        print(f"Error: {error}")
        return 2
    commands = {"search": run_search, "ask": run_ask, "stats": run_stats,
                "eval": run_eval}
    return commands[arguments.command](brain, arguments)


if __name__ == "__main__":
    sys.exit(main())
