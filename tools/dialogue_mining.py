"""
Mine historical support conversations and export reusable FAQ candidates.

Usage:
    python tools/dialogue_mining.py
    python tools/dialogue_mining.py --top 20
    python tools/dialogue_mining.py --export faq.csv
    python tools/dialogue_mining.py --knowledge knowledge/faq/mined_faq.md
"""

import argparse
import csv
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from context.database import db


def get_db_connection():
    return db.connect()


def analyze_questions(limit=50):
    """Return high-frequency user questions."""
    conn = get_db_connection()
    cursor = conn.cursor()

    db.execute(
        cursor,
        """
        SELECT content, COUNT(*) as count
        FROM messages
        WHERE role = 'user'
        GROUP BY content
        ORDER BY count DESC
        LIMIT ?
        """,
        (limit,),
    )

    questions = cursor.fetchall()
    conn.close()
    return questions


def analyze_qa_pairs(limit=100):
    """Return grouped question-answer pairs from recent sessions."""
    conn = get_db_connection()
    cursor = conn.cursor()

    db.execute(
        cursor,
        """
        SELECT session_id FROM sessions
        ORDER BY last_active DESC
        LIMIT ?
        """,
        (limit,),
    )

    sessions = cursor.fetchall()
    qa_pairs = []
    for (session_id,) in sessions:
        db.execute(
            cursor,
            """
            SELECT role, content FROM messages
            WHERE session_id = ? AND role IN ('user', 'assistant')
            ORDER BY timestamp ASC
            """,
            (session_id,),
        )
        messages = cursor.fetchall()

        for i in range(len(messages) - 1):
            if messages[i][0] == "user" and messages[i + 1][0] == "assistant":
                qa_pairs.append(
                    {
                        "question": messages[i][1],
                        "answer": messages[i + 1][1],
                        "session_id": session_id,
                    }
                )

    conn.close()

    question_answers = {}
    for pair in qa_pairs:
        key = pair["question"].strip().lower()
        if key not in question_answers:
            question_answers[key] = {
                "original": pair["question"],
                "answers": [],
                "count": 0,
            }
        question_answers[key]["answers"].append(pair["answer"])
        question_answers[key]["count"] += 1

    return sorted(question_answers.items(), key=lambda item: item[1]["count"], reverse=True)


def extract_best_answers(qa_pairs, top_n=30):
    results = []
    for _, data in qa_pairs[:top_n]:
        best_answer = max(data["answers"], key=len)
        if len(best_answer) > 500:
            best_answer = best_answer[:500] + "..."

        results.append(
            {
                "question": data["original"],
                "best_answer": best_answer,
                "frequency": data["count"],
                "answer_count": len(data["answers"]),
            }
        )
    return results


def export_to_csv(results, filename):
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "best_answer", "frequency", "answer_variants"])
        for item in results:
            writer.writerow(
                [
                    item["question"],
                    item["best_answer"],
                    item["frequency"],
                    item["answer_count"],
                ]
            )
    print(f"exported: {filename}")


def export_to_knowledge(results, filename):
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# FAQ mined from historical conversations\n\n")
        f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Count: {len(results)}\n\n")

        for i, item in enumerate(results, 1):
            f.write(f"## Q{i}: {item['question']}\n")
            f.write(f"Frequency: {item['frequency']}\n\n")
            f.write(f"A: {item['best_answer']}\n\n")
            f.write("---\n\n")
    print(f"exported: {filename}")


def print_summary(questions, qa_pairs):
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM sessions")
    total_sessions = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM messages")
    total_messages = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM messages WHERE role = 'user'")
    user_messages = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM messages WHERE role = 'assistant'")
    assistant_messages = cursor.fetchone()[0]
    conn.close()

    print("\nConversation Mining Report")
    print("=" * 60)
    print(f"Total sessions: {total_sessions}")
    print(f"Total messages: {total_messages}")
    print(f"User messages: {user_messages}")
    print(f"Assistant messages: {assistant_messages}")

    print("\nTop questions")
    for i, (question, count) in enumerate(questions[:10], 1):
        short = question[:50] + "..." if len(question) > 50 else question
        print(f"{i}. [{count}] {short}")

    print(f"\nUnique questions: {len(qa_pairs)}")
    repeated = [(q, data) for q, data in qa_pairs if data["count"] > 1]
    print(f"Repeated questions: {len(repeated)}")


def main():
    parser = argparse.ArgumentParser(description="Mine historical support conversations")
    parser.add_argument("--top", type=int, default=30, help="Show/export top N questions")
    parser.add_argument("--export", type=str, help="Export FAQ candidates to CSV")
    parser.add_argument("--knowledge", type=str, help="Export FAQ candidates to a knowledge file")
    parser.add_argument("--quiet", action="store_true", help="Suppress summary output")
    args = parser.parse_args()

    questions = analyze_questions(limit=args.top)
    qa_pairs = analyze_qa_pairs(limit=200)
    results = extract_best_answers(qa_pairs, top_n=args.top)

    if not args.quiet:
        print_summary(questions, qa_pairs)

    if args.export:
        export_to_csv(results, args.export)
    if args.knowledge:
        export_to_knowledge(results, args.knowledge)
    if not args.export and not args.knowledge:
        default_file = f"dialogue_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        export_to_csv(results, default_file)

    return results


if __name__ == "__main__":
    main()
