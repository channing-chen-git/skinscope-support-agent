"""
对话挖掘工具 - 从历史对话中提取高频问答对

用法：
    python tools/dialogue_mining.py                    # 分析所有对话
    python tools/dialogue_mining.py --top 20           # 显示 Top 20
    python tools/dialogue_mining.py --export faq.csv   # 导出为 CSV
"""

import sys
import os
import csv
import sqlite3
import argparse
from collections import Counter
from datetime import datetime

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import config


def get_db_connection():
    """获取数据库连接"""
    return sqlite3.connect(config.database.db_path)


def analyze_questions(limit=50):
    """分析高频问题"""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 获取所有用户问题
    cursor.execute("""
        SELECT content, COUNT(*) as count
        FROM messages
        WHERE role = 'user'
        GROUP BY content
        ORDER BY count DESC
        LIMIT ?
    """, (limit,))

    questions = cursor.fetchall()
    conn.close()

    return questions


def analyze_qa_pairs(limit=100):
    """分析问答对"""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 获取会话列表
    cursor.execute("""
        SELECT session_id FROM sessions
        ORDER BY last_active DESC
        LIMIT ?
    """, (limit,))

    sessions = cursor.fetchall()

    qa_pairs = []
    for (session_id,) in sessions:
        # 获取会话中的问答对
        cursor.execute("""
            SELECT role, content FROM messages
            WHERE session_id = ? AND role IN ('user', 'assistant')
            ORDER BY timestamp ASC
        """, (session_id,))

        messages = cursor.fetchall()

        # 配对用户问题和客服回答
        for i in range(len(messages) - 1):
            if messages[i][0] == 'user' and messages[i + 1][0] == 'assistant':
                qa_pairs.append({
                    'question': messages[i][1],
                    'answer': messages[i + 1][1],
                    'session_id': session_id,
                })

    conn.close()

    # 统计相同问题的不同回答
    question_answers = {}
    for pair in qa_pairs:
        q = pair['question'].strip().lower()
        if q not in question_answers:
            question_answers[q] = {
                'original': pair['question'],
                'answers': [],
                'count': 0,
            }
        question_answers[q]['answers'].append(pair['answer'])
        question_answers[q]['count'] += 1

    # 按出现次数排序
    sorted_qa = sorted(
        question_answers.items(),
        key=lambda x: x[1]['count'],
        reverse=True
    )

    return sorted_qa


def extract_best_answers(qa_pairs, top_n=30):
    """提取最佳问答对（用于知识库）"""
    results = []

    for question, data in qa_pairs[:top_n]:
        # 选择最长的回答作为最佳回答（通常更详细）
        best_answer = max(data['answers'], key=len)

        # 截取前 500 字符
        if len(best_answer) > 500:
            best_answer = best_answer[:500] + "..."

        results.append({
            'question': data['original'],
            'best_answer': best_answer,
            'frequency': data['count'],
            'answer_count': len(data['answers']),
        })

    return results


def export_to_csv(results, filename):
    """导出为 CSV"""
    with open(filename, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['问题', '最佳回答', '出现次数', '回答变体数'])

        for item in results:
            writer.writerow([
                item['question'],
                item['best_answer'],
                item['frequency'],
                item['answer_count'],
            ])

    print(f"已导出到: {filename}")


def export_to_knowledge(results, filename):
    """导出为知识库格式"""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("# 从历史对话中提取的 FAQ\n\n")
        f.write(f"# 提取时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# 提取数量: {len(results)} 条\n\n")

        for i, item in enumerate(results, 1):
            f.write(f"## Q{i}: {item['question']}\n")
            f.write(f"出现次数: {item['frequency']}\n\n")
            f.write(f"A: {item['best_answer']}\n\n")
            f.write("---\n\n")

    print(f"已导出到: {filename}")


def print_summary(questions, qa_pairs):
    """打印分析摘要"""
    print("\n" + "=" * 60)
    print("对话挖掘分析报告")
    print("=" * 60)

    # 基本统计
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

    print(f"\n【基本统计】")
    print(f"  总会话数: {total_sessions}")
    print(f"  总消息数: {total_messages}")
    print(f"  用户消息: {user_messages}")
    print(f"  客服回复: {assistant_messages}")

    # 高频问题
    print(f"\n【高频问题 Top 10】")
    for i, (question, count) in enumerate(questions[:10], 1):
        q_short = question[:50] + "..." if len(question) > 50 else question
        print(f"  {i}. [{count}次] {q_short}")

    # 问答对统计
    print(f"\n【问答对分析】")
    print(f"  唯一问题数: {len(qa_pairs)}")

    # 重复问题
    repeated = [(q, d) for q, d in qa_pairs if d['count'] > 1]
    print(f"  重复问题数: {len(repeated)}")

    if repeated:
        print(f"\n【需要整理的问题】(出现 2 次以上)")
        for i, (question, data) in enumerate(repeated[:10], 1):
            q_short = question[:40] + "..." if len(question) > 40 else question
            print(f"  {i}. [{data['count']}次] {q_short}")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description='对话挖掘工具')
    parser.add_argument('--top', type=int, default=30, help='显示 Top N 问题')
    parser.add_argument('--export', type=str, help='导出 CSV 文件名')
    parser.add_argument('--knowledge', type=str, help='导出知识库格式文件名')
    parser.add_argument('--quiet', action='store_true', help='静默模式')

    args = parser.parse_args()

    # 分析
    questions = analyze_questions(limit=args.top)
    qa_pairs = analyze_qa_pairs(limit=200)

    # 打印摘要
    if not args.quiet:
        print_summary(questions, qa_pairs)

    # 提取最佳问答对
    results = extract_best_answers(qa_pairs, top_n=args.top)

    # 导出
    if args.export:
        export_to_csv(results, args.export)

    if args.knowledge:
        export_to_knowledge(results, args.knowledge)

    # 默认导出
    if not args.export and not args.knowledge:
        default_file = f"dialogue_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        export_to_csv(results, default_file)

    return results


if __name__ == "__main__":
    main()
