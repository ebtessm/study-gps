# -*- coding: utf-8 -*-
"""
بيولّد بيانات إجابات محاكاة (مش طلاب حقيقيين!) عشان المشروع يشتغل من أول مرة.
البيانات دي مكتوب عليها "محاكاة" في README، وأي رقم دقة عليها مش دليل على أداء
الموديل مع طلاب حقيقيين. البيانات الحقيقية بتيجي من docs/collect.html.

التشغيل:  python src/simulate_students.py
المخرجات: data/demo_responses.csv  و  data/sim_params.json
"""
import csv, json, math, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261206
N_STUDENTS = 40
K_MIN, K_MAX = 0.6, 1.0      # نسبة الأسئلة اللي كل طالب بيجاوبها
SLIP, GUESS = 0.06, 0.10     # نسبة الغلط رغم المعرفة، والتخمين رغم عدم المعرفة

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def main():
    rnd = random.Random(SEED)
    with open(os.path.join(ROOT, "data", "questions.csv"), encoding="utf-8") as f:
        qs = list(csv.DictReader(f))
    lessons = sorted({q["lesson_id"] for q in qs})
    # صعوبة كل سؤال: من -1.5 (سهل) لـ +1.5 (صعب)
    diff = {q["question_id"]: round(rnd.uniform(-1.5, 1.5), 3) for q in qs}
    rows, truth = [], {"students": {}, "item_difficulty": diff}
    for s in range(1, N_STUDENTS + 1):
        sid = "s%02d" % s
        theta = rnd.gauss(0, 1.0)
        off = {l: rnd.gauss(0, 0.5) for l in lessons}
        truth["students"][sid] = {"theta": round(theta, 3),
                                  "lesson_offset": {k: round(v, 3) for k, v in off.items()}}
        for q in qs:
            if rnd.random() > rnd.uniform(K_MIN, K_MAX):
                continue
            p = sigmoid(theta + off[q["lesson_id"]] - diff[q["question_id"]])
            p = p * (1 - SLIP) + (1 - p) * GUESS
            correct = 1 if rnd.random() < p else 0
            secs = max(5, int(rnd.gauss(45, 18)))
            rows.append([sid, q["lesson_id"], q["question_id"], correct, secs])
    with open(os.path.join(ROOT, "data", "demo_responses.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["student_id", "lesson_id", "question_id", "correct", "seconds"])
        w.writerows(rows)
    with open(os.path.join(ROOT, "data", "sim_params.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f, ensure_ascii=False, indent=1)
    print("students:", N_STUDENTS, "| responses:", len(rows),
          "| avg per student:", round(len(rows) / N_STUDENTS, 1))

if __name__ == "__main__":
    main()
