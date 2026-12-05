# -*- coding: utf-8 -*-
"""
مقارنة: اختيار السؤال اللي بعده بذكاء (أقصى معلومات) مقابل الترتيب الثابت.
المقياس: كام سؤال محتاجين نوصل لنفس تقدير الدرس اللي بيطلع من كل الأسئلة (فرق ≤ 10 نقاط).

التشغيل:  python src/eval_adaptive.py
"""
import csv, json, math, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = float(os.environ.get("TOL", "0.10"))
PRIOR_SD = 1.0

def sigmoid(x):
    if x < -35: return 1e-15
    if x > 35: return 1 - 1e-15
    return 1.0 / (1.0 + math.exp(-x))

def theta_map(pairs, d, sd=PRIOR_SD):
    th, p = 0.0, 1.0 / (sd * sd)
    for _ in range(60):
        g, h = p * th, p
        for qi, y in pairs:
            pr = sigmoid(th - d[qi]); g += pr - y; h += pr * (1 - pr)
        step = g / h; th -= step
        if abs(step) < 1e-9: break
    return th

def mastery(theta, mean_d):
    return sigmoid(theta - mean_d)

def main():
    qs = list(csv.DictReader(open(os.path.join(ROOT, "data", "questions.csv"), encoding="utf-8")))
    d = json.load(open(os.path.join(ROOT, "data", "model_params_pooled.json"), encoding="utf-8"))["items"]
    by_lesson = {}
    for q in qs:
        by_lesson.setdefault(q["lesson_id"], []).append(q["question_id"])
    mean_d = {l: sum(d[i] for i in its) / len(its) for l, its in by_lesson.items()}
    resp = list(csv.DictReader(open(os.path.join(ROOT, "data", "demo_responses.csv"), encoding="utf-8")))
    for r in resp: r["correct"] = int(r["correct"])
    students = sorted({r["student_id"] for r in resp})
    rnd = random.Random(7); sh = students[:]; rnd.shuffle(sh)
    test = set(sh[:max(1, int(round(len(students) * 0.2)))])

    fixed_k, adapt_k, fixed_ok, adapt_ok = [], [], 0, 0
    for s in sorted(test):
        mine = [r for r in resp if r["student_id"] == s]
        per_lesson = {}
        for r in mine:
            per_lesson.setdefault(r["lesson_id"], {})[r["question_id"]] = r["correct"]
        for l, answers in per_lesson.items():
            if len(answers) < 5: continue
            full = mastery(theta_map(list(answers.items()), d), mean_d[l])
            # ترتيب ثابت
            order = [q for q in by_lesson[l] if q in answers]
            seq, done = [], None
            for q in order:
                seq.append((q, answers[q]))
                if abs(mastery(theta_map(seq, d), mean_d[l]) - full) <= TOL:
                    done = len(seq); break
            fixed_k.append(done or len(order)); fixed_ok += 1 if done else 0
            # اختيار ذكي: السؤال اللي بيقرب من 0.5 أكتر
            remaining, seq2, done2 = list(order), [], None
            while remaining:
                th = theta_map(seq2, d) if seq2 else 0.0
                remaining.sort(key=lambda q: abs(sigmoid(th - d[q]) - 0.5))
                q = remaining.pop(0)
                seq2.append((q, answers[q]))
                if abs(mastery(theta_map(seq2, d), mean_d[l]) - full) <= TOL:
                    done2 = len(seq2); break
            adapt_k.append(done2 or len(order)); adapt_ok += 1 if done2 else 0

    res = {"tolerance_mastery_points": TOL * 100,
           "cases": len(fixed_k),
           "fixed_order": {"mean_questions": round(sum(fixed_k) / len(fixed_k), 2),
                           "reached_target_pct": round(100 * fixed_ok / len(fixed_k), 1)},
           "adaptive": {"mean_questions": round(sum(adapt_k) / len(adapt_k), 2),
                        "reached_target_pct": round(100 * adapt_ok / len(adapt_k), 1)}}
    json.dump(res, open(os.path.join(ROOT, "data", "metrics_adaptive.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
