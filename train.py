# -*- coding: utf-8 -*-
"""
بيدرّب موديل 1PL IRT (صعوبة لكل سؤال + قدرة لكل طالب) على إجابات محفوظة في CSV.
بايثون بس، مفيش أي مكتبة خارجية.

التشغيل:  python src/train.py
المخرجات: data/metrics.json  و  data/model_params.json  (وبيطبع ملخص مفهوم)
"""
import csv, json, math, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 7
TEST_FRACTION = 0.2
K_SHOT = 10          # عدد الإجابات اللي بنستخدمها لتقدير مستوى الطالب الجديد
ITERS, LR, L2 = 6000, 0.6, 0.3

def sigmoid(x):
    if x < -35: return 1e-15
    if x > 35: return 1 - 1e-15
    return 1.0 / (1.0 + math.exp(-x))

def auc(pairs):
    """pairs = [(score, label)] ، label 1 = صح"""
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))

def metrics(pairs):
    n = len(pairs)
    if not n:
        return {}
    ll = -sum(y * math.log(max(1e-12, p)) + (1 - y) * math.log(max(1e-12, 1 - p)) for p, y in pairs) / n
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    acc = sum(1 for p, y in pairs if (p >= 0.5) == (y == 1)) / n
    return {"n": n, "auc": round(auc([(p, y) for p, y in pairs]), 4),
            "accuracy": round(acc, 4), "log_loss": round(ll, 4), "brier": round(brier, 4)}

def main():
    with open(os.path.join(ROOT, "data", "questions.csv"), encoding="utf-8") as f:
        qs = list(csv.DictReader(f))
    items = [q["question_id"] for q in qs]
    lesson_of = {q["question_id"]: q["lesson_id"] for q in qs}
    with open(os.path.join(ROOT, "data", "demo_responses.csv"), encoding="utf-8") as f:
        resp = [r for r in csv.DictReader(f)]
    for r in resp:
        r["correct"] = int(r["correct"])
    students = sorted({r["student_id"] for r in resp})

    rnd = random.Random(SEED)
    shuffled = students[:]
    rnd.shuffle(shuffled)
    n_test = max(1, int(round(len(students) * TEST_FRACTION)))
    test_students = set(shuffled[:n_test])
    train_students = [s for s in students if s not in test_students]

    train = [r for r in resp if r["student_id"] in train_students]
    test = [r for r in resp if r["student_id"] in test_students]

    idx = {i: k for k, i in enumerate(items)}
    t_idx = {s: k for k, s in enumerate(train_students)}
    theta = [0.0] * len(train_students)
    # نبدأ صعوبة كل سؤال من معدل الإجابات الصح عليه في التدريب
    d = []
    for it in items:
        rs = [r["correct"] for r in train if r["question_id"] == it]
        rate = (sum(rs) + 1) / (len(rs) + 2)
        d.append(-math.log(rate / (1 - rate)))

    cnt_t = [0] * len(theta)
    cnt_d = [0] * len(d)
    for r in train:
        cnt_t[t_idx[r["student_id"]]] += 1
        cnt_d[idx[r["question_id"]]] += 1
    for _ in range(ITERS):
        g_t = [0.0] * len(theta)
        g_d = [0.0] * len(d)
        for r in train:
            i, s = idx[r["question_id"]], t_idx[r["student_id"]]
            err = sigmoid(theta[s] - d[i]) - r["correct"]
            g_t[s] += err
            g_d[i] -= err
        # نقسم على عدد الإجابات: المتوسط مش المجموع، عشان خطوة التعلم تبقى مستقرة
        for s in range(len(theta)):
            theta[s] -= LR * (g_t[s] / max(1, cnt_t[s]) + L2 * theta[s])
        for i in range(len(d)):
            d[i] -= LR * (g_d[i] / max(1, cnt_d[i]) + L2 * d[i])
        # تثبيت المقياس: متوسط الصعوبة = صفر
        m = sum(d) / len(d)
        for i in range(len(d)):
            d[i] -= m

    # ---------------- التقييم على طلاب محجوزين ----------------
    def theta_map(pairs):
        """تقدير MAP لمستوى طالب جديد من إجاباته، أولي N(0,1)"""
        th = 0.0
        for _ in range(60):
            g = th; h = 1.0
            for qi, y in pairs:
                p = sigmoid(th - d[idx[qi]])
                g += p - y
                h += p * (1 - p)
            step = g / h
            th -= step
            if abs(step) < 1e-8:
                break
        return th

    item_rate = {}
    for it in items:
        rs = [r["correct"] for r in train if r["question_id"] == it]
        item_rate[it] = (sum(rs) + 1) / (len(rs) + 2)
    base_rate = sum(r["correct"] for r in train) / len(train)

    out = {"cold": [], "kshot": [], "base_item": [], "base_global": []}
    for s in sorted(test_students):
        mine = [r for r in test if r["student_id"] == s]
        head, tail = mine[:K_SHOT], mine[K_SHOT:]
        if not tail:
            continue
        th = theta_map([(r["question_id"], r["correct"]) for r in head])
        for r in tail:
            y = r["correct"]
            out["cold"].append((sigmoid(0.0 - d[idx[r["question_id"]]]), y))
            out["kshot"].append((sigmoid(th - d[idx[r["question_id"]]]), y))
            out["base_item"].append((item_rate[r["question_id"]], y))
            out["base_global"].append((base_rate, y))

    # تقييم تاني: مستوى الدرس (ده اللي الصفحة بتستخدمه فعلًا)
    def theta_lesson(pairs, prior_mean, prior_sd):
        th, prec = prior_mean, 1.0 / (prior_sd ** 2)
        for _ in range(60):
            g = (th - prior_mean) * prec
            h = prec
            for qi, y in pairs:
                p = sigmoid(th - d[idx[qi]])
                g += p - y
                h += p * (1 - p)
            step = g / h
            th -= step
            if abs(step) < 1e-8:
                break
        return th

    lesson_pairs, lesson_base = [], []
    for s in sorted(test_students):
        mine = [r for r in test if r["student_id"] == s]
        th_global = theta_map([(r["question_id"], r["correct"]) for r in mine[:K_SHOT]])
        by_lesson = {}
        for r in mine:
            by_lesson.setdefault(lesson_of[r["question_id"]], []).append(r)
        for lid, rs in by_lesson.items():
            if len(rs) < 3:
                continue
            head, tail = rs[:2], rs[2:]
            th_l = theta_lesson([(r["question_id"], r["correct"]) for r in head], th_global, 0.7)
            for r in tail:
                y = r["correct"]
                lesson_pairs.append((sigmoid(th_l - d[idx[r["question_id"]]]), y))
                lesson_base.append((item_rate[r["question_id"]], y))

    res = {
        "data": {"students_total": len(students), "students_train": len(train_students),
                 "students_test": len(test_students), "responses": len(resp),
                 "responses_train": len(train), "responses_test": len(test), "items": len(items),
                 "k_shot": K_SHOT},
        "model_after_k_answers": metrics(out["kshot"]),
        "model_cold_start": metrics(out["cold"]),
        "baseline_item_difficulty_only": metrics(out["base_item"]),
        "baseline_global_rate": metrics(out["base_global"]),
        "model_lesson_level": metrics(lesson_pairs),
        "baseline_item_difficulty_only_lesson_level": metrics(lesson_base),
    }
    # فحص داخلي: هل الصعوبة المقدّرة قريبة من الحقيقة في بيانات المحاكاة؟
    try:
        truth = json.load(open(os.path.join(ROOT, "data", "sim_params.json"), encoding="utf-8"))
        tv = [truth["item_difficulty"][i] for i in items]
        mv = d
        mt, mm = sum(tv) / len(tv), sum(mv) / len(mv)
        num = sum((a - mt) * (b - mm) for a, b in zip(tv, mv))
        den = math.sqrt(sum((a - mt) ** 2 for a in tv) * sum((b - mm) ** 2 for b in mv))
        res["sanity_sim_only"] = {"difficulty_corr_with_simulated_truth": round(num / den, 3)}
    except FileNotFoundError:
        pass
    res["data"]["is_simulated"] = True
    res["data"]["note"] = "البيانات محاكاة. الأرقام دي مش دليل على دقة مع طلاب حقيقيين."

    json.dump(res, open(os.path.join(ROOT, "data", "metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump({"items": {i: round(d[k], 4) for k, i in enumerate(items)},
               "students_theta": {s: round(theta[k], 4) for k, s in enumerate(train_students)},
               "prior_sd": 1.0},
              open(os.path.join(ROOT, "data", "model_params.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("=== ملخص التدريب ===")
    for k in ["model_after_k_answers", "model_cold_start", "baseline_item_difficulty_only", "baseline_global_rate"]:
        m = res[k]
        print("%-32s AUC %-7s acc %-7s logloss %-7s n=%s" % (k, m["auc"], m["accuracy"], m["log_loss"], m["n"]))
    if "sanity_sim_only" in res:
        print("corr(difficulty est vs simulated truth):", res["sanity_sim_only"]["difficulty_corr_with_simulated_truth"])

if __name__ == "__main__":
    main()
