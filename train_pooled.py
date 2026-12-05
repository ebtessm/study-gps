# -*- coding: utf-8 -*-
"""
موديل التجميع الجزئي (partial pooling): قدرة للطالب + إزاحة لكل (طالب، درس)
بتتسحب ناحية متوسط الطالب. ده اللي بيسمح بتقدير مستوى درس من شوية إجابات قليلة
من غير ما نصدّق كل إجابة على حدة.

p(صح) = sigmoid(θ_الطالب + γ_(الطالب,الدرس) − d_السؤال)

التقييم مطابق للمنتج: الطالب بيجاوب أسئلة الدرس، والتقييم leave-one-out داخل الدرس
(نقدّر من باقي إجاباته ونتنبأ بالإجابة المحجوزة)، والتقسيم مجمّع بالطالب.

التشغيل:  python src/train_pooled.py
"""
import csv, json, math, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED, TEST_FRACTION = 7, 0.2
ITERS, LR = 6000, 0.6
L2_THETA, L2_GAMMA, L2_D = 0.3, 0.25, 0.3

def sigmoid(x):
    if x < -35: return 1e-15
    if x > 35: return 1 - 1e-15
    return 1.0 / (1.0 + math.exp(-x))

def auc(pairs):
    pos = [s for s, y in pairs if y == 1]; neg = [s for s, y in pairs if y == 0]
    if not pos or not neg: return None
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else (0.5 if p == n else 0.0)
    return w / (len(pos) * len(neg))

def metrics(pairs):
    n = len(pairs)
    if not n: return {}
    ll = -sum(y * math.log(max(1e-12, p)) + (1 - y) * math.log(max(1e-12, 1 - p)) for p, y in pairs) / n
    return {"n": n, "auc": round(auc([(p, y) for p, y in pairs]), 4),
            "accuracy": round(sum(1 for p, y in pairs if (p >= .5) == (y == 1)) / n, 4),
            "log_loss": round(ll, 4),
            "brier": round(sum((p - y) ** 2 for p, y in pairs) / n, 4)}

def fit(resp, items, students, lessons):
    idx = {q: k for k, q in enumerate(items)}
    sidx = {s: k for k, s in enumerate(students)}
    lidx = {l: k for k, l in enumerate(lessons)}
    theta = [0.0] * len(students)
    gamma = {}
    d = []
    for q in items:
        rs = [r["correct"] for r in resp if r["question_id"] == q]
        rate = (sum(rs) + 1) / (len(rs) + 2)
        d.append(-math.log(rate / (1 - rate)))
    cnt_t = [0] * len(theta); cnt_g = {}; cnt_d = [0] * len(d)
    for r in resp:
        s = sidx[r["student_id"]]; l = lidx[r["lesson_id"]]; i = idx[r["question_id"]]
        cnt_t[s] += 1; cnt_g[(s, l)] = cnt_g.get((s, l), 0) + 1; cnt_d[i] += 1
        gamma.setdefault((s, l), 0.0)
    for _ in range(ITERS):
        gt = [0.0] * len(theta); gd = [0.0] * len(d); gg = {}
        for r in resp:
            s = sidx[r["student_id"]]; l = lidx[r["lesson_id"]]; i = idx[r["question_id"]]
            err = sigmoid(theta[s] + gamma[(s, l)] - d[i]) - r["correct"]
            gt[s] += err; gg[(s, l)] = gg.get((s, l), 0.0) + err; gd[i] -= err
        for s in range(len(theta)):
            theta[s] -= LR * (gt[s] / max(1, cnt_t[s]) + L2_THETA * theta[s])
        for k in gamma:
            gamma[k] -= LR * (gg.get(k, 0.0) / max(1, cnt_g[k]) + L2_GAMMA * gamma[k])
        for i in range(len(d)):
            d[i] -= LR * (gd[i] / max(1, cnt_d[i]) + L2_D * d[i])
        m = sum(d) / len(d)
        for i in range(len(d)):
            d[i] -= m
        mt = sum(theta) / len(theta)
        for s in range(len(theta)):
            theta[s] -= mt
    return theta, gamma, d, sidx, lidx, idx

def estimate(pairs, d, idx, prior_sd_theta=1.0, prior_sd_gamma=2.0):
    """تقدير تسلسلي: θ من كل الإجابات، وبعده γ من إجابات الدرس.
    التسلسل بيحل مشكلة إن θ و γ بيتحركوا مع بعض (نفس الإشارة) فالمعادلة تبقى غير قابلة للحل."""
    th, pth = 0.0, 1.0 / prior_sd_theta ** 2
    for _ in range(60):
        g, h = pth * th, pth
        for qi, y in pairs:
            p = sigmoid(th - d[idx[qi]]); g += p - y; h += p * (1 - p)
        step = g / h; th -= step
        if abs(step) < 1e-9: break
    return th

def estimate_gamma(lesson_pairs, theta, d, idx, prior_sd_gamma=2.0):
    gm, pg = 0.0, 1.0 / prior_sd_gamma ** 2
    for _ in range(60):
        g, h = pg * gm, pg
        for qi, y in lesson_pairs:
            p = sigmoid(theta + gm - d[idx[qi]]); g += p - y; h += p * (1 - p)
        step = g / h; gm -= step
        if abs(step) < 1e-9: break
    return gm

def main():
    qs = list(csv.DictReader(open(os.path.join(ROOT, "data", "questions.csv"), encoding="utf-8")))
    items = [q["question_id"] for q in qs]
    lesson_of = {q["question_id"]: q["lesson_id"] for q in qs}
    lessons = sorted({q["lesson_id"] for q in qs})
    resp = list(csv.DictReader(open(os.path.join(ROOT, "data", "demo_responses.csv"), encoding="utf-8")))
    for r in resp: r["correct"] = int(r["correct"])
    students = sorted({r["student_id"] for r in resp})
    rnd = random.Random(SEED); sh = students[:]; rnd.shuffle(sh)
    n_test = max(1, int(round(len(students) * TEST_FRACTION)))
    test = set(sh[:n_test]); train = [s for s in students if s not in test]
    tr = [r for r in resp if r["student_id"] in train]
    theta, gamma, d, sidx, lidx, idx = fit(tr, items, train, lessons)

    # ---- تقييم leave-one-out داخل الدرس على طلاب محجوزين ----
    pooled, cold, itemrate = [], [], []
    for s in sorted(test):
        mine = [r for r in resp if r["student_id"] == s]
        by_lesson = {}
        for r in mine: by_lesson.setdefault(r["lesson_id"], []).append(r)
        for lid, rs in by_lesson.items():
            if len(rs) < 3: continue
            for j, r in enumerate(rs):
                others = [(x["question_id"], x["correct"]) for k, x in enumerate(rs) if k != j]
                all_others = [(x["question_id"], x["correct"]) for x in mine if x is not r]
                th = estimate(all_others, d, idx)
                gm = estimate_gamma(others, th, d, idx)
                p_pooled = sigmoid(th + gm - d[idx[r["question_id"]]])
                p_cold = sigmoid(0.0 - d[idx[r["question_id"]]])
                rs_tr = [x["correct"] for x in tr if x["question_id"] == r["question_id"]]
                p_rate = (sum(rs_tr) + 1) / (len(rs_tr) + 2)
                pooled.append((p_pooled, r["correct"])); cold.append((p_cold, r["correct"]))
                itemrate.append((p_rate, r["correct"]))

    # ---- معايرة: بنظبط a,b بحيث "المستوى" يساوي احتمال الإجابة الصح فعلًا ----
    lesson_mean = {}
    for l in lessons:
        ds = [d[idx[q]] for q in items if lesson_of[q] == l]
        lesson_mean[l] = sum(ds) / len(ds)
    calib = []
    for s_ in train:
        mine = [r for r in tr if r["student_id"] == s_]
        by_l = {}
        for r in mine: by_l.setdefault(r["lesson_id"], []).append(r)
        for l, rs in by_l.items():
            if len(rs) < 3: continue
            th = estimate([(x["question_id"], x["correct"]) for x in mine], d, idx)
            gm = estimate_gamma([(x["question_id"], x["correct"]) for x in rs], th, d, idx)
            z = th + gm - lesson_mean[l]
            calib.append((z, sum(x["correct"] for x in rs) / len(rs)))
    a, b = 1.0, 0.0
    for _ in range(3000):
        ga = gb = 0.0
        for z, y in calib:
            e = sigmoid(a * z + b) - y
            ga += e * z; gb += e
        a -= 0.05 * ga / len(calib); b -= 0.05 * gb / len(calib)
    calib_info = {"a": round(a, 3), "b": round(b, 3), "n": len(calib)}

    res = {"data": {"students_total": len(students), "students_train": len(train),
                    "students_test": len(test), "responses": len(resp), "items": len(items),
                    "items_per_lesson": len(items) // len(lessons), "is_simulated": True,
                    "evaluation": "leave-one-out within lesson, split grouped by student"},
           "model_partial_pooling": metrics(pooled),
           "baseline_item_difficulty_only": metrics(cold),
           "baseline_item_rate": metrics(itemrate),
           "calibration": calib_info}
    try:
        truth = json.load(open(os.path.join(ROOT, "data", "sim_params.json"), encoding="utf-8"))
        tv = [truth["item_difficulty"][i] for i in items]
        mt, mm = sum(tv) / len(tv), sum(d) / len(d)
        num = sum((a - mt) * (b - mm) for a, b in zip(tv, d))
        den = math.sqrt(sum((a - mt) ** 2 for a in tv) * sum((b - mm) ** 2 for b in d))
        res["sanity_sim_only"] = {"difficulty_corr_with_simulated_truth": round(num / den, 3)}
    except FileNotFoundError:
        pass
    json.dump(res, open(os.path.join(ROOT, "data", "metrics_pooled.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump({"items": {i: round(d[k], 4) for k, i in enumerate(items)},
               "prior": {"sd_theta": 1.0, "sd_gamma": 2.0, "calib_a": calib_info["a"], "calib_b": calib_info["b"]}},
              open(os.path.join(ROOT, "data", "model_params_pooled.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("=== partial pooling ===")
    for k in ["model_partial_pooling", "baseline_item_difficulty_only", "baseline_item_rate"]:
        m = res[k]; print("%-30s AUC %-7s acc %-7s logloss %-7s n=%s" % (k, m["auc"], m["accuracy"], m["log_loss"], m["n"]))
    print("calibration:", calib_info)
    print("corr(d vs truth):", res.get("sanity_sim_only", {}).get("difficulty_corr_with_simulated_truth"))

if __name__ == "__main__":
    main()
