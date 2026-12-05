# -*- coding: utf-8 -*-
"""
بيحوّل نتيجة التدريب لملفات JSON بتقراها الصفحة في المتصفح (مفيش سيرفر).
التشغيل:  python src/export_model.py
المخرجات: docs/model.json  و  docs/questions.json
"""
import csv, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    with open(os.path.join(ROOT, "data", "questions.csv"), encoding="utf-8") as f:
        qs = list(csv.DictReader(f))
    params = json.load(open(os.path.join(ROOT, "data", "model_params_pooled.json"), encoding="utf-8"))
    metrics = json.load(open(os.path.join(ROOT, "data", "metrics_pooled.json"), encoding="utf-8"))
    items = params["items"]
    default_d = round(sum(items.values()) / len(items), 4)

    lessons = {}
    for q in qs:
        l = lessons.setdefault(q["lesson_id"], {"lesson_id": q["lesson_id"],
                                                "lesson_name": q["lesson_name"], "items": []})
        l["items"].append(q["question_id"])
    for l in lessons.values():
        l["mean_difficulty"] = round(sum(items.get(i, default_d) for i in l["items"]) / len(l["items"]), 4)

    model = {"version": 1, "type": "1pl_irt",
             "prior": params.get("prior", {"sd_theta": 1.0, "sd_gamma": 6.0}),
             "default_difficulty": default_d,
             "items": items,
             "lessons": lessons,
             "trained_on": "simulated responses (see data/README.md) - not real students",
             "metrics": metrics}
    json.dump(model, open(os.path.join(ROOT, "docs", "model.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump({"lessons": list(lessons.values()), "questions": qs},
              open(os.path.join(ROOT, "docs", "questions.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("docs/model.json:", len(items), "items |", len(lessons), "lessons | default_d", default_d)
    print("docs/questions.json:", len(qs), "questions")

if __name__ == "__main__":
    main()
