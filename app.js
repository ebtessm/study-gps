/* بوصلة المذاكرة — كل الحسابات بتحصل في المتصفح، مفيش سيرفر ومفيش بيانات بتطلع من جهازك. */
(function () {
  "use strict";
  var state = { model: null, questions: null, answers: {}, lessons: [] };

  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
  function $(id) { return document.getElementById(id); }

  function thetaMAP(pairs, priorMean, priorSd) {
    var th = priorMean || 0, prec = 1 / Math.pow(priorSd || 1, 2);
    for (var it = 0; it < 40; it++) {
      var g = (th - (priorMean || 0)) * prec, h = prec;
      for (var i = 0; i < pairs.length; i++) {
        var p = sigmoid(th - pairs[i].d);
        g += p - pairs[i].y; h += p * (1 - p);
      }
      var step = g / h;
      th -= step;
      if (Math.abs(step) < 1e-9) break;
    }
    return th;
  }

  /* تقدير تسلسلي: قدرة الطالب θ من كل إجاباته، وبعدين إزاحة الدرس γ من إجابات الدرس.
     الاتنين بيتسحبوا ناحية الصفر (prior)، وده اللي بيمنع التطرف مع إجابات قليلة. */
  function thetaOf(pairs, sdT) {
    var pT = 1 / (sdT * sdT), th = 0;
    for (var it = 0; it < 60; it++) {
      var g = pT * th, h = pT;
      for (var i = 0; i < pairs.length; i++) {
        var p = sigmoid(th - pairs[i].d); g += p - pairs[i].y; h += p * (1 - p);
      }
      var step = g / h; th -= step;
      if (Math.abs(step) < 1e-9) break;
    }
    return th;
  }
  function gammaOf(pairs, theta, sdG) {
    var pG = 1 / (sdG * sdG), gm = 0;
    for (var it = 0; it < 60; it++) {
      var g = pG * gm, h = pG;
      for (var i = 0; i < pairs.length; i++) {
        var p = sigmoid(theta + gm - pairs[i].d); g += p - pairs[i].y; h += p * (1 - p);
      }
      var step = g / h; gm -= step;
      if (Math.abs(step) < 1e-9) break;
    }
    return gm;
  }

  function answeredPairs(qidFilter) {
    var out = [];
    state.questions.questions.forEach(function (q) {
      var a = state.answers[q.question_id];
      if (a === undefined || a === null) return;
      if (qidFilter && qidFilter.indexOf(q.question_id) < 0) return;
      out.push({ qid: q.question_id,
                 d: state.model.items[q.question_id] !== undefined ? state.model.items[q.question_id] : state.model.default_difficulty,
                 y: a === q.answer ? 1 : 0 });
    });
    return out;
  }

  function masteryOfLesson(lessonId) {
    var L = state.model.lessons[lessonId];
    var inLesson = answeredPairs(L.items);
    var others = answeredPairs(null).filter(function (p) { return L.items.indexOf(p.qid) < 0; });
    var pr0 = state.model.prior || {};
    var th = thetaOf(inLesson.concat(others), pr0.sd_theta || 1);
    var gm = gammaOf(inLesson, th, pr0.sd_gamma || 2);
    var z = th + gm - L.mean_difficulty;
    var pr = state.model.prior || {};
    var m = sigmoid((pr.calib_a || 1) * z + (pr.calib_b || 0));
    return { value: m, n: inLesson.length, theta: th, gamma: gm, z: z };
  }

  /* ---------- الكويز التكيفي: سؤال واحد في المرة، والسؤال اللي بعده بيتختار
     لأنه بيدي أكتر معلومات عن التقدير الحالي (الأقرب لاحتمال 50%). ---------- */
  var flow = { lessonIdx: 0, asked: 0, total: 0, lastMastery: null, perLesson: {} };

  function allItems() { return state.questions.questions.length; }

  function remainingFor(lessonId) {
    return state.model.lessons[lessonId].items.filter(function (qid) {
      return state.answers[qid] === undefined;
    });
  }

  function currentTheta() {
    var pr = state.model.prior || {};
    return thetaOf(answeredPairs(null), pr.sd_theta || 1);
  }

  function pickNext(lessonId) {
    var th = currentTheta();
    var rest = remainingFor(lessonId);
    rest.sort(function (a, b) {
      var da = state.model.items[a] !== undefined ? state.model.items[a] : state.model.default_difficulty;
      var db = state.model.items[b] !== undefined ? state.model.items[b] : state.model.default_difficulty;
      return Math.abs(sigmoid(th - da) - 0.5) - Math.abs(sigmoid(th - db) - 0.5);
    });
    return rest[0];
  }

  function questionById(qid) {
    return state.questions.questions.filter(function (q) { return q.question_id === qid; })[0];
  }

  function renderQuestion() {
    var box = $("quiz");
    if (flow.lessonIdx >= state.lessons.length) { finishQuiz(); return; }
    var L = state.lessons[flow.lessonIdx];
    var qid = pickNext(L.lesson_id);
    if (!qid) { nextLesson(); return; }
    var q = questionById(qid);
    var askedInLesson = (flow.perLesson[L.lesson_id] || 0);
    box.innerHTML = "";
    var head = document.createElement("div");
    head.className = "qhead";
    head.innerHTML = '<b>' + L.lesson_name + '</b> · سؤال ' + (flow.asked + 1) +
                     ' · الدرس ده: ' + (askedInLesson + 1);
    box.appendChild(head);
    var d = document.createElement("div");
    d.className = "q";
    var p = document.createElement("p"); p.textContent = q.question; d.appendChild(p);
    ["a", "b", "c", "d"].forEach(function (k) {
      var lab = document.createElement("label"); lab.className = "opt";
      var inp = document.createElement("input");
      inp.type = "radio"; inp.name = qid; inp.value = k;
      inp.addEventListener("change", function () { answer(qid, k); });
      lab.appendChild(inp); lab.appendChild(document.createTextNode(q["option_" + k]));
      d.appendChild(lab);
    });
    box.appendChild(d);
    $("counter").textContent = "اتسألت " + flow.asked + " سؤال لحد دلوقتي";
  }

  function nextLesson() {
    flow.lessonIdx += 1;
    flow.lastMastery = null;
    renderQuestion();
  }

  function answer(qid, opt) {
    state.answers[qid] = opt;
    flow.asked += 1;
    var L = state.lessons[flow.lessonIdx];
    flow.perLesson[L.lesson_id] = (flow.perLesson[L.lesson_id] || 0) + 1;
    var m = masteryOfLesson(L.lesson_id).value;
    var n = flow.perLesson[L.lesson_id];
    var changed = flow.lastMastery === null ? 1 : Math.abs(m - flow.lastMastery);
    flow.lastMastery = m;
    // بنوقف الدرس لما التقدير يثبت (تغيّر أقل من 4 نقاط بعد 5 أسئلة) أو نخلص أسئلته
    if ((n >= 5 && changed < 0.04) || !remainingFor(L.lesson_id).length) { nextLesson(); }
    else { renderQuestion(); }
  }

  function finishQuiz() {
    $("quiz").innerHTML = "";
    $("counter").textContent = "خلصت: " + flow.asked + " سؤال";
    renderMastery();
    $("result").classList.remove("hide");
    buildPlan();
    $("planCard").classList.remove("hide");
    window.QUIZ_DONE = true;
    $("result").scrollIntoView({ behavior: "smooth" });
  }

  function startQuiz() {
    flow = { lessonIdx: 0, asked: 0, total: allItems(), lastMastery: null, perLesson: {} };
    state.answers = {};
    window.QUIZ_DONE = false;
    $("startBox").classList.add("hide");
    $("quizCard").classList.remove("hide");
    renderQuestion();
  }

  function renderMastery() {
    var box = $("mastery"); box.innerHTML = "";
    state.mastery = {};
    state.lessons.forEach(function (l) {
      var m = masteryOfLesson(l.lesson_id);
      state.mastery[l.lesson_id] = m;
      var pct = Math.round(Math.max(5, Math.min(95, m.value * 100)));
      var wrap = document.createElement("div"); wrap.className = "lesson";
      var top = document.createElement("div"); top.className = "top";
      var name = document.createElement("span"); name.textContent = l.lesson_name;
      var val = document.createElement("b"); val.textContent = pct + "%";
      top.appendChild(name); top.appendChild(val);
      var bar = document.createElement("div"); bar.className = "bar" + (pct < 50 ? " low" : "");
      var fill = document.createElement("span"); fill.style.width = pct + "%";
      bar.appendChild(fill);
      wrap.appendChild(top); wrap.appendChild(bar);
      box.appendChild(wrap);
    });
  }

  function buildPlan() {
    var days = Math.max(1, parseInt($("days").value, 10) || 1);
    var perDay = Math.max(0.5, parseFloat($("hours").value) || 1);
    var total = days * perDay;
    var weights = state.lessons.map(function (l) {
      var m = state.mastery[l.lesson_id] ? state.mastery[l.lesson_id].value : 0.5;
      return { l: l, w: Math.max(0.05, 1 - m) };
    });
    var sum = weights.reduce(function (s, x) { return s + x.w; }, 0);
    var minH = Math.min(0.5, total / weights.length);
    var alloc = weights.map(function (x) {
      var h = Math.round((x.w / sum) * total * 2) / 2;
      return { l: x.l, h: Math.max(minH, h) };
    });
    // تظبيط المجموع على الساعات المتاحة
    var used = alloc.reduce(function (s, x) { return s + x.h; }, 0);
    alloc.sort(function (a, b) { return b.h - a.h; });
    var guard = 0;
    while (used > total + 1e-9 && guard++ < 200) {
      for (var i = 0; i < alloc.length && used > total + 1e-9; i++) {
        if (alloc[i].h - 0.5 >= minH - 1e-9) { alloc[i].h = Math.round((alloc[i].h - 0.5) * 2) / 2; used -= 0.5; }
      }
    }
    // جدول يوم بيوم: الأضعف الأول في كل يوم
    var rows = [], remaining = alloc.slice();
    for (var d = 1; d <= days; d++) {
      var left = perDay;
      remaining.sort(function (a, b) { return b.h - a.h; });
      for (var k = 0; k < remaining.length && left > 1e-9; k++) {
        var take = Math.min(left, remaining[k].h);
        take = Math.round(take * 2) / 2;
        if (take <= 0) continue;
        rows.push({ day: d, name: remaining[k].l.lesson_name, h: take });
        remaining[k].h = Math.round((remaining[k].h - take) * 2) / 2;
        left = Math.round((left - take) * 2) / 2;
      }
    }
    var tbody = $("planTable").querySelector("tbody");
    tbody.innerHTML = "";
    rows.forEach(function (r) {
      var tr = document.createElement("tr");
      tr.innerHTML = "<td>اليوم " + r.day + "</td><td></td><td>" + r.h + " ساعة</td>";
      tr.children[1].textContent = r.name;
      tbody.appendChild(tr);
    });
    $("planSummary").innerHTML = "";
    var p = document.createElement("p");
    p.textContent = "عندك " + total + " ساعة على " + days + " يوم. الخطة بتبدأ بأضعف الدروس، وبترجع للدروس القوية في الآخر.";
    $("planSummary").appendChild(p);
    return { rows: rows, total: total, alloc: alloc };
  }

  function updateTotal() {
    var days = Math.max(1, parseInt($("days").value, 10) || 1);
    var perDay = Math.max(0.5, parseFloat($("hours").value) || 1);
    $("total").textContent = Math.round(days * perDay * 10) / 10;
  }

  function start() {
    Promise.all([
      fetch("model.json").then(function (r) { return r.json(); }),
      fetch("questions.json").then(function (r) { return r.json(); })
    ]).then(function (res) {
      state.model = res[0]; state.questions = res[1];
      state.lessons = res[0].lessons ? Object.keys(res[0].lessons).map(function (k) { return res[0].lessons[k]; }) : [];
      $("start").addEventListener("click", startQuiz);
      $("days").addEventListener("input", updateTotal);
      $("hours").addEventListener("input", updateTotal);
      updateTotal();
      window.APP_READY = true;
    }).catch(function (e) {
      document.body.insertAdjacentHTML("beforeend", "<p style='padding:18px;color:#b4472e'>مشكلة في تحميل ملفات الموديل: " + e.message + "</p>");
      window.APP_ERROR = String(e && e.message || e);
    });
  }
  window.__state = state;
  window.__buildPlan = buildPlan;
  window.__mastery = masteryOfLesson;
  start();
})();
