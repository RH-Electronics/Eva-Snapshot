"use strict";
const $ = (id) => document.getElementById(id),
  all = (q) => [...document.querySelectorAll(q)];
const icons = {
  plus: "M12 4v16M4 12h16",
  up: "M12 20V4M5 11l7-7 7 7",
  stop: "M6 6h12v12H6Z",
  save: "M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4",
  tune: "M3 7h5m4 0h9M3 17h9m4 0h5M8 4v6h4V4zM12 14v6h4v-6z",
  lock: "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3",
  chat: "M21 11a9 8 0 0 1-9 8l-8 2 1.5-4.5A9 8 0 1 1 21 11Z",
  del: "M5 6h14M9 6V3h6v3M7 6l1 15h8l1-15M10 10v7M14 10v7",
};
const icon = (name) =>
  '<svg viewBox="0 0 24 24" fill="' +
  (name === "stop" ? "currentColor" : "none") +
  '" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' +
  icons[name] +
  '"/></svg>';
all("i[data-icon]").forEach((i) => (i.innerHTML = icon(i.dataset.icon)));
const fields = {
  temperature: ["Температура", 0, 2, 0.01, 0.8],
  top_p: ["Top P", 0.01, 1, 0.01, 0.95],
  top_k: ["Top K", 1, 512, 1, 65],
  repeat_penalty: ["Штраф повтора", 0.5, 2, 0.01, 1.03],
  max_tokens: ["Макс. токенов", 1, 32768, 1, 4096],
};
const defaults = {
  system: "",
  ...Object.fromEntries(Object.entries(fields).map(([k, v]) => [k, v[4]])),
};
const el = (p, tag, cls = "", txt = "") => {
  const e = document.createElement(tag);
  e.className = cls;
  e.textContent = txt;
  p.append(e);
  return e;
};
const btn = (p, t, f, cls = "") => {
  const b = el(p, "button", cls, t);
  b.onclick = f;
  return b;
};
const fmt = (n) => Number(n).toFixed(2);
const fresh = (opts) => ({
  id: crypto.randomUUID(),
  opts: { ...opts },
  turns: [],
  draft: "",
});
const snapshot = __EVA_NAME_JSON__;
const key = "eva.snapshot.v1." + snapshot;
let state,
  controller = null,
  online = false,
  model = snapshot,
  live = null;
try {
  state = JSON.parse(localStorage.getItem(key));
} catch {}
if (!state?.chats?.length) state = { chats: [fresh(defaults)], power: 0 };
const chat = () => state.chats[0],
  scale = () => state.power / 100;
function warn(t = "") {
  $("err").textContent = t;
  $("err").hidden = !t;
}
function save() {
  try {
    localStorage.setItem(key, JSON.stringify(state));
  } catch {
    warn(
      "История не сохраняется. Проверь свободное место в браузере или выгрузи чат в Markdown.",
    );
  }
}
function power(n) {
  state.power = +n;
  $("power").value = n;
  $("power").style.setProperty("--pct", n + "%");
  $("val").textContent = fmt(scale());
  all("#ticks button").forEach((b) =>
    b.classList.toggle("on", +b.textContent === scale()),
  );
  all(".redo").forEach(
    (b) => (b.textContent = "↻ Повторить · " + fmt(scale())),
  );
  $("info").textContent = controller
    ? "Генерация · " +
      fmt(live.o.scale) +
      "    /    Следующий ответ · " +
      fmt(scale())
    : "При отправке · " +
      fmt(scale()) +
      "    ·    T " +
      chat().opts.temperature;
}
$("power").oninput = (e) => power(e.target.value);
$("power").onchange = save;
all("#ticks button").forEach((b) => {
  b.style.left = Number(b.textContent) * 100 + "%";
  b.onclick = () => {
    power(Math.round(Number(b.textContent) * 100));
    save();
  };
});
function status(s) {
  online = s.model === snapshot;
  if (s.model && !online) warn("Запущен другой снапшот. Обнови страницу.");
  $("status").textContent = online ? "На связи" : "Нет связи";
  $("status").classList.toggle("ok", online);
  $("status").title = online ? s.adapter : "Нажми для подключения";
  $("applied").textContent = online ? "Сервер " + fmt(s.scale) : "Сервер —";
  if (online) {
    model = s.model;
    $("model").textContent = model;
  }
  buttons();
}
async function refresh() {
  if (controller) return;
  try {
    const r = await fetch("/status"),
      d = await r.json();
    if (controller) return;
    if (d.error) throw Error(d.error);
    if (!online) warn();
    status(d);
  } catch (e) {
    if (!controller) {
      status({});
      warn("Проверь llama-server · " + e.message);
    }
  }
}
$("status").onclick = refresh;
setInterval(() => {
  if (!online) refresh();
}, 6000);
function buttons() {
  $("choose").disabled = !!controller || !online;
  $("send").disabled = !controller && (!online || !$("msg").value.trim());
  $("send").innerHTML = icon(controller ? "stop" : "up");
  $("send").setAttribute("aria-label", controller ? "Остановить" : "Отправить");
  all("#list button,#new,#tune,#export,.actions button").forEach(
    (b) => (b.disabled = !!controller),
  );
  $("export").disabled = !!controller || !chat().turns.length;
  all(".redo,.sameDraw").forEach((b) => (b.disabled = !!controller || !online));
}
function size() {
  $("msg").style.height = "auto";
  $("msg").style.height = $("msg").scrollHeight + "px";
  buttons();
}
$("msg").oninput = () => {
  chat().draft = $("msg").value;
  size();
  save();
};
$("msg").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!controller) submit();
  }
};
$("send").onclick = () => (controller ? controller.abort() : submit());
function nav() {
  $("list").replaceChildren();
  state.chats.forEach((c, i) => {
    const row = el($("list"), "div", "navline" + (!i ? " current" : ""));
    const open = btn(row, "", () => {
      state.chats.splice(i, 1);
      state.chats.unshift(c);
      switchChat();
    });
    open.innerHTML = icon("chat");
    const title = c.turns[0]?.q || "Новый диалог";
    open.title = title;
    el(open, "span", "", title);
    const del = btn(row, "", () => {
      if (confirm("Удалить этот диалог из браузера?")) {
        state.chats.splice(i, 1);
        if (!state.chats.length) state.chats.push(fresh(c.opts));
        switchChat();
      }
    });
    del.innerHTML = icon("del");
    del.title = "Удалить диалог";
  });
}
function switchChat() {
  $("side").classList.remove("open");
  $("msg").value = chat().draft;
  size();
  warn();
  power(state.power);
  render();
  save();
  $("msg").focus();
}
$("menu").onclick = () => $("side").classList.add("open");
$("hide").onclick = () => $("side").classList.remove("open");
$("new").onclick = () => {
  if (chat().turns.length || chat().draft)
    state.chats.unshift(fresh(chat().opts));
  switchChat();
};
const ideas = [
  "Эвочка, расскажи мне фантазию «Последний лифт в Париже». Почему даже через десять лет мы смеёмся, вспоминая этот вечер?",
  "Эвочка, отвлечёмся на минутку. Объясни, почему за окном поезда ближайшие деревья проносятся быстрее далёких гор. Ответь в двух предложениях.",
  "Два образца измеряли по 60 секунд. Получили 1800 и 2100 импульсов. Один общий фон — 2400 импульсов за 120 секунд. Найди разность чистых скоростей счёта второго и первого образцов и её статистическую погрешность.",
];
all("#ideas button").forEach(
  (b, i) =>
    (b.onclick = () => {
      $("msg").value = ideas[i];
      $("msg").oninput();
      $("msg").focus();
    }),
);
function rich(node, txt) {
  node.replaceChildren();
  for (const piece of txt.split(
    /(\*\*[^*\n]+\*\*|\*[^*\n]+\*|\x60[^\x60\n]+\x60)/g,
  )) {
    if (piece.startsWith("**") && piece.endsWith("**") && piece.length > 4)
      el(node, "strong", "", piece.slice(2, -2));
    else if (/^\*[^*]+\*$/.test(piece)) el(node, "em", "", piece.slice(1, -1));
    else if (/^\x60[^\x60]+\x60$/.test(piece))
      el(node, "code", "", piece.slice(1, -1));
    else node.append(document.createTextNode(piece));
  }
}
function compare(t, from = null) {
  const cols = $("columns");
  cols.replaceChildren();
  for (const ix of [from ?? (t.i === 0 ? 1 : t.i - 1), t.i]) {
    const col = el(cols, "div"),
      select = el(col, "select"),
      pr = el(col, "div", "prose");
    t.v.forEach((a, j) =>
      select.add(
        new Option(
          "#" + (j + 1) + "  ·  LoRA " + fmt(a.o.scale) + "  ·  " + a.model,
          j,
        ),
      ),
    );
    select.onchange = () => rich(pr, t.v[select.selectedIndex].text);
    select.selectedIndex = ix;
    select.onchange();
  }
  $("compare").showModal();
  $("compare").scrollTop = 0;
}
$("closecompare").onclick = () => $("compare").close();
function bottom() {
  $("scroll").scrollTop = $("scroll").scrollHeight;
}
function render(scroll = true) {
  nav();
  const root = $("thread");
  root.replaceChildren();
  $("empty").hidden = chat().turns.length > 0;
  chat().turns.forEach((t, j) => {
    const last = j === chat().turns.length - 1,
      a = t.v[t.i],
      div = el(root, "div", "turn");
    el(div, "div", "me", t.q);
    const row = el(div, "div", "row");
    el(row, "span", "who", "Эва");
    const meta = el(
      row,
      "span",
      "meta",
      "LoRA " +
        fmt(a.o.scale) +
        " · " +
        a.model +
        (a.usage?.total_tokens ? " · " + a.usage.total_tokens + " ток." : "") +
        (a === live
          ? " · подключаю…"
          : a.done === "length"
            ? " · лимит"
            : a.done === "stop"
              ? ""
              : " · прервано"),
    );
    meta.title = "Seed " + a.o.seed + " · T " + a.o.temperature;
    const pr = el(div, "div", "prose");
    rich(pr, a.text);
    if (a === live) {
      pr.id = "live";
      meta.id = "liveMeta";
      return;
    }
    const actions = el(div, "div", "actions");
    if (last && t.v.length > 1) {
      const shift = (d) => {
        t.i = (t.i + d + t.v.length) % t.v.length;
        render();
        save();
      };
      btn(actions, "‹", () => shift(-1));
      el(actions, "span", "", t.i + 1 + " / " + t.v.length);
      btn(actions, "›", () => shift(1));
    }
    if (t.v.length > 1) btn(actions, "Сравнить", () => compare(t));
    if (last) {
      btn(
        actions,
        "↻ Повторить · " + fmt(scale()),
        () => generate(true),
        "redo",
      ).title = "Новый случайный вариант";
      btn(
        actions,
        "Только LoRA",
        () => generate(true, true),
        "sameDraw",
      ).title = "Повторить с тем же seed и выбранной силой LoRA";
    }
    const cp = btn(actions, "Копировать", async () => {
      try {
        await navigator.clipboard.writeText(a.text);
        cp.textContent = "Скопировано";
      } catch {
        warn("Браузер запретил доступ к буферу обмена.");
      }
    });
    if (last)
      btn(actions, "Убрать ход", () => {
        if (confirm("Убрать последнюю пару реплик и все её варианты?")) {
          chat().turns.pop();
          chat().draft = t.q;
          switchChat();
        }
      });
  });
  buttons();
  if (scroll) bottom();
}
function submit() {
  if (!controller && online && $("msg").value.trim()) generate(false);
}
// Fresh sampling on new turns and regular rerolls, including old chats.
function chimeraDrawSeed(previous) {
  let value;
  do {
    value = crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
  } while (value === previous);
  return value;
}
async function generate(retry, keepDraw = false) {
  if (controller || !online) return;
  warn();
  const c = chat();
  if (!retry) {
    c.turns.push({ q: $("msg").value.trim(), v: [], i: 0 });
    c.draft = "";
    $("msg").value = "";
    size();
  }
  const t = c.turns.at(-1),
    old = t.i,
    o = { ...(retry ? t.v[old].o : c.opts), scale: scale() };
  const previous = retry
    ? t.v[old].o.seed
    : c.turns.at(-2)?.v[c.turns.at(-2).i]?.o.seed;
  if (!keepDraw || !Number.isInteger(previous))
    o.seed = chimeraDrawSeed(previous);
  const messages = o.system.trim()
    ? [{ role: "system", content: o.system }]
    : [];
  for (const item of c.turns) {
    messages.push({ role: "user", content: item.q });
    if (item !== t)
      messages.push({ role: "assistant", content: item.v[item.i].text });
  }
  const a = { o, text: "", model, done: "incomplete" };
  live = a;
  controller = new AbortController();
  t.i = t.v.length;
  t.v.push(a);
  power(state.power);
  render();
  try {
    const { system, ...options } = o;
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({ messages, options }),
    });
    if (!res.ok) throw Error((await res.json()).error || res.status);
    const rd = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buf = "",
      confirmed = false,
      done = false;
    while (true) {
      const part = await rd.read();
      if (part.done) break;
      buf += part.value;
      let pos;
      while ((pos = buf.indexOf("\n")) >= 0) {
        const d = JSON.parse(buf.slice(0, pos));
        buf = buf.slice(pos + 1);
        if (d.error) throw Error(d.error);
        if (d.confirmed) {
          if (Math.abs(d.confirmed.scale - o.scale) > 1e-6)
            throw Error("Коэффициент не совпал");
          confirmed = true;
          status(d.confirmed);
          a.model = d.confirmed.model;
          $("liveMeta").textContent =
            "LoRA " + fmt(o.scale) + " · подтверждено · " + a.model;
        }
        if (d.text) {
          if (!confirmed) throw Error("Нет подтверждения LoRA");
          const e = $("scroll"),
            follow = e.scrollHeight - e.scrollTop - e.clientHeight < 95;
          a.text += d.text;
          $("live").append(document.createTextNode(d.text));
          if (follow) bottom();
        }
        if (d.done) {
          a.usage = d.usage;
          a.done = d.done;
          done = true;
        }
      }
    }
    if (!done || !a.text.trim()) throw Error("Ответ пуст или поток оборвался");
  } catch (e) {
    if (!a.text.trim()) {
      t.v.pop();
      t.i = old;
      if (!t.v.length) {
        c.turns.pop();
        c.draft = [t.q, c.draft].filter(Boolean).join("\n");
        $("msg").value = c.draft;
        size();
      }
    }
    if (e.name !== "AbortError") warn(e.message);
    else a.done = "cancel";
  } finally {
    live = null;
    controller = null;
    power(state.power);
    save();
    const sc = $("scroll");
    render(sc.scrollHeight - sc.scrollTop - sc.clientHeight < 100);
    $("msg").focus({ preventScroll: true });
    if (
      keepDraw &&
      t.v[t.i] === a &&
      ["stop", "length"].includes(a.done) &&
      a.text.trim()
    )
      compare(t, old);
  }
}
for (const [k, [title, min, max, step]] of Object.entries(fields)) {
  const input = el(el($("grid"), "label", "", title), "input");
  Object.assign(input, {
    type: "number",
    min,
    max,
    step,
    id: k,
    required: true,
  });
}
function fill(o) {
  for (const k in defaults) $(k).value = o[k];
}
$("tune").onclick = () => {
  fill(chat().opts);
  $("prefs").showModal();
};
$("reset").onclick = () => fill(defaults);
$("cancel").onclick = () => $("prefs").close();
$("form").onsubmit = (e) => {
  e.preventDefault();
  for (const k in defaults)
    chat().opts[k] = k === "system" ? $(k).value : Number($(k).value);
  save();
  power(state.power);
  $("prefs").close();
};
$("export").onclick = () => {
  let s = "# Eva · Snapshot\n";
  for (const t of chat().turns) {
    s += "\n### Лёша\n\n" + t.q + "\n";
    for (const [j, a] of t.v.entries())
      s +=
        "\n### Эва · " +
        a.model +
        " · LoRA " +
        fmt(a.o.scale) +
        (t.i === j ? " · выбран" : "") +
        "\n\n" +
        a.text +
        "\n\n    " +
        JSON.stringify({ options: a.o, finish: a.done, usage: a.usage }) +
        "\n";
  }
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([s], { type: "text/markdown" }));
  link.download = snapshot + "-" + Date.now() + ".md";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
$("choose").onclick = () => {
  const found = chat().turns.some((t) =>
    t.v.some(
      (v) =>
        v.o.scale === scale() &&
        ["stop", "length"].includes(v.done) &&
        v.model === snapshot,
    ),
  );
  if (
    !found &&
    !confirm(
      "Этот коэффициент ещё не проверен в текущем диалоге. Скопировать выбор?",
    )
  )
    return;
  $("handoff").value =
    "Для " +
    snapshot +
    " выбран коэффициент LoRA " +
    fmt(scale()) +
    ". Останови его предпросмотр и выполни build --scale " +
    fmt(scale()) +
    ", verify и smoke по AGENTS.md. Сохрани исходную голову BF16.";
  $("copyChoice").textContent = "Скопировать";
  $("choice").showModal();
};
$("dismiss").onclick = () => $("choice").close();
$("copyChoice").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("handoff").value);
    $("copyChoice").textContent = "Скопировано";
  } catch {
    $("handoff").select();
    $("copyChoice").textContent = "Нажми Ctrl+C";
  }
};
function draw() {
  const ctx = $("art").getContext("2d");
  ctx.translate(540, 274);
  const glow = ctx.createRadialGradient(0, 0, 10, 0, 0, 470);
  glow.addColorStop(0, "#68204862");
  glow.addColorStop(0.6, "#471f551c");
  glow.addColorStop(1, "#10101500");
  ctx.fillStyle = glow;
  ctx.fillRect(-540, -274, 1080, 540);
  let seed = 611;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  ctx.globalCompositeOperation = "lighter";
  for (let i = 0; i < 380; i++) {
    const x = (rand() - 0.5) * 920,
      y = (rand() - 0.5) * 440;
    ctx.fillStyle = "rgba(247,168,218," + rand() * 0.55 + ")";
    ctx.fillRect(x, y, rand() * 3, 2);
  }
  for (let j = 0; j < 115; j++) {
    const f = j / 115,
      phase = f * Math.PI * 2;
    ctx.beginPath();
    for (let k = 0; k <= 360; k++) {
      const t = (k * Math.PI) / 180,
        s = Math.sin(t),
        c = Math.cos(t),
        r = 1 + 0.15 * Math.cos(phase + 2 * t);
      const x = 208 * s * s * s * r + 32 * Math.sin(phase + 3 * t);
      const y =
        -12 *
          (13 * c -
            5 * Math.cos(2 * t) -
            2 * Math.cos(3 * t) -
            Math.cos(4 * t)) *
          r -
        20 +
        34 * Math.cos(phase + 3 * t);
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    const grad = ctx.createLinearGradient(-235, 0, 225, 0);
    grad.addColorStop(0, "#8170f32a");
    grad.addColorStop(0.5, "#da39732e");
    grad.addColorStop(1, "#ff9f842e");
    ctx.strokeStyle = grad;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  for (const [x, y, r] of [
    [-269, -108, 21],
    [260, 43, 13],
    [96, -193, 12],
    [-311, 107, 9],
    [310, -69, 7],
  ]) {
    ctx.beginPath();
    for (let k = 0; k < 4; k++) {
      ctx.moveTo(0, -r);
      ctx.quadraticCurveTo(0, 0, r, 0);
      ctx.lineTo(0, 0);
      ctx.fillStyle = "#ffccd9";
      ctx.fill();
      ctx.rotate(Math.PI / 2);
    }
    ctx.translate(x, y);
    ctx.beginPath();
    for (let k = 0; k < 4; k++) {
      ctx.moveTo(0, -r);
      ctx.quadraticCurveTo(0, 0, r, 0);
      ctx.lineTo(0, 0);
      ctx.fillStyle = "#ffccd9";
      ctx.fill();
      ctx.rotate(Math.PI / 2);
    }
    ctx.translate(-x, -y);
  }
}
draw();
$("msg").value = chat().draft;
power(state.power);
render();
size();
refresh();
