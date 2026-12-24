import { bill, border, probability, unpack } from "./rules.js";

const $ = (id) => document.getElementById(id);
const form = $("controls"), canvas = $("plot"), pen = canvas.getContext("2d");
const css = getComputedStyle(document.documentElement);
const colour = (name) => css.getPropertyValue(`--${name}`).trim();
const euros = (value) => new Intl.NumberFormat("en-IE", { style: "currency", currency: "EUR", maximumFractionDigits: 0 }).format(value);
const number = (value) => value.toLocaleString("en-IE");
const percent = (odds) => { const p = probability(odds) * 100; return `${p >= 99.95 ? p.toFixed(2) : p >= 1 ? p.toFixed(p < 10 ? 1 : 0) : p.toPrecision(1)}%`; };

const settings = () => ({
  rule: form.elements.rule.value, score: form.elements.score.value,
  numbers: { line: Number($("line").value), block: Number($("block").value), fee: Number($("fee").value) },
});

let payments, shown, frame;

// The chart. Both axes are stretched, because most payments are small and very unsuspicious.

const EDGE = { left: 56, right: 8, top: 8, bottom: 44 }, LOW = -13, HIGH = 11;
let width = 0, height = 0;
const amountAt = (x) => Math.exp(((x - EDGE.left) / (width - EDGE.left - EDGE.right)) * Math.log(30001)) - 1;
const xOf = (amount) => EDGE.left + (Math.log1p(amount) / Math.log(30001)) * (width - EDGE.left - EDGE.right);
const yOf = (odds) => EDGE.top + ((HIGH - Math.min(HIGH, Math.max(LOW, odds))) / (HIGH - LOW)) * (height - EDGE.top - EDGE.bottom);

function drawChart() {
  const sharp = Math.min(devicePixelRatio || 1, 2);
  width = canvas.clientWidth; height = canvas.clientHeight;
  canvas.width = Math.round(width * sharp); canvas.height = Math.round(height * sharp);
  pen.scale(sharp, sharp);
  const { rule, numbers } = settings(), bottom = height - EDGE.bottom, right = width - EDGE.right;
  pen.fillStyle = "#f1eff8";
  pen.fillRect(EDGE.left, EDGE.top, right - EDGE.left, bottom - EDGE.top);

  // Good payments: thousands of small transparent dots
  pen.fillStyle = "rgb(75 50 154 / 0.16)";
  for (let n = 0; n < payments.count; n++) if (!payments.fraud[n]) pen.fillRect(xOf(payments.amount[n]) - 0.7, yOf(shown[n]) - 0.7, 1.4, 1.4);

  // The blocked area
  if (rule !== "nothing") {
    pen.beginPath();
    pen.moveTo(EDGE.left, EDGE.top);
    for (let x = EDGE.left; x <= right; x += 2) pen.lineTo(x, yOf(border(rule, amountAt(x), numbers)));
    pen.lineTo(right, EDGE.top);
    pen.fillStyle = "rgb(75 50 154 / 0.14)";
    pen.fill();
    pen.beginPath();
    for (let x = EDGE.left; x <= right; x += 2) pen.lineTo(x, yOf(border(rule, amountAt(x), numbers)));
    pen.strokeStyle = colour("ink"); pen.lineWidth = 2.5;
    pen.stroke();
  }

  // Frauds: full if blocked, hollow if missed
  pen.lineWidth = 1.6; pen.strokeStyle = pen.fillStyle = colour("fraud");
  for (let n = 0; n < payments.count; n++) {
    if (!payments.fraud[n]) continue;
    pen.beginPath();
    pen.arc(xOf(payments.amount[n]), yOf(shown[n]), 3.6, 0, 7);
    if (shown[n] > border(rule, payments.amount[n], numbers)) pen.fill(); else pen.stroke();
  }

  pen.fillStyle = colour("soft"); pen.font = "14px Atkinson, sans-serif";
  pen.textAlign = "right"; pen.textBaseline = "middle";
  for (const [p, text] of [[0.0001, "0.01%"], [0.001, "0.1%"], [0.01, "1%"], [0.1, "10%"], [0.5, "50%"], [0.9, "90%"], [0.99, "99%"], [0.999, "99.9%"]]) {
    pen.fillText(text, EDGE.left - 8, yOf(Math.log(p / (1 - p))));
  }
  pen.textAlign = "center"; pen.textBaseline = "top";
  for (const amount of width < 500 ? [1, 10, 100, 1000] : [1, 10, 50, 100, 500, 1000, 5000]) pen.fillText(euros(amount), xOf(amount), bottom + 8);
  pen.fillText("amount of the payment", (EDGE.left + right) / 2, bottom + 26);
}

/** Let the dots move to their new places if the scores change. */
function moveTo(target) {
  cancelAnimationFrame(frame);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || document.hidden) { shown = target; drawChart(); return; }
  const from = shown, begin = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - begin) / 600), ease = 1 - (1 - t) ** 3;
    shown = t === 1 ? target : from.map((value, n) => value + (target[n] - value) * ease);
    drawChart();
    if (t < 1) frame = requestAnimationFrame(step);
  };
  frame = requestAnimationFrame(step);
}

function drawBill() {
  const { rule, score, numbers } = settings(), sum = bill(payments, score, rule, numbers);
  const row = (title, note, value, name = "") => `<tr class="${name}"><th scope="row">${title}${note ? `<small>${note}</small>` : ""}</th><td>${euros(value)}</td></tr>`;
  $("bill").innerHTML = `<tbody>${row("Stolen", `${number(sum.missed)} of ${number(sum.frauds)} frauds missed`, sum.stolen)
    }${row("Handling them", `${number(sum.missed)} × ${euros(numbers.fee)}`, sum.handling)
    }${row("Good customers stopped", `${number(sum.stopped)} × ${euros(numbers.block)}`, sum.anger)
    }${row("Total", "", sum.total, "total")}</tbody>`;
  const saved = sum.nothing - sum.total;
  $("verdict").textContent = rule === "nothing"
    ? `This is the price of doing nothing. By the way, ${(sum.right * 100).toFixed(2)}% of your decisions were right.`
    : saved >= 0 ? `You saved ${euros(saved)} compared with blocking nothing.`
      : `This is ${euros(-saved)} more than blocking nothing at all, although ${(sum.right * 100).toFixed(1)}% of your decisions were right.`;
  $("line-out").textContent = percent(numbers.line);
  $("block-out").textContent = euros(numbers.block);
  $("fee-out").textContent = euros(numbers.fee);
  $("line-box").classList.toggle("off", rule !== "line");
  $("line").disabled = rule !== "line";
}

function update() {
  const target = payments[settings().score];
  drawBill();
  if (shown === target) drawChart(); else moveTo(target);
}

const [buffer, about] = await Promise.all([
  fetch("payments.bin").then((r) => r.arrayBuffer()), fetch("payments.json").then((r) => r.json()), document.fonts.ready]);
payments = unpack(buffer, about);
shown = payments[settings().score];
form.addEventListener("input", update);
document.querySelectorAll("[data-try]").forEach((button) => button.addEventListener("click", () => {
  const [rule, score] = button.dataset.try.split(" ");
  form.elements.rule.value = rule;
  form.elements.score.value = score;
  $("line").value = 0;
  document.querySelector(".desk").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  update();
}));
new ResizeObserver(drawChart).observe(canvas.parentElement);
drawBill();
drawChart();
