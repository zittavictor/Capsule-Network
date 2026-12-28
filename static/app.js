const $ = (id) => document.getElementById(id);
const pads = [$("first"), $("second")];
const buttons = [$("sample"), $("read"), $("clear"), $("replay")];

function clearPad(pad) {
  const ctx = pad.getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, pad.width, pad.height);
  pad.parentElement.classList.remove("drawn");
}

function setUpPad(pad) {
  clearPad(pad);
  const ctx = pad.getContext("2d");
  let last = null;
  const position = (event) => {
    const box = pad.getBoundingClientRect();
    return [
      ((event.clientX - box.left) * pad.width) / box.width,
      ((event.clientY - box.top) * pad.height) / box.height,
    ];
  };
  const drawTo = (point) => {
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 12;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(...last);
    ctx.lineTo(...point);
    ctx.stroke();
    last = point;
  };
  pad.addEventListener("pointerdown", (event) => {
    pad.setPointerCapture(event.pointerId);
    last = position(event);
    drawTo(last);
    pad.parentElement.classList.add("drawn");
  });
  pad.addEventListener("pointermove", (event) => {
    if (last) drawTo(position(event));
  });
  for (const type of ["pointerup", "pointercancel"]) {
    pad.addEventListener(type, () => { last = null; });
  }
}

const capsules = Array.from({ length: 10 }, (_, digit) => {
  const item = document.createElement("li");
  const [value, tube, fill, name] = ["value", "tube", "fill", "name"].map((className) => {
    const span = document.createElement("span");
    span.className = className;
    return span;
  });
  name.textContent = digit;
  tube.append(fill);
  item.append(value, tube, name);
  $("scores").append(item);
  return { item, value, fill };
});

let current = null;
let filling = 0;

function fillCapsules({ scores, digits }) {
  capsules.forEach(({ item, value, fill }, digit) => {
    item.className = ["first", "second"][digits.indexOf(digit)] ?? "";
    fill.style.setProperty("--score", scores[digit]);
    fill.style.transitionDelay = `${digit * 40}ms`;
    value.textContent = scores[digit].toFixed(2);
  });
}

function emptyCapsules() {
  capsules.forEach(({ item, value, fill }) => {
    item.className = "";
    fill.style.setProperty("--score", 0);
    fill.style.transitionDelay = "0ms";
    value.textContent = "\u00a0";
  });
}

function verdict({ digits, truth }) {
  const [a, b] = [...digits].sort();
  let text = `The network reads ${a} and ${b}.`;
  if (truth) {
    const [x, y] = [...truth].sort();
    text += a === x && b === y ? " Both are right." : ` The digits are ${x} and ${y}.`;
  }
  return text;
}

// Starts the animation and fills in the answer as the pixels land.
function reveal(start) {
  const result = current;
  clearTimeout(filling);
  emptyCapsules();
  $("message").textContent = "";
  result.digits.forEach((digit, i) => {
    $(`rebuilt${i}`).ariaLabel = `The network's drawing of a ${digit}`;
    $(`caption${i}`).textContent = `Redrawn ${digit}`;
  });
  filling = setTimeout(() => {
    fillCapsules(result);
    $("message").textContent = verdict(result);
  }, stage.fillAt());
  return start();
}

async function show(result) {
  current = result;
  await reveal(() => stage.show(result));
  $("replay").hidden = false;
}

async function askServer(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

// app.py answers over HTTP. The GitHub Pages version answers in the browser (browser.js).
const reader = globalThis.browserReader ?? {
  sample: () => askServer("/api/sample"),
  drawing: ([first, second]) => askServer("/api/drawing", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ first: first.toDataURL(), second: second.toDataURL() }),
  }),
};

async function run(read, waiting = "") {
  buttons.forEach((button) => { button.disabled = true; });
  $("message").textContent = waiting;
  try {
    await show(await read());
  } catch (error) {
    stage.progress(null);
    const unreachable = globalThis.browserReader
      ? "The network could not be downloaded. Check your connection and try again."
      : "The app did not answer. Check that python app.py is still running.";
    $("message").textContent = error instanceof TypeError || error instanceof SyntaxError
      ? unreachable
      : error.message;
  } finally {
    buttons.forEach((button) => { button.disabled = false; });
  }
}

// Digit capsules that win in the routing picture, and how strongly each round favours them.
const WINNERS = { 3: "#0a9e92", 7: "#e8508a" };
const ROUNDS = [0.1, 0.55, 1];

function setUpRouting() {
  const svg = $("routing");
  const add = (tag, attributes, text = "") => {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    element.textContent = text;
    svg.append(element);
    return element;
  };
  const links = [];
  const strokes = Array.from({ length: 12 }, (_, i) => ({ y: 26 + i * 28, target: [3, 3, 7, 3, 7, 3, 3, 7, 3, 7, 7, 7][i] }));
  for (const { y, target } of strokes) {
    for (let digit = 0; digit < 10; digit++) {
      const end = 18 + digit * 36;
      const path = add("path", {
        d: `M54 ${y} C 220 ${y}, 260 ${end}, 420 ${end}`,
        stroke: digit === target ? WINNERS[target] : "#2536d3",
      });
      links.push({ path, wins: digit === target });
    }
  }
  for (const { y } of strokes) add("rect", { x: 14, y: y - 7, width: 40, height: 14, rx: 7, fill: "#2536d3" });
  const beads = Array.from({ length: 10 }, (_, digit) => {
    const y = 18 + digit * 36;
    add("rect", { x: 420, y: y - 12, width: 100, height: 24, rx: 12, fill: "#e5e8ff" });
    const bead = add("rect", { x: 420, y: y - 12, width: 100, height: 24, rx: 12, fill: WINNERS[digit] ?? "#8d98f5", class: "bead" });
    add("text", { x: 532, y: y + 7 }, digit);
    return { bead, wins: digit in WINNERS };
  });

  const buttons = [...document.querySelectorAll(".rounds button")];
  const choose = (round) => {
    const strength = ROUNDS[round];
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", i === round));
    for (const { path, wins } of links) {
      path.style.strokeWidth = wins ? 1.2 + 4 * strength : 1.2;
      path.style.strokeOpacity = wins ? 0.3 + 0.6 * strength : 0.24 * (1 - strength) + 0.04;
    }
    for (const { bead, wins } of beads) bead.style.transform = `scaleX(${wins ? 0.3 + 0.65 * strength : 0.27 - 0.03 * strength})`;
  };
  buttons.forEach((button, round) => button.addEventListener("click", () => choose(round)));
  choose(2);

  // Play the three rounds once when the picture first comes into view.
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const watcher = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    watcher.disconnect();
    const timers = [0, 1100, 2200].map((delay, round) => setTimeout(choose, delay, round));
    buttons.forEach((button) => button.addEventListener("click", () => timers.forEach(clearTimeout), { once: true }));
  }, { threshold: 0.5 });
  watcher.observe(svg);
}

const drawHint = $("draw-hint").textContent;

async function readDrawings() {
  if (pads.some((pad) => !pad.parentElement.classList.contains("drawn"))) {
    const row = document.querySelector(".pads");
    row.classList.remove("shake");
    void row.offsetWidth; // restarts the animation
    row.classList.add("shake");
    $("draw-hint").textContent = "Draw a digit in both boxes first.";
    return;
  }
  $("draw-hint").textContent = drawHint;
  $("result").scrollIntoView({ block: "nearest" });
  await run(() => reader.drawing(pads));
}

pads.forEach(setUpPad);
setUpRouting();
emptyCapsules();
$("clear").addEventListener("click", () => pads.forEach(clearPad));
$("sample").addEventListener("click", () => run(() => reader.sample()));
$("read").addEventListener("click", readDrawings);
$("replay").addEventListener("click", () => reveal(stage.play));

if (globalThis.browserReader) {
  const megabytes = (bytes) => (bytes / 1e6).toFixed(1);
  stage.progress(0);
  browserReader.onProgress = (received, total) => {
    stage.progress(received / total);
    $("message").textContent = `Downloading the network: ${megabytes(received)} of ${megabytes(total)} MB`;
  };
}
run(() => reader.sample(), globalThis.browserReader ? "Downloading the network (12 MB)" : "");
