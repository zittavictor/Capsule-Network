const $ = (id) => document.getElementById(id);
const pads = [$("first"), $("second")];
const buttons = [$("sample"), $("read"), $("clear")];

function clearPad(pad) {
  const ctx = pad.getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, pad.width, pad.height);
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
  });
  pad.addEventListener("pointermove", (event) => {
    if (last) drawTo(position(event));
  });
  for (const type of ["pointerup", "pointercancel"]) {
    pad.addEventListener(type, () => { last = null; });
  }
}

function show(result) {
  $("combined").src = result.combined;
  result.rebuilt.forEach((image, i) => {
    $(`rebuilt${i}`).src = image;
    $(`rebuilt${i}`).alt = `The network's drawing of a ${result.digits[i]}`;
    $(`caption${i}`).textContent = `Redrawn ${result.digits[i]}`;
  });

  const [a, b] = [...result.digits].sort();
  let verdict = `The network reads ${a} and ${b}.`;
  if (result.truth) {
    const [x, y] = [...result.truth].sort();
    verdict += a === x && b === y ? " Both are right." : ` The digits are ${x} and ${y}.`;
  }
  $("verdict").textContent = verdict;

  $("scores").replaceChildren(...result.scores.map((score, digit) => {
    const row = document.createElement("li");
    row.className = result.digits.includes(digit) ? "chosen" : "";
    const name = document.createElement("span");
    name.textContent = digit;
    const track = document.createElement("span");
    track.className = "track";
    const fill = document.createElement("span");
    fill.className = "fill";
    fill.style.width = `${score * 100}%`;
    track.append(fill);
    const value = document.createElement("span");
    value.className = "value";
    value.textContent = score.toFixed(2);
    row.append(name, track, value);
    return row;
  }));
  $("result").hidden = false;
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
    show(await read());
    $("message").textContent = "";
  } catch (error) {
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

pads.forEach(setUpPad);
$("clear").addEventListener("click", () => pads.forEach(clearPad));
$("sample").addEventListener("click", () => run(() => reader.sample()));
$("read").addEventListener("click", () => run(() => reader.drawing(pads)));
run(() => reader.sample(), globalThis.browserReader ? "Downloading the network (12 MB)..." : "");
