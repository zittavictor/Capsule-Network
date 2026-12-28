// Draws the result: the overlapped pixels take the colour of the digit they
// belong to, then fly to that digit's own tile, where its redrawing appears.
(() => {
  const SIZE = 36;
  const WHITE = [255, 255, 255], YELLOW = [255, 210, 63], PINK = [255, 143, 184];
  const COLOURS = [YELLOW, PINK];
  // When each step starts and how long it takes, in milliseconds.
  const APPEAR = 500, TINT_AT = 750, TINT = 450, FLY_AT = 1250, FLY = 800, SPREAD = 500;
  const REDRAW_AT = FLY_AT + FLY, REDRAW = 600, END = REDRAW_AT + SPREAD + REDRAW;

  const canvas = document.getElementById("flight");
  const ctx = canvas.getContext("2d");
  const tiles = ["combined", "rebuilt0", "rebuilt1"].map((id) => document.getElementById(id));
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const clamp = (x) => Math.min(1, Math.max(0, x));
  const ease = (x) => (x < 0.5 ? 4 * x ** 3 : 1 - (2 - 2 * x) ** 3 / 2);
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));

  let scene = null;
  let progress = null;
  let focus = null; // the redrawn digit being pointed at
  let started = 0;
  let frame = 0;
  let boxes = [];

  // The square inside each tile where the image goes, in canvas coordinates.
  function measure() {
    const outer = canvas.getBoundingClientRect();
    const ratio = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(outer.width * ratio);
    canvas.height = Math.round(outer.height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    boxes = tiles.map((tile) => {
      const box = tile.getBoundingClientRect();
      const side = Math.min(box.width, box.height) * 0.94;
      return {
        x: box.left - outer.left + (box.width - side) / 2,
        y: box.top - outer.top + (box.height - side) / 2,
        side, cell: side / SIZE,
      };
    });
  }

  async function pixelsOf(url) {
    const image = new Image();
    image.src = url;
    await image.decode();
    const copy = document.createElement("canvas");
    copy.width = copy.height = SIZE;
    const copyCtx = copy.getContext("2d", { willReadFrequently: true });
    copyCtx.drawImage(image, 0, 0);
    const { data } = copyCtx.getImageData(0, 0, SIZE, SIZE);
    return Float32Array.from({ length: SIZE * SIZE }, (_, i) => data[i * 4] / 255);
  }

  // A redrawing as a transparent picture in one colour.
  function tinted(values, colour) {
    const picture = document.createElement("canvas");
    picture.width = picture.height = SIZE;
    const pictureCtx = picture.getContext("2d");
    const image = pictureCtx.createImageData(SIZE, SIZE);
    values.forEach((value, i) => image.data.set([...colour, Math.min(255, value * 340)], i * 4));
    pictureCtx.putImageData(image, 0, 0);
    return picture;
  }

  function dot(x, y, size, colour, alpha) {
    if (alpha <= 0 || size <= 0) return;
    ctx.globalAlpha = alpha;
    ctx.fillStyle = `rgb(${colour})`;
    ctx.beginPath();
    ctx.roundRect(x - size / 2, y - size / 2, size, size, size * 0.28);
    ctx.fill();
  }

  function centre(box, pixel) {
    return [box.x + (pixel.column + 0.5) * box.cell, box.y + (pixel.row + 0.5) * box.cell];
  }

  function drawProgress() {
    const box = boxes[0];
    const step = box.side / 10;
    for (let i = 0; i < 100; i++) {
      const lit = clamp(progress * 100 - i);
      const x = box.x + ((i % 10) + 0.5) * step, y = box.y + (9.5 - Math.floor(i / 10)) * step;
      dot(x, y, step * 0.72, [70, 84, 214], 0.6);
      dot(x, y, step * 0.72 * lit, YELLOW, 1);
    }
  }

  function draw(time) {
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    if (progress !== null) drawProgress();
    if (scene) {
      const [seen, ...own] = boxes;
      for (const pixel of scene.pixels) {
        const shown = ease(clamp((time - pixel.order * APPEAR * 0.6) / (APPEAR * 0.4)));
        const tint = ease(clamp((time - TINT_AT - pixel.order * TINT * 0.5) / (TINT * 0.5)));
        const faded = focus === null ? 1 : 0.12 + 0.88 * pixel.share[focus];
        dot(...centre(seen, pixel), seen.cell * 0.94 * shown, mix(WHITE, pixel.colour, tint), pixel.value * faded);
      }
      own.forEach((box, k) => {
        const redrawn = ease(clamp((time - REDRAW_AT) / (SPREAD + REDRAW)));
        ctx.globalAlpha = redrawn;
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(scene.pictures[k], box.x, box.y, box.side, box.side);
        for (const pixel of scene.pixels) {
          if (pixel.share[k] < 0.3) continue;
          const t = clamp((time - FLY_AT - pixel.order * SPREAD) / FLY);
          if (t === 0 || redrawn === 1) continue;
          const go = ease(t);
          const [x0, y0] = centre(seen, pixel), [x1, y1] = centre(box, pixel);
          const lift = Math.sin(Math.PI * go) * pixel.lift * seen.side;
          dot(x0 + (x1 - x0) * go, y0 + (y1 - y0) * go - lift,
            (seen.cell + (box.cell - seen.cell) * go) * 0.94, COLOURS[k], pixel.value * (1 - redrawn));
        }
      });
    }
    ctx.globalAlpha = 1;
  }

  function tick(now) {
    const time = now - started;
    draw(time);
    frame = time < END ? requestAnimationFrame(tick) : 0;
  }

  function redraw() {
    measure();
    if (!frame) draw(END);
  }

  function play() {
    cancelAnimationFrame(frame);
    frame = 0;
    measure();
    if (still.matches) return draw(END);
    started = performance.now();
    frame = requestAnimationFrame(tick);
  }

  tiles.slice(1).forEach((tile, k) => {
    tile.addEventListener("pointerenter", () => { focus = k; redraw(); });
    tile.addEventListener("pointerleave", () => { focus = null; redraw(); });
  });
  new ResizeObserver(redraw).observe(canvas);

  globalThis.stage = {
    // How long after the start the capsules should fill.
    fillAt: () => (still.matches ? 0 : FLY_AT + 350),
    play,
    progress(value) {
      progress = value;
      redraw();
    },
    async show(result) {
      const [seen, ...rebuilt] = await Promise.all([result.combined, ...result.rebuilt].map(pixelsOf));
      const pixels = [];
      seen.forEach((value, i) => {
        if (value < 0.08) return;
        const column = i % SIZE, row = Math.floor(i / SIZE);
        // How much of this pixel each redrawn digit explains.
        const [a, b] = rebuilt.map((image) => image[i] + 0.02);
        const strongest = Math.max(a, b);
        pixels.push({
          column, row, value,
          share: [a / strongest, b / strongest],
          colour: mix(YELLOW, PINK, clamp((b / (a + b) - 0.5) * 2.5 + 0.5)),
          order: clamp((column + row) / (2 * SIZE) + (Math.random() - 0.5) * 0.25),
          lift: 0.04 + Math.random() * 0.14,
        });
      });
      progress = null;
      scene = { pixels, pictures: rebuilt.map((image, k) => tinted(image, COLOURS[k])) };
      play();
    },
  };
})();
