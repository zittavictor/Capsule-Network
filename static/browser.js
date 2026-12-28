// Answers the page's requests inside the browser instead of asking app.py.
// Only the GitHub Pages version loads this file.
(() => {
  const { SIZE, loadModel, readDigits, prepareDrawing, overlap } = globalThis.CapsNet;

  async function download(path) {
    const response = await fetch(path);
    if (!response.ok) throw new Error("The network could not be downloaded. Reload the page to try again.");
    return response;
  }

  // Reads a file piece by piece, so that the page can show how much has arrived.
  async function downloadBytes(path, onBytes) {
    const reader = (await download(path)).body.getReader();
    const pieces = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      pieces.push(value);
      onBytes(value.length);
    }
    return new Blob(pieces).arrayBuffer();
  }

  let ready;
  let onProgress = () => {};
  async function loadFiles() {
    const [manifest, labels] = await Promise.all(
      ["model/model.json", "samples/labels.json"].map((path) => download(path).then((r) => r.json())),
    );
    // The server may compress the files, so work out their real size from what they hold.
    const numbers = manifest.tensors.reduce((sum, { shape }) => sum + shape.reduce((a, b) => a * b, 1), 0);
    const total = numbers * 2 + labels.length * SIZE * SIZE;
    let received = 0;
    const count = (bytes) => {
      received += bytes;
      onProgress(received, total);
    };
    const [weights, images] = await Promise.all(
      ["model/weights.bin", "samples/images.bin"].map((path) => downloadBytes(path, count)),
    );
    return { model: loadModel(manifest, weights), labels, images: new Uint8Array(images) };
  }
  function load() {
    ready ??= loadFiles().catch((error) => {
      ready = undefined; // so that the next press tries again
      throw error;
    });
    return ready;
  }

  function toDataUrl(image) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = SIZE;
    const ctx = canvas.getContext("2d");
    const pixels = ctx.createImageData(SIZE, SIZE);
    image.forEach((value, i) => {
      pixels.data.fill(Math.round(value * 255), i * 4, i * 4 + 3);
      pixels.data[i * 4 + 3] = 255;
    });
    ctx.putImageData(pixels, 0, 0);
    return canvas.toDataURL();
  }

  function read(model, combined) {
    const result = readDigits(model, combined);
    return { ...result, combined: toDataUrl(combined), rebuilt: result.rebuilt.map(toDataUrl) };
  }

  function drawnDigit(pad) {
    const { data } = pad.getContext("2d").getImageData(0, 0, pad.width, pad.height);
    const brightness = Uint8Array.from({ length: pad.width * pad.height }, (_, i) => data[i * 4]);
    return prepareDrawing(brightness, pad.width, pad.height);
  }

  const randomPosition = () => [0, 0].map(() => Math.floor(Math.random() * 9));

  globalThis.browserReader = {
    set onProgress(listener) { onProgress = listener; },
    async sample() {
      const { model, labels, images } = await load();
      const pick = Math.floor(Math.random() * labels.length);
      const pixels = images.subarray(pick * SIZE * SIZE, (pick + 1) * SIZE * SIZE);
      return { ...read(model, Float32Array.from(pixels, (p) => p / 255)), truth: labels[pick] };
    },
    async drawing(pads) {
      const digits = pads.map(drawnDigit);
      const { model } = await load();
      return read(model, overlap(digits, digits.map(randomPosition)));
    },
  };
})();
