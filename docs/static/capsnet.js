// The capsule network in plain JavaScript, so the web page needs no server.
// It mirrors capsnet/model.py and the image steps in app.py. Used by the
// GitHub Pages version, which build_site.py creates.
(() => {
  const SIZE = 36;
  const CLASSES = 10;

  // Half precision to normal numbers. The weights are stored in 16 bits to halve the download.
  function decodeHalf(halves) {
    const table = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const exponent = (h >> 10) & 31;
      const fraction = h & 1023;
      const value = exponent ? 2 ** (exponent - 15) * (1 + fraction / 1024) : 2 ** -14 * (fraction / 1024);
      table[h] = h >> 15 ? -value : value;
    }
    return Float32Array.from(halves, (h) => table[h]);
  }

  // manifest: {config, tensors: [{name, shape}]}. buffer: every tensor in that order.
  function loadModel(manifest, buffer) {
    const values = decodeHalf(new Uint16Array(buffer));
    const weights = {};
    let start = 0;
    for (const { name, shape } of manifest.tensors) {
      const length = shape.reduce((a, b) => a * b, 1);
      weights[name] = values.subarray(start, start + length);
      start += length;
    }
    if (start !== values.length) throw new Error("The model file is incomplete.");
    return { config: manifest.config, weights };
  }

  function dot(a, aStart, b, length) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
    for (; i + 3 < length; i += 4) {
      s0 += a[aStart + i] * b[i];
      s1 += a[aStart + i + 1] * b[i + 1];
      s2 += a[aStart + i + 2] * b[i + 2];
      s3 += a[aStart + i + 3] * b[i + 3];
    }
    for (; i < length; i++) s0 += a[aStart + i] * b[i];
    return s0 + s1 + s2 + s3;
  }

  function convolve(input, inChannels, size, weight, bias, stride) {
    const kernel = 9;
    const outChannels = bias.length;
    const outSize = Math.floor((size - kernel) / stride) + 1;
    const output = new Float32Array(outChannels * outSize * outSize);
    const patch = new Float32Array(inChannels * kernel * kernel);
    for (let y = 0; y < outSize; y++) {
      for (let x = 0; x < outSize; x++) {
        let p = 0;
        for (let c = 0; c < inChannels; c++) {
          for (let ky = 0; ky < kernel; ky++) {
            const row = (c * size + y * stride + ky) * size + x * stride;
            for (let kx = 0; kx < kernel; kx++) patch[p++] = input[row + kx];
          }
        }
        for (let o = 0; o < outChannels; o++) {
          output[(o * outSize + y) * outSize + x] = bias[o] + dot(weight, o * patch.length, patch, patch.length);
        }
      }
    }
    return { output, outSize };
  }

  // Shrink each run of `dim` numbers to a length below 1, keeping its direction.
  function squash(vectors, dim) {
    for (let start = 0; start < vectors.length; start += dim) {
      let square = 0;
      for (let d = 0; d < dim; d++) square += vectors[start + d] ** 2;
      const scale = square / (1 + square) / Math.sqrt(square + 1e-8);
      for (let d = 0; d < dim; d++) vectors[start + d] *= scale;
    }
    return vectors;
  }

  // Return the ten digit capsules, one after another.
  function forward({ config, weights }, image) {
    const { conv_channels: channels, capsule_types: types, primary_dim: inDim, digit_dim: outDim } = config;
    const strokes = convolve(image, 1, SIZE, weights["conv.weight"], weights["conv.bias"], 1);
    for (let i = 0; i < strokes.output.length; i++) strokes.output[i] = Math.max(0, strokes.output[i]);
    const { output, outSize } = convolve(
      strokes.output, channels, strokes.outSize, weights["primary.conv.weight"], weights["primary.conv.bias"], 2,
    );

    const cells = outSize * outSize;
    const inputs = types * cells;
    const primary = new Float32Array(inputs * inDim);
    for (let t = 0; t < types; t++) {
      for (let d = 0; d < inDim; d++) {
        for (let i = 0; i < cells; i++) {
          primary[(t * cells + i) * inDim + d] = output[(t * inDim + d) * cells + i];
        }
      }
    }
    squash(primary, inDim);

    // Each primary capsule predicts the output of every digit capsule.
    const transform = weights["digits.weight"];
    const votes = new Float32Array(inputs * CLASSES * outDim);
    for (let n = 0; n < inputs; n++) {
      for (let c = 0; c < CLASSES; c++) {
        const vote = (n * CLASSES + c) * outDim;
        for (let i = 0; i < inDim; i++) {
          const u = primary[n * inDim + i];
          const row = vote * inDim + i * outDim;
          for (let j = 0; j < outDim; j++) votes[vote + j] += u * transform[row + j];
        }
      }
    }

    // Dynamic routing: inputs shift their vote to the digits they agree with.
    const logits = new Float32Array(inputs * CLASSES);
    let capsules;
    for (let step = 0; step < config.routing_iterations; step++) {
      capsules = new Float32Array(CLASSES * outDim);
      for (let n = 0; n < inputs; n++) {
        const own = logits.subarray(n * CLASSES, (n + 1) * CLASSES);
        const highest = Math.max(...own);
        let total = 0;
        for (const logit of own) total += Math.exp(logit - highest);
        for (let c = 0; c < CLASSES; c++) {
          const coupling = Math.exp(own[c] - highest) / total;
          const vote = (n * CLASSES + c) * outDim;
          for (let j = 0; j < outDim; j++) capsules[c * outDim + j] += coupling * votes[vote + j];
        }
      }
      squash(capsules, outDim);
      if (step === config.routing_iterations - 1) break;
      for (let n = 0; n < inputs; n++) {
        for (let c = 0; c < CLASSES; c++) {
          const vote = (n * CLASSES + c) * outDim;
          let agreement = 0;
          for (let j = 0; j < outDim; j++) agreement += votes[vote + j] * capsules[c * outDim + j];
          logits[n * CLASSES + c] += agreement;
        }
      }
    }
    return capsules;
  }

  // Draw one digit from its own capsule alone.
  function reconstruct({ config, weights }, capsules, digit) {
    const dim = config.digit_dim;
    let values = new Float32Array(CLASSES * dim);
    values.set(capsules.subarray(digit * dim, (digit + 1) * dim), digit * dim);
    for (const layer of [0, 2, 4]) {
      const weight = weights[`decoder.${layer}.weight`];
      const input = values;
      values = weights[`decoder.${layer}.bias`].map((bias, o) => {
        const sum = bias + dot(weight, o * input.length, input, input.length);
        return layer === 4 ? 1 / (1 + Math.exp(-sum)) : Math.max(0, sum);
      });
    }
    return values;
  }

  // Run the network on one 36 x 36 image with values from 0 to 1.
  function readDigits(model, combined) {
    const capsules = forward(model, combined);
    const dim = model.config.digit_dim;
    const scores = Array.from({ length: CLASSES }, (_, c) =>
      Math.sqrt(capsules.subarray(c * dim, (c + 1) * dim).reduce((sum, v) => sum + v * v, 0)));
    const digits = scores.map((_, c) => c).sort((a, b) => scores[b] - scores[a]).slice(0, 2);
    return { combined, scores, digits, rebuilt: digits.map((digit) => reconstruct(model, capsules, digit)) };
  }

  // Python's round(): halves go to the even number.
  function roundEven(value) {
    const floor = Math.floor(value);
    if (value - floor !== 0.5) return Math.round(value);
    return floor % 2 === 0 ? floor : floor + 1;
  }

  // Pillow's Lanczos resize for one direction, with the same whole-number rounding.
  function resizeRows(pixels, width, height, newWidth) {
    const sinc = (x) => (x === 0 ? 1 : Math.sin(x * Math.PI) / (x * Math.PI));
    const lanczos = (x) => (x >= -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0);
    const scale = width / newWidth;
    const filterScale = Math.max(scale, 1);
    const support = 3 * filterScale;
    const output = new Uint8Array(newWidth * height);
    for (let x = 0; x < newWidth; x++) {
      const centre = (x + 0.5) * scale;
      const from = Math.max(0, Math.trunc(centre - support + 0.5));
      const to = Math.min(width, Math.trunc(centre + support + 0.5));
      const raw = [];
      for (let i = from; i < to; i++) raw.push(lanczos((i - centre + 0.5) / filterScale));
      const total = raw.reduce((a, b) => a + b, 0);
      const factors = raw.map((w) => Math.trunc((w / total) * 2 ** 22 + (w / total < 0 ? -0.5 : 0.5)));
      for (let y = 0; y < height; y++) {
        let sum = 2 ** 21;
        for (let i = from; i < to; i++) sum += pixels[y * width + i] * factors[i - from];
        output[y * newWidth + x] = Math.min(255, Math.max(0, Math.floor(sum / 2 ** 22)));
      }
    }
    return output;
  }

  function transpose(pixels, width, height) {
    const output = new Uint8Array(pixels.length);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) output[x * height + y] = pixels[y * width + x];
    }
    return output;
  }

  // Turn a drawing (brightness from 0 to 255, white on black) into a 28 x 28
  // digit laid out like MNIST: scaled to fit 20 x 20 and centred by its mass.
  function prepareDrawing(pixels, width, height) {
    let left = width, top = height, right = 0, bottom = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (pixels[y * width + x] > 25) {
          left = Math.min(left, x);
          right = Math.max(right, x + 1);
          top = Math.min(top, y);
          bottom = Math.max(bottom, y + 1);
        }
      }
    }
    if (right === 0) throw new Error("Draw a digit in both boxes first.");
    const w = right - left, h = bottom - top;
    let small = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) small[y * w + x] = pixels[(top + y) * width + left + x];
    }
    const scale = 20 / Math.max(w, h);
    const newW = Math.max(1, roundEven(w * scale)), newH = Math.max(1, roundEven(h * scale));
    const resizeWidth = (height) => {
      if (newW !== w) small = resizeRows(small, w, height, newW);
    };
    const resizeHeight = (width) => {
      if (newH !== h) small = transpose(resizeRows(transpose(small, width, h), h, width, newH), newH, width);
    };
    // Pillow 13 starts with the height when that shrinks far more than the width.
    if (h > newH && h - newH > (w - newW) * 2) {
      resizeHeight(w);
      resizeWidth(newH);
    } else {
      resizeWidth(h);
      resizeHeight(newW);
    }

    let mass = 0, massX = 0, massY = 0;
    small.forEach((value, i) => {
      mass += value;
      massX += value * (i % newW);
      massY += value * Math.floor(i / newW);
    });
    const offset = (centre, side) => Math.min(Math.max(roundEven(13.5 - centre), 0), 28 - side);
    const dx = offset(massX / mass, newW), dy = offset(massY / mass, newH);
    const digit = new Float32Array(28 * 28);
    small.forEach((value, i) => {
      digit[(dy + Math.floor(i / newW)) * 28 + dx + (i % newW)] = value / 255;
    });
    return digit;
  }

  // Overlap 28 x 28 digits on the 36 x 36 canvas, each at its own [x, y] from 0 to 8.
  function overlap(digits, positions) {
    const canvas = new Float32Array(SIZE * SIZE);
    digits.forEach((digit, k) => {
      const [dx, dy] = positions[k];
      digit.forEach((value, i) => {
        canvas[(dy + Math.floor(i / 28)) * SIZE + dx + (i % 28)] += value;
      });
    });
    return canvas.map((value) => Math.min(value, 1));
  }

  globalThis.CapsNet = { SIZE, loadModel, readDigits, prepareDrawing, overlap };
})();
