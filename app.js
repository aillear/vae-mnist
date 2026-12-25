// Local HTML files cannot fetch sibling JSON in most browsers. Load the same
// data as a classic script only when the viewer opens the extracted file.
const localData = location.protocol === 'file:' ? new Promise((resolve, reject) => {
  const script = document.createElement('script');
  script.src = 'assets/offline.js';
  script.onload = () => resolve(window.vaeData);
  script.onerror = () => reject(new Error('Could not load assets/offline.js'));
  document.head.append(script);
}) : null;

async function readAsset(name) {
  if (localData) return (await localData)[name];
  const response = await fetch(`assets/${name}.json`);
  if (!response.ok) throw new Error(`${name}.json returned ${response.status}`);
  return response.json();
}

const frames = Array.from({ length: 12 }, (_, index) => `assets/interpolation_frames/frame-${String(index).padStart(2, '0')}.png`);
const slider = document.querySelector('#frame-slider');
const image = document.querySelector('#interpolation-image');
const canvas = document.querySelector('#interpolation-canvas');
const canvasContext = canvas.getContext('2d');
const label = document.querySelector('#frame-label');
const inferenceStatus = document.querySelector('#inference-status');
const startDigitSelect = document.querySelector('#start-digit');
const endDigitSelect = document.querySelector('#end-digit');
const startSummary = document.querySelector('#start-summary');
const endSummary = document.querySelector('#end-summary');
const interpolationCaption = document.querySelector('#interpolation-caption');
const latentVisual = document.querySelector('#latent-visual');
const startNameLabel = document.querySelector('#start-name');
const endNameLabel = document.querySelector('#end-name');
const mapStartMode = document.querySelector('#map-start-mode');
const mapEndMode = document.querySelector('#map-end-mode');
const mapPointStatus = document.querySelector('#map-point-status');
const endpointControls = document.querySelector('.endpoint-controls');
const resetDigitEndpoints = document.querySelector('#reset-digit-endpoints');
const latentRoute = document.querySelector('#latent-route');
const latentRouteShadow = document.querySelector('#latent-route-shadow');
const latentStart = document.querySelector('#latent-start');
const latentEnd = document.querySelector('#latent-end');
const latentCurrent = document.querySelector('#latent-current');
const latentStartLabel = document.querySelector('#latent-start-label');
const latentEndLabel = document.querySelector('#latent-end-label');
let latentPath = null;
let activePath = null;
let decoder = null;
let mapPointMode = 'start';
let manualStartLatent = null;
let manualEndLatent = null;

function decodeFloat32(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return new Float32Array(bytes.buffer);
}

function loadDecoderWeights(payload) {
  return {
    fc1Weight: decodeFloat32(payload.fc1_weight.base64),
    fc1Bias: decodeFloat32(payload.fc1_bias.base64),
    fc2Weight: decodeFloat32(payload.fc2_weight.base64),
    fc2Bias: decodeFloat32(payload.fc2_bias.base64),
  };
}

function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

function renderDecodedLatent(z) {
  if (!decoder) return false;
  const hidden = new Float32Array(400);
  for (let row = 0; row < 400; row += 1) {
    const offset = row * 2;
    hidden[row] = Math.max(
      0,
      decoder.fc1Bias[row] + decoder.fc1Weight[offset] * z[0] + decoder.fc1Weight[offset + 1] * z[1],
    );
  }
  const imageData = canvasContext.createImageData(28, 28);
  for (let pixel = 0; pixel < 784; pixel += 1) {
    const offset = pixel * 400;
    let value = decoder.fc2Bias[pixel];
    for (let hiddenIndex = 0; hiddenIndex < 400; hiddenIndex += 1) {
      value += decoder.fc2Weight[offset + hiddenIndex] * hidden[hiddenIndex];
    }
    const intensity = Math.round(sigmoid(value) * 255);
    const rgbaOffset = pixel * 4;
    imageData.data[rgbaOffset] = intensity;
    imageData.data[rgbaOffset + 1] = intensity;
    imageData.data[rgbaOffset + 2] = intensity;
    imageData.data[rgbaOffset + 3] = 255;
  }
  canvasContext.putImageData(imageData, 0, 0);
  canvas.hidden = false;
  image.hidden = true;
  return true;
}

function setCirclePosition(circle, point) {
  if (!circle || !point) return;
  circle.setAttribute('cx', point.x);
  circle.setAttribute('cy', point.y);
}

function latentToPixel(latent) {
  const { canvas: canvasSize, plot } = latentPath;
  const x = plot.margin + (latent[0] - plot.x_min) / (plot.x_max - plot.x_min) * (canvasSize.width - 2 * plot.margin);
  const y = canvasSize.height - plot.margin - (latent[1] - plot.y_min) / (plot.y_max - plot.y_min) * (canvasSize.height - 2 * plot.margin);
  return { x, y };
}

function buildPathFromLatents(startLatent, endLatent, startName, endName, isManual = false) {
  const framesLatent = Array.from({ length: frames.length }, (_, index) => {
    const alpha = index / (frames.length - 1);
    return startLatent.map((value, dimension) => (
      (1 - alpha) * value + alpha * endLatent[dimension]
    ));
  });
  return {
    start_name: startName,
    end_name: endName,
    is_manual: isManual,
    start_latent: startLatent,
    end_latent: endLatent,
    start: latentToPixel(startLatent),
    end: latentToPixel(endLatent),
    frames: framesLatent.map(latentToPixel),
  };
}

function buildPath(startLabel, endLabel) {
  const examples = latentPath?.digit_examples;
  const startExample = examples?.[String(startLabel)];
  const endExample = examples?.[String(endLabel)];
  if (!startExample || !endExample) return null;
  return buildPathFromLatents(
    startExample.latent,
    endExample.latent,
    `Digit ${startLabel}`,
    `Digit ${endLabel}`,
  );
}

function updateEndpointText() {
  if (!activePath) return;
  const { start_name: startName, end_name: endName, is_manual: manual } = activePath;
  const formatPoint = vector => `(${vector[0].toFixed(2)}, ${vector[1].toFixed(2)})`;
  startNameLabel.textContent = `A · ${startName}`;
  endNameLabel.textContent = `B · ${endName}`;
  startSummary.textContent = formatPoint(activePath.start_latent);
  endSummary.textContent = formatPoint(activePath.end_latent);
  endpointControls.hidden = manual || !decoder;
  resetDigitEndpoints.hidden = !manual;
  interpolationCaption.textContent = manual
    ? 'A and B are coordinates on the map. The decoder draws a digit at each point along the line. Choose “Use digits” to return to the selected test images.'
    : `The path runs from ${startName.toLowerCase()} to ${endName.toLowerCase()}. For each digit we chose the test image with the lowest reconstruction error at its encoded mean.`;
  latentVisual.setAttribute('aria-label', `MNIST latent space. A is ${startName.toLowerCase()} at ${startSummary.textContent}. B is ${endName.toLowerCase()} at ${endSummary.textContent}.`);
}

function placeLabel(element, point, name, isEnd, close) {
  const right = point.x > latentPath.canvas.width - 140;
  element.setAttribute('text-anchor', right ? 'end' : 'start');
  element.setAttribute('x', point.x + (right ? -18 : 18));
  element.setAttribute('y', point.y + (close && isEnd ? 32 : -16));
  const digit = name.startsWith('Digit ') ? ' · ' + name.slice(6) : '';
  element.textContent = (isEnd ? 'B' : 'A') + digit;
}

function updateLatentPath(index) {
  if (!activePath) return;
  const { start, end, frames: pathFrames } = activePath;
  [latentStart, latentEnd].forEach((circle, i) => setCirclePosition(circle, i === 0 ? start : end));
  [latentRoute, latentRouteShadow].forEach(line => {
    if (!line) return;
    line.setAttribute('x1', start.x);
    line.setAttribute('y1', start.y);
    line.setAttribute('x2', end.x);
    line.setAttribute('y2', end.y);
  });
  setCirclePosition(latentCurrent, pathFrames[index] || pathFrames[0]);
  const close = Math.abs(start.x - end.x) < 160 && Math.abs(start.y - end.y) < 44;
  placeLabel(latentStartLabel, start, activePath.start_name, false, close);
  placeLabel(latentEndLabel, end, activePath.end_name, true, close);
}

function updateFrame() {
  const index = Number(slider.value);
  slider.setAttribute('aria-valuetext', `Frame ${index + 1} of ${frames.length}`);
  label.textContent = `${index + 1} / ${frames.length}`;
  const canDecode = decoder && activePath?.start_latent && activePath?.end_latent;
  if (canDecode) {
    const alpha = index / (frames.length - 1);
    const z = activePath.start_latent.map((value, dimension) => (
      (1 - alpha) * value + alpha * activePath.end_latent[dimension]
    ));
    renderDecodedLatent(z);
  } else {
    image.src = frames[index];
    canvas.hidden = true;
    image.hidden = false;
  }
  updateLatentPath(index);
}
slider.addEventListener('input', updateFrame);

function setActiveEndpoints(startLabel, endLabel) {
  const nextPath = buildPath(startLabel, endLabel);
  if (!nextPath) return;
  manualStartLatent = null;
  manualEndLatent = null;
  activePath = nextPath;
  startDigitSelect.value = String(startLabel);
  endDigitSelect.value = String(endLabel);
  setMapMode('start', 'Click the map to place point A.');
  updateEndpointText();
  updateFrame();
}

function pixelToLatent(event) {
  if (!latentPath?.plot) return null;
  const rect = latentVisual.getBoundingClientRect();
  const pixelX = ((event.clientX - rect.left) / rect.width) * latentPath.canvas.width;
  const pixelY = ((event.clientY - rect.top) / rect.height) * latentPath.canvas.height;
  const { plot, canvas: canvasSize } = latentPath;
  // Ignore the title and color key outside the plotting area.
  if (pixelX < plot.margin || pixelY < plot.margin ||
      pixelX > canvasSize.width - plot.margin || pixelY > canvasSize.height - plot.margin) return null;
  return [
    plot.x_min + ((pixelX - plot.margin) / (canvasSize.width - 2 * plot.margin)) * (plot.x_max - plot.x_min),
    plot.y_min + ((canvasSize.height - plot.margin - pixelY) / (canvasSize.height - 2 * plot.margin)) * (plot.y_max - plot.y_min),
  ];
}

function setManualMapPoint(latent) {
  if (!latent || !activePath || !decoder) return;
  if (mapPointMode === 'start') {
    manualStartLatent = latent;
    setMapMode('end', 'Start set. Click the map to place point B.');
  } else {
    manualEndLatent = latent;
    mapPointStatus.textContent = 'End set. Move the slider to explore the path.';
  }
  activePath = buildPathFromLatents(
    manualStartLatent || activePath.start_latent,
    manualEndLatent || activePath.end_latent,
    manualStartLatent ? 'Custom start' : activePath.start_name,
    manualEndLatent ? 'Custom end' : activePath.end_name,
    true,
  );
  updateEndpointText();
  updateFrame();
}

function setMapMode(mode, statusText = '') {
  mapPointMode = mode;
  mapStartMode.classList.toggle('active', mode === 'start');
  mapEndMode.classList.toggle('active', mode === 'end');
  mapStartMode.setAttribute('aria-pressed', String(mode === 'start'));
  mapEndMode.setAttribute('aria-pressed', String(mode === 'end'));
  if (statusText) mapPointStatus.textContent = statusText;
}

startDigitSelect.addEventListener('change', () => setActiveEndpoints(startDigitSelect.value, endDigitSelect.value));
endDigitSelect.addEventListener('change', () => setActiveEndpoints(startDigitSelect.value, endDigitSelect.value));
resetDigitEndpoints.addEventListener('click', () => {
  setActiveEndpoints(startDigitSelect.value, endDigitSelect.value);
});
mapStartMode.addEventListener('click', () => setMapMode('start', 'Click the map to place point A.'));
mapEndMode.addEventListener('click', () => setMapMode('end', 'Click the map to place point B.'));
latentVisual.addEventListener('click', event => setManualMapPoint(pixelToLatent(event)));

async function startDecoder() {
  const [path, weights] = await Promise.allSettled([readAsset('latent_path'), readAsset('decoder_weights')]);
  if (path.status === 'fulfilled') {
    latentPath = path.value;
    activePath = buildPath(latentPath.start_label, latentPath.end_label);
  }
  if (activePath && weights.status === 'fulfilled') {
    try {
      decoder = loadDecoderWeights(weights.value);
    } catch (error) {
      console.warn('Could not read the decoder weights.', error);
    }
  }
  if (decoder) {
    inferenceStatus.textContent = 'Live decoder';
    [startDigitSelect, endDigitSelect, mapStartMode, mapEndMode].forEach(control => { control.disabled = false; });
    latentVisual.classList.add('interactive');
    setMapMode('start', 'Click the map to place point A.');
  } else {
    inferenceStatus.textContent = 'Saved frames';
    mapPointStatus.textContent = 'Live model unavailable. Use the slider to play the saved 7 to 2 sequence.';
    endpointControls.hidden = true;
    mapStartMode.hidden = mapEndMode.hidden = true;
    if (!activePath) {
      document.querySelector('.endpoint-summary').hidden = true;
      document.querySelector('.latent-path-legend').hidden = true;
      document.querySelector('#latent-overlay').style.display = 'none';
      latentVisual.setAttribute('aria-label', 'MNIST latent space colored by digit');
      document.querySelector('#latent-path-caption').textContent = 'The colors show the digit labels for MNIST test images. Path coordinates are unavailable.';
    }
  }
  updateEndpointText();
  updateFrame();
}
startDecoder();

const strip = document.querySelector('#metric-strip');
readAsset('metrics').then(metrics => {
  const maximum = Math.max(...metrics.map(item => item.loss));
  metrics.forEach(item => {
    const bar = document.createElement('div');
    bar.className = 'metric-bar';
    bar.style.height = `${100 * item.loss / maximum}%`;
    bar.title = `Epoch ${item.epoch}, loss ${item.loss.toFixed(2)}`;
    bar.setAttribute('role', 'img');
    bar.setAttribute('aria-label', bar.title);
    bar.innerHTML = `<b>${item.loss.toFixed(1)}</b><span>${item.epoch}</span>`;
    strip.appendChild(bar);
  });
}).catch(() => { strip.textContent = 'Training data unavailable.'; });

const resultBody = document.querySelector('#ablation-body');
readAsset('evaluation').then(rows => {
  resultBody.innerHTML = rows.map(row => {
    // The original test_mse field is summed over pixels and averaged over images.
    return `<tr><td>${row.latent_dim}</td><td>${row.epochs}</td><td>${row.beta.toFixed(1)}</td><td>${row.test_recon_bce.toFixed(2)}</td><td>${row.test_mse.toFixed(2)}</td></tr>`;
  }).join('');
}).catch(() => { resultBody.innerHTML = '<tr><td colspan="5">Experiment data unavailable.</td></tr>'; });

// A step-by-step canvas explanation of how one image travels through the VAE.
const principleCanvas = document.querySelector('#principle-canvas');
if (principleCanvas) {
  const principleContext = principleCanvas.getContext('2d');
  const principleSlider = document.querySelector('#principle-slider');
  const principleStepLabel = document.querySelector('#principle-step-label');
  const principlePlayStatus = document.querySelector('#principle-play-status');
  const principleTitle = document.querySelector('#principle-title');
  const principleDescription = document.querySelector('#principle-description');
  const principleMath = document.querySelector('#principle-math');
  const principlePlay = document.querySelector('#principle-play');
  const principlePrev = document.querySelector('#principle-prev');
  const principleNext = document.querySelector('#principle-next');
  const principleDots = document.querySelector('#principle-dots');
  const principleInput = new Image();
  const principleReconstruction = new Image();
  let principlePixels = null;
  let example = null;
  const pair = values => '(' + values.map(v => v.toFixed(3).replace('-', '−')).join(', ') + ')';
  let principleStep = 0;
  let principleProgress = 1;
  let principlePlaying = false;
  let principleAnimating = false;
  let principleAnimationStart = 0;
  let principleTimer = null;

  const principleSteps = [
    {
      title: 'Start with a digit',
      description: 'This handwritten 7 comes from the MNIST test set. Each square holds one grayscale value.',
      math: 'Input x · 28 × 28 grayscale image',
    },
    {
      title: 'Read the pixels',
      description: 'Read each row from left to right. A black pixel has intensity 0, a white pixel has intensity 1, and gray values lie in between.',
      math: '28 rows × 28 columns = 784 pixels',
    },
    {
      title: 'Flatten the image',
      description: 'Append one row at a time to the right end of the vector. Earlier entries slide left to make room. All 784 values stay in order.',
      math: 'x = [x₁, x₂, …, x₇₈₄]ᵀ',
    },
    {
      title: 'Find stroke patterns',
      description: 'Each of 400 hidden units combines the pixels using learned weights. ReLU sets negative responses to zero. The same weights process every image.',
      math: 'x ∈ ℝ⁷⁸⁴\nh = ReLU(W₁x + b₁)',
    },
    {
      title: 'Locate the digit',
      description: 'Two linear layers read h. One predicts the center μ. The other predicts log variance, which we convert to the spread σ along each axis.',
      math: 'σ = exp(½ log σ²)',
    },
    {
      title: 'Sample a point',
      description: 'We fix one noise vector ε so you can repeat the calculation. Multiply each component by its spread σ, then add the center μ to get z.',
      math: 'z = μ + σ ⊙ ε',
    },
    {
      title: 'Predict the pixels',
      description: 'The decoder expands z into 400 hidden features. A sigmoid turns its 784 outputs into pixel values between 0 and 1.',
      math: 'z ∈ ℝ² → 400 features → 784 pixels',
    },
    {
      title: 'Compare the images',
      description: 'Arrange the predictions in 28 rows. The reconstructed 7 has softer edges. During training, the reconstruction loss penalizes differences at each pixel.',
      math: 'x̂ = decoder(z)\nx̂ ≈ x',
    },
  ];

  principleSteps.forEach((step, index) => {
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.className = 'principle-dot';
    dot.setAttribute('aria-label', `Step ${index + 1}. ${step.title}`);
    dot.title = step.title;
    dot.addEventListener('click', () => selectStep(index));
    principleDots.appendChild(dot);
  });

  function pClamp(value, low = 0, high = 1) {
    return Math.max(low, Math.min(high, value));
  }

  function pRoundRect(x, y, width, height, radius, fill, stroke = null) {
    principleContext.beginPath();
    principleContext.roundRect(x, y, width, height, radius);
    if (fill) {
      principleContext.fillStyle = fill;
      principleContext.fill();
    }
    if (stroke) {
      principleContext.strokeStyle = stroke;
      principleContext.stroke();
    }
  }

  function pText(text, x, y, options = {}) {
    principleContext.save();
    principleContext.fillStyle = options.color || '#edf3ef';
    principleContext.font = options.font || '600 22px "Segoe UI", sans-serif';
    principleContext.textAlign = options.align || 'left';
    principleContext.textBaseline = options.baseline || 'middle';
    principleContext.fillText(text, x, y);
    principleContext.restore();
  }

  function pArrow(x1, y1, x2, y2, color = '#f0a17f') {
    const angle = Math.atan2(y2 - y1, x2 - x1);
    principleContext.save();
    principleContext.strokeStyle = color;
    principleContext.fillStyle = color;
    principleContext.lineWidth = 3;
    principleContext.beginPath();
    principleContext.moveTo(x1, y1);
    principleContext.lineTo(x2, y2);
    principleContext.stroke();
    principleContext.beginPath();
    principleContext.moveTo(x2, y2);
    principleContext.lineTo(x2 - 13 * Math.cos(angle - Math.PI / 6), y2 - 13 * Math.sin(angle - Math.PI / 6));
    principleContext.lineTo(x2 - 13 * Math.cos(angle + Math.PI / 6), y2 - 13 * Math.sin(angle + Math.PI / 6));
    principleContext.closePath();
    principleContext.fill();
    principleContext.restore();
  }

  function drawImageCard(img, x, y, size, labelText) {
    principleContext.save();
    principleContext.imageSmoothingEnabled = false;
    principleContext.fillStyle = '#f4f7f3';
    principleContext.fillRect(x - 10, y - 10, size + 20, size + 20);
    if (img.complete && img.naturalWidth) principleContext.drawImage(img, x, y, size, size);
    principleContext.strokeStyle = 'rgba(255,255,255,.5)';
    principleContext.strokeRect(x, y, size, size);
    principleContext.restore();
    pText(labelText, x + size / 2, y + size + 28, { align: 'center', color: '#b7c6c0', font: '600 22px "Segoe UI", sans-serif' });
  }

  function drawPixelGrid(x, y, size, reveal) {
    const cell = size / 28;
    const count = Math.floor(pClamp(reveal) * 784);
    principleContext.save();
    principleContext.fillStyle = '#f4f7f3';
    principleContext.fillRect(x - 7, y - 7, size + 14, size + 14);
    for (let index = 0; index < count; index += 1) {
      const row = Math.floor(index / 28);
      const column = index % 28;
      const value = principlePixels ? principlePixels[index] : 0;
      principleContext.fillStyle = `rgb(${Math.round(value * 255)}, ${Math.round(value * 255)}, ${Math.round(value * 255)})`;
      principleContext.fillRect(x + column * cell, y + row * cell, cell + .4, cell + .4);
    }
    principleContext.strokeStyle = 'rgba(20,33,31,.18)';
    principleContext.lineWidth = .5;
    for (let index = 0; index <= 28; index += 1) {
      principleContext.beginPath();
      principleContext.moveTo(x + index * cell, y);
      principleContext.lineTo(x + index * cell, y + size);
      principleContext.stroke();
      principleContext.beginPath();
      principleContext.moveTo(x, y + index * cell);
      principleContext.lineTo(x + size, y + index * cell);
      principleContext.stroke();
    }
    principleContext.restore();
  }

  function drawSourceGridWithRow(x, y, size, currentIndex) {
    const cell = size / 28;
    const currentRow = Math.floor(currentIndex / 28);
    const currentColumn = currentIndex % 28;
    principleContext.save();
    principleContext.fillStyle = '#f4f7f3';
    principleContext.fillRect(x - 7, y - 7, size + 14, size + 14);
    for (let index = 0; index < 784; index += 1) {
      const row = Math.floor(index / 28);
      const column = index % 28;
      const value = principlePixels ? principlePixels[index] : 0;
      principleContext.fillStyle = `rgb(${Math.round(value * 255)}, ${Math.round(value * 255)}, ${Math.round(value * 255)})`;
      principleContext.fillRect(x + column * cell, y + row * cell, cell + .4, cell + .4);
    }
    principleContext.fillStyle = 'rgba(23,108,103,.18)';
    principleContext.fillRect(x, y, size, currentRow * cell);
    principleContext.fillStyle = 'rgba(240,161,127,.64)';
    principleContext.fillRect(x, y + currentRow * cell, size, cell);
    principleContext.fillStyle = '#d96c43';
    principleContext.fillRect(x + currentColumn * cell, y + currentRow * cell, cell + .6, cell + .6);
    principleContext.strokeStyle = 'rgba(20,33,31,.18)';
    principleContext.lineWidth = .5;
    for (let index = 0; index <= 28; index += 1) {
      principleContext.beginPath(); principleContext.moveTo(x + index * cell, y); principleContext.lineTo(x + index * cell, y + size); principleContext.stroke();
      principleContext.beginPath(); principleContext.moveTo(x, y + index * cell); principleContext.lineTo(x + size, y + index * cell); principleContext.stroke();
    }
    principleContext.restore();
  }

  function drawFixedWidthVector(x, y, width, rowProgress, sourceRow) {
    const pixelWidth = 190 / 28;
    const pixelHeight = pixelWidth;
    const rowWidth = pixelWidth * 28;
    const rightEdge = x + width;
    const completeRows = Math.min(28, Math.floor(rowProgress));
    const rowPhase = completeRows < 28 ? rowProgress - completeRows : 1;
    const committedCount = completeRows * 28;
    const vectorShift = completeRows < 28 ? rowPhase * rowWidth : 0;
    principleContext.save();
    principleContext.fillStyle = '#f4f7f3';
    principleContext.fillRect(x - 8, y - 8, width + 16, pixelHeight + 16);
    principleContext.beginPath();
    principleContext.rect(x, y, width, pixelHeight);
    principleContext.clip();
    for (let index = 0; index < committedCount; index += 1) {
      const cellX = rightEdge - committedCount * pixelWidth + index * pixelWidth - vectorShift;
      if (cellX + pixelWidth < x || cellX > rightEdge) continue;
      const value = principlePixels ? principlePixels[index] : 0;
      principleContext.fillStyle = `rgb(${Math.round(value * 255)}, ${Math.round(value * 255)}, ${Math.round(value * 255)})`;
      principleContext.fillRect(cellX, y, pixelWidth + .5, pixelHeight + .5);
    }
    const fade = principleContext.createLinearGradient(x, 0, x + width * .18, 0);
    fade.addColorStop(0, 'rgba(244,247,243,1)');
    fade.addColorStop(1, 'rgba(244,247,243,0)');
    principleContext.fillStyle = fade;
    principleContext.fillRect(x, y, width * .18, pixelHeight);
    principleContext.restore();

    if (completeRows < 28 && principlePixels) {
      const sourceCell = 190 / 28;
      const startPoint = { x: 280, y: 105 + sourceRow * sourceCell + sourceCell / 2 };
      const controlPoint = { x: 330, y: 48 };
      // The old vector makes room by moving left. The incoming row always
      // lands in the rightmost row-sized slot, so its right edge stays on the
      // fixed boundary throughout the completed animation.
      const currentLeft = rightEdge - rowWidth;
      const endPoint = { x: currentLeft, y: y + pixelHeight / 2 };
      const inverse = 1 - rowPhase;
      const movingX = inverse * inverse * startPoint.x + 2 * inverse * rowPhase * controlPoint.x + rowPhase * rowPhase * endPoint.x;
      const movingY = inverse * inverse * startPoint.y + 2 * inverse * rowPhase * controlPoint.y + rowPhase * rowPhase * endPoint.y;
      const rowStart = completeRows * 28;
      principleContext.save();
      principleContext.fillStyle = '#f4f7f3';
      principleContext.fillRect(movingX - 4, movingY - pixelHeight / 2 - 4, 190 + 8, pixelHeight + 8);
      for (let column = 0; column < 28; column += 1) {
        const value = principlePixels[rowStart + column];
        principleContext.fillStyle = `rgb(${Math.round(value * 255)}, ${Math.round(value * 255)}, ${Math.round(value * 255)})`;
        principleContext.fillRect(movingX + column * pixelWidth, movingY - pixelHeight / 2, pixelWidth + .5, pixelHeight);
      }
      principleContext.strokeStyle = 'rgba(20,33,31,.22)';
      principleContext.lineWidth = .5;
      for (let column = 0; column <= 28; column += 1) {
        principleContext.beginPath();
        principleContext.moveTo(movingX + column * pixelWidth, movingY - pixelHeight / 2);
        principleContext.lineTo(movingX + column * pixelWidth, movingY + pixelHeight / 2);
        principleContext.stroke();
      }
      principleContext.restore();
    }
    principleContext.save();
    principleContext.strokeStyle = '#07110f';
    principleContext.lineWidth = 3;
    principleContext.beginPath();
    principleContext.moveTo(rightEdge, y - 12);
    principleContext.lineTo(rightEdge, y + pixelHeight + 12);
    principleContext.stroke();
    principleContext.restore();
    pText(`${completeRows} / 28 rows joined`, x + width / 2, y + 52, { color: '#ffd9c7', font: '700 22px Consolas, monospace', align: 'center' });
    pText(committedCount ? `x[1 … ${committedCount}]` : 'x = [ ]', x + width / 2, y + 78, { color: '#a8bbb4', font: '600 20px Consolas, monospace', align: 'center' });
  }

  function drawNetwork(layerCounts, labels, progress) {
    const layerX = [145, 450, 755];
    const maxNodes = Math.max(...layerCounts);
    const nodePositions = layerCounts.map((count, layerIndex) => Array.from({ length: count }, (_, index) => ({
      x: layerX[layerIndex],
      y: 215 + (index - (count - 1) / 2) * Math.min(30, 280 / count),
    })));
    principleContext.save();
    principleContext.lineWidth = 1;
    for (let layerIndex = 0; layerIndex < nodePositions.length - 1; layerIndex += 1) {
      nodePositions[layerIndex].forEach(start => nodePositions[layerIndex + 1].forEach(end => {
        principleContext.strokeStyle = `rgba(240,161,127,${.08 + .28 * progress})`;
        principleContext.beginPath();
        principleContext.moveTo(start.x, start.y);
        principleContext.lineTo(end.x, end.y);
        principleContext.stroke();
      }));
    }
    nodePositions.forEach((nodes, layerIndex) => nodes.forEach((node, nodeIndex) => {
      principleContext.fillStyle = layerIndex === 1 ? '#f0a17f' : '#72b8a9';
      principleContext.globalAlpha = .35 + .65 * pClamp(progress + nodeIndex / Math.max(maxNodes, 1) * .25);
      principleContext.beginPath();
      principleContext.arc(node.x, node.y, layerIndex === 1 ? 7 : 8, 0, Math.PI * 2);
      principleContext.fill();
    }));
    principleContext.globalAlpha = 1;
    labels.forEach((labelText, index) => pText(labelText, layerX[index], 390, { align: 'center', color: '#b7c6c0', font: '700 22px Consolas, monospace' }));
    principleContext.restore();
  }

  function drawCoordinatePlane(showSample = false) {
    if (!example) return;
    const x = 94, y = 61, width = 340, height = 280;
    // Magnify the neighborhood of the encoded mean. Both axes have the same scale.
    const cx = x + width / 2, cy = y + height / 2, scale = 670;
    const ctx = principleContext;
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,.16)';
    for (let i = -2; i <= 2; i++) {
      ctx.beginPath();
      ctx.moveTo(cx + i * 67, y); ctx.lineTo(cx + i * 67, y + height);
      ctx.moveTo(x, cy + i * 67); ctx.lineTo(x + width, cy + i * 67);
      ctx.stroke();
    }
    for (const level of [1, 2]) {
      ctx.beginPath();
      ctx.ellipse(cx, cy, example.sigma[0] * scale * level, example.sigma[1] * scale * level, 0, 0, Math.PI * 2);
      ctx.setLineDash([7, 6]);
      ctx.strokeStyle = 'rgba(240,161,127,.75)';
      ctx.fillStyle = 'rgba(240,161,127,.07)';
      ctx.fill(); ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.fillStyle = '#f0a17f';
    ctx.beginPath(); ctx.arc(cx, cy, 9, 0, Math.PI * 2); ctx.fill();
    if (showSample) {
      const sx = cx + scale * (example.sample[0] - example.mean[0]);
      const sy = cy - scale * (example.sample[1] - example.mean[1]);
      pArrow(cx, cy, sx, sy, '#72b8a9');
      ctx.fillStyle = '#fff8f3';
      ctx.beginPath(); ctx.arc(sx, sy, 7, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
    pText('z₂', cx - 9, y - 23, { color: '#a8bbb4' });
    pText('z₁', x + width + 8, cy, { color: '#a8bbb4' });
    pText('Centered on μ · 0.1 per grid step', cx, 384, { color: '#b7c6c0', align: 'center' });
  }

  function drawPrinciple() {
    const width = principleCanvas.width;
    const height = principleCanvas.height;
    const step = principleSteps[principleStep];
    principleContext.clearRect(0, 0, width, height);
    principleContext.fillStyle = '#10201e';
    principleContext.fillRect(0, 0, width, height);
    principleContext.globalAlpha = 1;
    if (principleStep === 0) {
      drawImageCard(principleInput, 332, 46, 236, 'Input image x');
      pText('28 × 28 grayscale pixels', 450, 368, { align: 'center', color: '#ffd9c7', font: '700 26px "Segoe UI", sans-serif' });
    } else if (principleStep === 1) {
      drawPixelGrid(315, 45, 270, principleProgress);
      pText(`${Math.floor(principleProgress * 784)} / 784 pixels`, 450, 369, { align: 'center', color: '#ffd9c7', font: '700 26px Consolas, monospace' });
    } else if (principleStep === 2) {
      // Keep the first five row transfers at the previous pace, then speed
      // up the remaining rows so the complete 784-value vector does not take
      // too long to finish.
      const slowRows = 5;
      const slowRowMs = 560;
      const fastRowMs = 240;
      const slowDuration = slowRows * slowRowMs;
      const fastDuration = (28 - slowRows) * fastRowMs;
      const vectorProgressMs = pClamp(principleProgress) * (slowDuration + fastDuration);
      const rowProgress = vectorProgressMs <= slowDuration
        ? vectorProgressMs / slowRowMs
        : slowRows + (vectorProgressMs - slowDuration) / fastRowMs;
      const currentRow = Math.min(27, Math.floor(rowProgress));
      drawSourceGridWithRow(70, 105, 190, currentRow * 28);
      pArrow(280, 200, 345, 200);
      drawFixedWidthVector(350, 180, 440, rowProgress, currentRow);
      const rowStatus = rowProgress >= 28 ? 'Input image' : `Moving row ${currentRow + 1}`;
      pText(rowStatus, 165, 336, { align: 'center', color: '#a8bbb4' });
      pText('Most recent pixels', 570, 335, { align: 'center', color: '#ffd9c7' });
      pText('Output · 784-dimensional vector x', 450, 396, { align: 'center', color: '#bce4d8', font: '700 24px Consolas, monospace' });
    } else if (principleStep === 3) {
      drawNetwork([8, 6, 2], ['x · 784 pixels', '400 features', 'μ and log σ²'], principleProgress);
      pText('The encoder combines pixel values', 450, 46, { align: 'center', color: '#ffd9c7' });
    } else if (principleStep === 4 || principleStep === 5) {
      if (example) {
        const sampling = principleStep === 5;
        drawCoordinatePlane(sampling);
        pRoundRect(500, 74, 356, 109, 14, 'rgba(217,108,67,.16)', 'rgba(240,161,127,.45)');
        pText(sampling ? 'Noise ε' : 'Mean μ', 524, 109, { color: '#b7c6c0' });
        pText(pair(sampling ? example.epsilon : example.mean), 524, 150, { color: '#ffd9c7', font: '700 26px Consolas, monospace' });
        pRoundRect(500, 208, 356, 109, 14, 'rgba(114,184,169,.12)', 'rgba(114,184,169,.45)');
        pText(sampling ? 'Sample z' : 'Standard deviation σ', 524, 243, { color: '#b7c6c0' });
        pText(pair(sampling ? example.sample : example.sigma), 524, 284, { color: '#bce4d8', font: '700 26px Consolas, monospace' });
        pText(sampling ? 'White point · sample' : 'Orange point · mean', 678, 384, { align: 'center', color: '#b7c6c0' });
      } else {
        pText('Example coordinates unavailable', 450, 215, { align: 'center' });
      }
    } else if (principleStep === 6) {
      drawNetwork([2, 6, 8], ['z · 2 coordinates', '400 features', '784 pixels'], principleProgress);
      pText('The decoder predicts each pixel', 450, 46, { align: 'center', color: '#ffd9c7' });
    } else {
      drawImageCard(principleInput, 115, 90, 190, 'Original x');
      pArrow(345, 185, 535, 185);
      drawImageCard(principleReconstruction, 590, 90, 190, 'Reconstruction x̂');
      pText('Reconstruction loss measures pixel differences', 450, 378, { align: 'center', color: '#ffd9c7' });
    }
    if (principleTitle.textContent === step.title && principleSlider.getAttribute('aria-valuetext') === step.title) return;
    principleSlider.setAttribute('aria-valuetext', step.title);
    principleTitle.textContent = step.title;
    principleDescription.textContent = step.description;
    principleMath.textContent = step.math;
    principleStepLabel.textContent = `${principleStep + 1} / ${principleSteps.length}`;
    principleSlider.value = String(principleStep);
    Array.from(principleDots.children).forEach((dot, index) => dot.classList.toggle('active', index === principleStep));
  }

  function finishPrincipleStep() {
    principleProgress = 1;
    principleAnimating = false;
    drawPrinciple();
    if (principlePlaying) {
      principleTimer = window.setTimeout(() => setPrincipleStep((principleStep + 1) % principleSteps.length, true), 650);
    }
  }

  function stepDuration() {
    return principleStep === 2 ? 5 * 560 + 23 * 240 : 3000;
  }

  function animatePrinciple(timestamp) {
    if (!principleAnimating) return;
    const duration = stepDuration();
    principleProgress = pClamp((timestamp - principleAnimationStart) / duration);
    drawPrinciple();
    if (principleProgress < 1) {
      window.requestAnimationFrame(animatePrinciple);
    } else {
      finishPrincipleStep();
    }
  }

  function setPrincipleStep(index, animate = true) {
    window.clearTimeout(principleTimer);
    principleStep = (index + principleSteps.length) % principleSteps.length;
    principleProgress = animate ? 0 : 1;
    principleAnimating = animate;
    drawPrinciple();
    if (animate) {
      principleAnimationStart = performance.now();
      window.requestAnimationFrame(animatePrinciple);
    }
  }

  function setPlayback(playing) {
    principlePlaying = playing;
    principlePlay.textContent = playing ? 'Ⅱ Pause' : '▶ Play';
    principlePlayStatus.textContent = playing ? 'Playing' : 'Paused';
    if (!playing) {
      principleAnimating = false;
      window.clearTimeout(principleTimer);
    }
  }

  function selectStep(index) {
    setPlayback(false);
    setPrincipleStep(index, false);
  }

  principlePlay.addEventListener('click', () => {
    setPlayback(!principlePlaying);
    if (!principlePlaying) return;
    if (principleProgress > 0 && principleProgress < 1) {
      principleAnimationStart = performance.now() - principleProgress * stepDuration();
      principleAnimating = true;
      window.requestAnimationFrame(animatePrinciple);
    } else {
      setPrincipleStep(principleStep, true);
    }
  });
  principlePrev.addEventListener('click', () => selectStep(principleStep - 1));
  principleNext.addEventListener('click', () => selectStep(principleStep + 1));
  principleSlider.addEventListener('input', () => selectStep(Number(principleSlider.value)));
  readAsset('walkthrough').then(data => {
    example = data;
    principlePixels = data.pixels.map(value => value / 255);
    principleSteps[4].math = `μ = ${pair(data.mean)}\nσ = ${pair(data.sigma)}`;
    principleSteps[5].math = `ε = ${pair(data.epsilon)}\nz = μ + σ ⊙ ε\n  = ${pair(data.sample)}`;
    principleSlider.removeAttribute('aria-valuetext');
    drawPrinciple();
  }).catch(() => {
    principleSteps[1].description = 'Pixel data could not load. Check that the assets folder is next to index.html.';
    drawPrinciple();
  });
  principleInput.onload = principleReconstruction.onload = drawPrinciple;
  principleInput.src = 'assets/principle_input.png';
  principleReconstruction.src = 'assets/principle_reconstruction.png';
  drawPrinciple();
}
