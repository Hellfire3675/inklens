import { createNetwork } from './network.mjs';
import { examples, normalize } from './ink.mjs?v=2';
import { renderReport } from './report.mjs';

const $ = id => document.getElementById(id);
const ink = $('ink');
const ctx = ink.getContext('2d', { willReadFrequently: true });
let model, report, pixels, prediction, frame;
let sample = 3, pointer = null;
const paths = [];
const rows = examples.map((path, i) => {
  const button = document.createElement('button');
  button.setAttribute('aria-label', 'Example ' + i);
  button.innerHTML = '<svg viewBox="0 0 100 100" aria-hidden="true"><path d="' + path + '"/></svg>';
  button.onclick = () => reset(i);
  $('samples').append(button);
  const row = document.createElement('div');
  row.className = 'score';
  row.innerHTML = i + '<div class="track"><i></i></div><span>—</span>';
  $('scores').append(row);
  return { row, button, bar: row.querySelector('i'), score: row.querySelector('span') };
});

const layerViews = ['Input · 784', 'Hidden · 128', 'Hidden · 64', 'Output · 10'].map((name, i) => {
  if (i) $('layers').insertAdjacentHTML('beforeend', '<svg><use href="#arrow"/></svg>');
  const figure = document.createElement('figure');
  figure.innerHTML = '<canvas></canvas><figcaption>' + name + '</figcaption>';
  $('layers').append(figure);
  return figure.firstChild;
});

function grid(canvas, values, cols, scale, gap) {
  canvas.width = cols * scale;
  canvas.height = values.length / cols * scale;
  const g = canvas.getContext('2d');
  const max = Math.max(0.001, ...values);
  values.forEach((v, i) => {
    g.fillStyle = 'rgba(99,65,232,' + (gap ? 0.09 + 0.91 * v / max : v) + ')';
    g.fillRect(i % cols * scale, Math.floor(i / cols) * scale, scale - gap, scale - gap);
  });
}

function predict() {
  frame = null;
  if (!model) return;
  const { width, height } = ink;
  pixels = normalize(ctx.getImageData(0, 0, width, height).data, width, height);
  prediction = pixels && model.forward(pixels, true);
  $('explain').disabled = !prediction;
  $('digit').textContent = prediction?.digit ?? '–';
  const percent = v => v >= 0.9995 ? '>99.9%' : v < 0.0005 ? '<0.1%' : (v * 100).toFixed(1) + '%';
  $('confidence').textContent = prediction ? percent(prediction.scores[prediction.digit]) : '—';
  rows.forEach(({ row, bar, score }, i) => {
    const probability = prediction?.scores[i] ?? 0;
    row.classList.toggle('best', prediction?.digit === i);
    bar.style.width = probability * 100 + '%';
    score.textContent = prediction ? percent(probability) : '—';
  });
  const input = pixels ?? new Float32Array(784);
  grid($('pixels'), input, 28, 1, 0);
  grid(layerViews[0], input, 28, 3, 0);
  grid(layerViews[1], prediction?.activations[0] ?? new Float32Array(128), 16, 11, 2);
  grid(layerViews[2], prediction?.activations[1] ?? new Float32Array(64), 8, 11, 2);
  grid(layerViews[3], prediction?.scores ?? new Float32Array(10), 5, 30, 4);
}

function draw() {
  const { width, height } = ink;
  ctx.clearRect(0, 0, width, height);
  ctx.lineJoin = ctx.lineCap = 'round';
  ctx.strokeStyle = '#c1aaff';
  ctx.save();
  if (sample !== null) {
    const side = Math.min(width, height) * 0.94;
    ctx.translate((width - side) / 2, (height - side) / 2);
    ctx.scale(side / 100, side / 100);
    ctx.lineWidth = 8.4;
    ctx.stroke(new Path2D(examples[sample]));
  } else {
    ctx.lineWidth = Math.min(width, height) * 0.068;
    for (const path of paths) {
      ctx.beginPath();
      ctx.moveTo(path[0][0] * width, path[0][1] * height);
      for (const [x, y] of path) ctx.lineTo(x * width, y * height);
      ctx.stroke();
    }
  }
  ctx.restore();
  $('hint').textContent = sample !== null ? 'Draw here to replace the example' :
    paths.length ? 'Add a stroke or clear to start again' : 'Draw a single digit here';
  $('undo').disabled = !paths.length;
  $('clear').disabled = sample === null && !paths.length;
  rows.forEach(({ button }, i) => button.setAttribute('aria-pressed', String(sample === i)));
  if (!frame) frame = requestAnimationFrame(predict);
}

function reset(example = null) {
  pointer = null;
  sample = example;
  paths.length = 0;
  draw();
}

function addPoint(event) {
  if (pointer !== event.pointerId) return;
  const rect = ink.getBoundingClientRect();
  paths.at(-1).push([(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height]);
  draw();
}
ink.onpointerdown = e => {
  if (pointer !== null || e.button !== 0) return;
  ink.setPointerCapture(e.pointerId);
  pointer = e.pointerId;
  sample = null;
  paths.push([]);
  addPoint(e);
};
ink.onpointermove = addPoint;
ink.onpointerup = e => { addPoint(e); if (pointer === e.pointerId) pointer = null; };
ink.onlostpointercapture = e => { if (pointer === e.pointerId) pointer = null; };
$('clear').onclick = () => reset();
$('undo').onclick = () => { pointer = null; paths.pop(); draw(); };
new ResizeObserver(() => {
  if (!ink.clientWidth) return;
  ink.width = Math.round(ink.clientWidth * 1.5);
  ink.height = Math.round(ink.clientHeight * 1.5);
  draw();
}).observe(ink);

$('explain').disabled = true;
$('explain').onclick = () => {
  if (!prediction) return;
  const changes = model.occlusion(pixels, prediction.digit);
  const peak = Math.max(...changes.map(Math.abs), 0.001);
  const g = $('heat').getContext('2d');
  g.fillStyle = '#f7f6fd';
  g.fillRect(0, 0, 280, 280);
  changes.forEach((v, i) => {
    g.fillStyle = v > 0 ? '#7052ee' : '#ef8c3f';
    g.globalAlpha = Math.abs(v) / peak;
    g.fillRect(i % 7 * 40, Math.floor(i / 7) * 40, 39, 39);
  });
  g.fillStyle = '#201d41';
  pixels.forEach((v, i) => {
    g.globalAlpha = v * 0.78;
    g.fillRect(i % 28 * 10, Math.floor(i / 28) * 10, 10, 10);
  });
  g.globalAlpha = 1;
  $('chosen').textContent = prediction.digit;
  $('explanation').showModal();
};

async function json(path) {
  const res = await fetch(new URL(path, import.meta.url));
  if (!res.ok) throw new Error('Cannot load ' + path);
  return res.json();
}

async function route() {
  const show = location.hash === '#report';
  $('playground').hidden = show;
  $('report').hidden = !show;
  document.querySelectorAll('nav a').forEach(a => {
    if (a.hash === (show ? '#report' : '#play')) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  window.scrollTo(0, 0);
  if (show && model && !report) {
    report = json('results.json').then(data => renderReport(data, model)).catch(() => {
      report = null;
      $('error').hidden = false;
      $('error').textContent = 'The model report could not load. Please refresh.';
    });
  }
}
addEventListener('hashchange', route);
route();
try {
  model = createNetwork(await json('model.json'));
  $('status').classList.add('ready');
  $('status').textContent = 'Model ready';
  draw();
  route();
} catch (error) {
  $('status').textContent = 'Model unavailable';
  $('error').hidden = false;
  $('error').textContent = 'Unable to load the model. Please refresh or open InkLens through a web server.';
  console.error(error);
}
