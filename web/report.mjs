import { decode } from './network.mjs';

export function renderReport(data, network) {
  const $ = id => document.getElementById(id);
  const format = n => n.toLocaleString('en-US');
  const stats = [
    ['Test accuracy', (data.correct / data.count * 100).toFixed(2) + '%'],
    ['Correct predictions', format(data.correct)],
    ['Mistakes', data.errors.length],
    ['Parameters', format(data.parameters)]
  ];
  $('stats').innerHTML = stats.map(([name, value]) =>
    '<div class="stat"><small>' + name + '</small><strong>' + value + '</strong></div>').join('');

  let group = data.errors;
  let index = 0;
  function mistake(offset) {
    index = (index + offset + group.length) % group.length;
    const error = group[index];
    const pixels = Float32Array.from(decode(error.pixels), x => x / 255);
    const { scores, digit } = network.forward(pixels);
    const g = $('wrong').getContext('2d');
    g.clearRect(0, 0, 28, 28);
    g.fillStyle = '#5733ca';
    pixels.forEach((v, i) => {
      g.globalAlpha = v;
      g.fillRect(i % 28, Math.floor(i / 28), 1, 1);
    });
    $('details').innerHTML = '<span>Actual <b>' + error.actual + '</b></span><span>Predicted <b>' +
      digit + '</b></span><span>' + (100 * scores[digit]).toFixed(2) + '% confidence</span>';
    $('counter').textContent = (index + 1) + ' of ' + group.length + ' · Test #' + error.index;
    $('prev').disabled = $('next').disabled = group.length <= 1;
  }

  function select(button, actual, predicted) {
    $('matrix').querySelector('.selected')?.classList.remove('selected');
    button?.classList.add('selected');
    group = button ? data.errors.filter(e => e.actual === actual && e.predicted === predicted) : data.errors;
    $('filter').textContent = button ? 'Digits labeled ' + actual + ' and predicted as ' + predicted :
      'All incorrect test predictions in dataset order';
    $('reset').disabled = !button;
    index = 0;
    mistake(0);
    if (button && innerWidth <= 770) $('gallery').scrollIntoView();
  }

  $('prev').onclick = () => mistake(-1);
  $('next').onclick = () => mistake(1);
  $('reset').onclick = () => select(null);
  const table = $('matrix');
  const head = table.insertRow();
  head.innerHTML = '<th>↘</th>' + data.confusion.map((_, i) => '<th scope="col">' + i + '</th>').join('');
  data.confusion.forEach((row, actual) => {
    const tr = table.insertRow();
    tr.innerHTML = '<th scope="row">' + actual + '</th>';
    row.forEach((count, predicted) => {
      const cell = tr.insertCell();
      if (!count || predicted === actual) {
        cell.textContent = count;
        if (count) cell.className = 'diagonal';
        return;
      }
      const button = document.createElement('button');
      button.textContent = count;
      button.setAttribute('aria-label', count + ' labeled ' + actual + ' predicted as ' + predicted);
      button.onclick = () => select(button, actual, predicted);
      cell.append(button);
    });
  });
  select(null);

  for (const { epoch, validationAccuracy } of data.history) {
    const bar = document.createElement('div');
    const label = (validationAccuracy * 100).toFixed(2) + '%';
    const selected = epoch === data.selectedEpoch;
    bar.classList.toggle('chosen', selected);
    bar.style.height = Math.max(0, (validationAccuracy - 0.94) / 0.06 * 100) + '%';
    bar.title = 'Epoch ' + epoch + ' · ' + label;
    bar.innerHTML = '<span>' + epoch + '</span>' + (selected || epoch === 1 ? '<b>' + label + '</b>' : '');
    $('curve').append(bar);
  }
  $('selection').textContent = 'The chart spans 94% to 100%. Epoch ' + data.selectedEpoch +
    ' had the lowest validation log loss. Training used 55,000 images and validation used 5,000. The test set was reserved for final evaluation.';
}
