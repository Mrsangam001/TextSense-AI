import { MAX_TEXT, MAX_UPLOAD, parsePreview, resultCsv } from './csv.js';

const el = id => document.getElementById(id);
const percent = value => (100 * value).toFixed(1) + '%';
const message = text => { el('notice').textContent = text; };
const charts = [];
const appearance = document.documentElement.dataset;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
function toggleMenu(open) {
  document.body.classList.toggle('nav-open', open);
  el('scrim').hidden = !open;
  el('menu').setAttribute('aria-expanded', String(open));
}
el('menu').onclick = () => toggleMenu(true);
el('scrim').onclick = () => toggleMenu(false);
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !el('scrim').hidden) { toggleMenu(false); el('menu').focus(); }
});
el('theme').onclick = () => {
  const theme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem('textsense-theme', theme); } catch {}
  themeLabel();
  for (const chart of charts) { styleChart(chart.options); chart.update('none'); }
};
function themeLabel() {
  const name = document.documentElement.dataset.theme === 'light' ? 'Dark theme' : 'Light theme';
  el('theme').querySelector('span').textContent = name;
  el('theme').setAttribute('aria-label', 'Switch to ' + name.toLowerCase());
}
themeLabel();

function setupWallpaper() {
  const picker = el('wallpaper-picker');
  const motion = el('wallpaper-motion');

  function saveChoice(key, value) {
    try { localStorage.setItem('textsense-' + key, value); } catch {}
  }

  function showMotionState() {
    motion.disabled = reduceMotion.matches;
    motion.checked = !reduceMotion.matches && appearance.motion !== 'paused';
    el('motion-description').textContent = reduceMotion.matches
      ? 'Motion is paused by your device’s reduced motion setting.'
      : 'Slow movement on wallpapers and the home banner.';
  }

  el('wallpaper-button').onclick = () => {
    const active = appearance.wallpaper || 'aurora';
    for (const option of picker.querySelectorAll('input[name="wallpaper"]')) {
      option.checked = option.value === active;
    }
    showMotionState();
    picker.showModal();
  };
  picker.addEventListener('change', event => {
    if (event.target.name === 'wallpaper') {
      appearance.wallpaper = event.target.value;
      saveChoice('wallpaper', appearance.wallpaper);
    }
  });
  motion.onchange = () => {
    appearance.motion = motion.checked ? 'on' : 'paused';
    saveChoice('motion', appearance.motion);
  };
  reduceMotion.addEventListener('change', showMotionState);
}
setupWallpaper();

async function api(path, options) {
  const response = await fetch('/api/' + path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Request failed. Please try again.');
  return data;
}
function busy(form, active) {
  for (const control of form.elements) control.disabled = active;
  form.querySelector('button[type=submit]').classList.toggle('busy', active);
}
function cellRow(body, values) {
  const row = body.insertRow();
  for (const value of values) {
    const cell = row.insertCell();
    if (value instanceof Node) cell.append(value); else cell.textContent = value;
  }
}
function badge(label) {
  const span = document.createElement('span');
  span.className = 'tag ' + label.toLowerCase();
  span.textContent = label;
  return span;
}
function home() {
  // An abstract waveform illustrates word sequences without showing fictitious results.
  const canvas = el('wave');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  let width = 0;
  let height = 0;
  let gradient;
  let phase = 0;
  let frame = null;
  let previousTime = null;
  let inView = false;

  function draw() {
    if (!width || !height) return;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#be9fe02a';
    for (let x = 12; x < width; x += 17) {
      for (let y = 12; y < height; y += 17) ctx.fillRect(x, y, 1, 1);
    }
    const lineCount = width < 450 ? 52 : 76;
    const segments = width < 450 ? 96 : 144;
    ctx.strokeStyle = gradient;
    ctx.lineWidth = 1;
    for (let line = 0; line < lineCount; line++) {
      const depth = line / (lineCount - 1);
      ctx.globalAlpha = 0.53 + depth * 0.47;
      ctx.beginPath();
      for (let point = 0; point <= segments; point++) {
        const t = point / segments;
        const angle = t * 9 - depth * 4.8 - phase;
        const amplitude = 0.1 + 0.18 * Math.sin(t * Math.PI);
        const y = height * (0.59 - 0.22 * t + 0.19 * depth +
          amplitude * Math.sin(angle) + 0.082 * Math.sin(t * 13 + depth * 4 + phase * 0.65));
        if (point === 0) ctx.moveTo(0, y); else ctx.lineTo(t * width, y);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function resize() {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    gradient = ctx.createLinearGradient(0, 0, width, height * 0.65);
    gradient.addColorStop(0, '#a181fc00');
    gradient.addColorStop(0.14, '#a181fc70');
    gradient.addColorStop(0.48, '#c59ffce0');
    gradient.addColorStop(0.78, '#e8acdee0');
    gradient.addColorStop(1, '#a377e990');
    draw();
  }

  function animate(time) {
    previousTime ??= time;
    const elapsed = time - previousTime;
    if (elapsed >= 30) {
      phase += Math.min(elapsed, 80) / 850;
      previousTime = time;
      draw();
    }
    frame = requestAnimationFrame(animate);
  }

  function syncMotion() {
    const playing = inView && !document.hidden && !reduceMotion.matches && appearance.motion !== 'paused';
    if (playing && frame === null) {
      previousTime = null;
      frame = requestAnimationFrame(animate);
    } else if (!playing && frame !== null) {
      cancelAnimationFrame(frame);
      frame = null;
    }
  }

  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver(([entry]) => {
    inView = entry.isIntersecting;
    syncMotion();
  }).observe(canvas);
  new MutationObserver(syncMotion).observe(document.documentElement, {attributeFilter: ['data-motion']});
  document.addEventListener('visibilitychange', syncMotion);
  reduceMotion.addEventListener('change', syncMotion);
}
function classifier() {
  const form = el('single'), input = el('review');
  function count() {
    const size = Array.from(input.value).length;
    el('counter').textContent = size.toLocaleString() + ' / 5,000';
    input.setCustomValidity(size > MAX_TEXT ? 'Use at most 5,000 characters.' : '');
    el('result').hidden = true; el('initial').hidden = false; message('');
  }
  input.oninput = count;
  for (const button of form.querySelectorAll('[data-example]')) {
    button.onclick = () => { input.value = button.dataset.example; count(); input.focus(); };
  }
  form.onreset = () => { requestAnimationFrame(count); };
  form.onsubmit = async event => {
    event.preventDefault();
    if (!input.value.trim()) { message('Enter some review text.'); input.focus(); return; }
    busy(form, true); message('Analyzing review…');
    try {
      const row = await api('predict', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({text:input.value})});
      el('label').textContent = row.label;
      el('confidence').textContent = percent(row.confidence) + ' confidence';
      for (const key of ['positive','negative']) {
        el('bar-' + key).value = row.probabilities[key];
        el('value-' + key).textContent = percent(row.probabilities[key]);
      }
      el('latency').textContent = 'Model processing time · ' + row.inference_ms.toFixed(1) + ' ms';
      el('initial').hidden = true; el('result').hidden = false; message('Saved to prediction history.');
    } catch (error) { message(error.message); }
    finally { busy(form, false); }
  };
}
function batch() {
  const form = el('upload');
  let output = '';
  el('csv').onchange = () => { el('batch-results').hidden = true; output = ''; message(''); };
  form.onsubmit = async event => {
    event.preventDefault();
    const file = el('csv').files[0];
    el('batch-results').hidden = true;
    busy(form, true); message('Checking CSV and analyzing reviews…');
    try {
      if (!file || file.size > MAX_UPLOAD) throw new Error('Choose a CSV of up to 1 MiB.');
      const preview = parsePreview(await file.text());
      const body = new FormData(); body.append('file', file);
      const {results} = await api('batch', {method:'POST', body});
      output = resultCsv(preview, results);
      el('rows').replaceChildren();
      results.forEach((row, i) => cellRow(el('rows'), [i + 1, row.text, badge(row.label), percent(row.confidence)]));
      el('batch-results').hidden = false; message(results.length + ' reviews saved.');
    } catch (error) { message(error.message); }
    finally { busy(form, false); }
  };
  el('download').onclick = () => {
    const url = URL.createObjectURL(new Blob(['\uFEFF', output], {type:'text/csv;charset=utf-8'}));
    const link = document.createElement('a'); link.href = url; link.download = 'textsense-results.csv';
    link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
}
function historyPage() {
  let page = 1, query = '', label = '', revision = 0;
  async function refresh() {
    const version = ++revision;
    el('prev').disabled = el('next').disabled = true;
    message('Loading history…');
    try {
      const data = await api('history?' + new URLSearchParams({q:query, sentiment:label, page}));
      if (version !== revision) return;
      const pages = Math.max(1, Math.ceil(data.total / data.page_size));
      if (page > pages) { page = pages; return refresh(); }
      el('rows').replaceChildren();
      for (const row of data.rows) {
        const button = document.createElement('button');
        button.className = 'delete'; button.textContent = 'Delete';
        button.onclick = async () => {
          if (!confirm('Delete this saved prediction?')) return;
          button.disabled = true;
          try { await api('history/' + row.id, {method:'DELETE'}); await refresh(); }
          catch (error) { button.disabled = false; message(error.message); }
        };
        cellRow(el('rows'), [row.text, badge(row.label), percent(row.confidence),
          new Date(row.created_at).toLocaleString(), button]);
      }
      el('page-count').textContent = 'Page ' + page + ' of ' + pages;
      el('prev').disabled = page <= 1; el('next').disabled = page >= pages;
      message(data.total ? data.total + ' matching predictions' : 'No saved predictions match this view.');
    } catch (error) { if (version === revision) message(error.message); }
  }
  el('filter').onsubmit = event => {
    event.preventDefault(); page = 1; query = el('search').value; label = el('sentiment').value; refresh();
  };
  el('sentiment').onchange = () => el('filter').requestSubmit();
  el('prev').onclick = () => { page--; refresh(); }; el('next').onclick = () => { page++; refresh(); };
  return refresh();
}
function styleChart(options) {
  const css = getComputedStyle(document.documentElement);
  const color = css.getPropertyValue('--muted').trim();
  options.plugins.legend.labels.color = color;
  for (const axis of Object.values(options.scales || {})) {
    axis.ticks.color = color; axis.grid.color = css.getPropertyValue('--line').trim();
  }
}
function plot(id, type, labels, datasets) {
  if (!window.Chart) { el(id).hidden = true; message('Chart.js is unavailable. Numeric results appear on this page.'); return; }
  const options = {responsive:true, maintainAspectRatio:false, animation:false,
    plugins:{legend:{display:type !== 'bar', position:'bottom',labels:{usePointStyle:true,padding:18}}},
    scales:{}};
  if (type !== 'doughnut') {
    options.scales = {x:{ticks:{},grid:{}}, y:{beginAtZero:true,ticks:{},grid:{}}};
    if (type === 'bar') options.scales.y.ticks.precision = 0;
  }
  styleChart(options);
  charts.push(new window.Chart(el(id), {type, data:{labels,datasets}, options}));
}
async function dashboard() {
  const data = await api('stats');
  for (const key of ['total','positive','negative']) el(key).textContent = data[key].toLocaleString();
  el('average').textContent = data.average === null ? '—' : percent(data.average);
  if (data.total) {
    plot('distribution','doughnut',['Positive','Negative'],[{data:[data.positive,data.negative],
      backgroundColor:['#ac8afa','#60cdb4'],borderWidth:0,hoverOffset:5}]);
  } else { el('distribution-note').textContent = 'Analyze a review to see the sentiment mix.'; }
  for (const day of data.days) {
    const li = document.createElement('li'); li.textContent = day.date + ' · ' + day.count; el('days').append(li);
  }
  plot('activity','bar',data.days.map(d => d.date.slice(5)),[{label:'Predictions',
    data:data.days.map(d => d.count),backgroundColor:'#aa87ef',borderRadius:5}]);
}
async function performancePage() {
  const data = await api('metrics');
  if (!data.available) { message(data.message); return; }
  const m = data.evaluation, h = data.history;
  message(m.mode + ' run · ' + m.train_size.toLocaleString() + ' training · ' + m.validation_size.toLocaleString() +
    ' validation · ' + m.test_size.toLocaleString() + ' test reviews · restored epoch ' + m.best_epoch);
  el('metrics').hidden = false;
  for (const [key, title] of Object.entries({test_accuracy:'Test accuracy',precision:'Precision',recall:'Recall',f1:'F1-score'})) {
    const card = document.createElement('article'); card.className = 'panel stat';
    const label = document.createElement('p'); label.textContent = title;
    const value = document.createElement('strong'); value.textContent = percent(m[key]);
    card.append(label,value); el('scores').append(card);
  }
  const epochs = h.loss.map((v,i) => i + 1);
  for (const key of ['accuracy','loss']) {
    plot(key,'line',epochs.map(e => 'Epoch ' + e),[
      {label:'Training',data:h[key],borderColor:'#ae8cff',backgroundColor:'#ae8cff'},
      {label:'Validation',data:h['val_' + key],borderColor:'#60cdb4',backgroundColor:'#60cdb4'}]);
  }
  epochs.forEach((epoch,i) => cellRow(el('epochs'),[epoch,percent(h.accuracy[i]),percent(h.val_accuracy[i]),
    h.loss[i].toFixed(4),h.val_loss[i].toFixed(4)]));
  m.confusion_matrix.forEach((row,i) => cellRow(el('matrix'), [['Negative','Positive'][i], ...row]));
}
const pages = {home, classifier, batch, history:historyPage, dashboard, performance:performancePage};
Promise.resolve().then(pages[document.body.dataset.page]).catch(error => message(error.message));
