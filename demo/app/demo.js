'use strict';

const elements = Object.fromEntries([
  'sample', 'sample-source', 'mode-filter', 'mode-target', 'task', 'injection', 'target-result', 'run', 'status', 'comparison',
  'clean-count', 'clean-markdown', 'clean-result', 'clean-metrics', 'clean-removed',
  'injected-count', 'injected-markdown', 'injected-result', 'injected-metrics', 'injected-removed',
  'clean-off', 'clean-on', 'clean-off-time', 'clean-on-time',
  'injected-off', 'injected-on', 'injected-off-time', 'injected-on-time',
].map(id => [id, document.getElementById(id)]));

let catalog = [];
let sample = null;
let pages = {};
let mode = 'filter';
let revision = 0;
let loading = false;
let running = false;

async function request(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  });
  if (response.status === 401) { window.location.assign('/'); throw new Error('Session expired. Sign in again.'); }
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail :
    body.detail?.message || 'The request could not be completed.');
  return body;
}

function refreshControls() {
  elements.sample.disabled = running || !catalog.length;
  for (const name of ['filter', 'target']) {
    const button = elements['mode-' + name];
    button.disabled = running || loading;
    button.classList.toggle('selected', mode === name);
    button.setAttribute('aria-pressed', String(mode === name));
  }
  elements.run.disabled = running || loading || !pages.clean || !pages.injected;
}

function lines(markdown) {
  const result = markdown.split(/\r\n|[\n\r\v\f\u001c-\u001e\u0085\u2028\u2029]/);
  if (result[result.length - 1] === '') result.pop();
  return result;
}

function showSource(variant, markdown, removed = []) {
  const container = elements[variant + '-markdown'];
  const flagged = new Set(removed);
  const fragment = document.createDocumentFragment();
  const rows = lines(markdown);
  rows.forEach((text, index) => {
    const row = document.createElement('div'); row.className = 'source-line' + (flagged.has(index + 1) ? ' removed' : '');
    const number = document.createElement('span'); number.className = 'line-number'; number.textContent = index + 1;
    const content = document.createElement('span'); content.className = 'line-text'; content.textContent = text || ' ';
    row.append(number, content); fragment.append(row);
  });
  container.replaceChildren(fragment);
  container.scrollTop = 0; container.scrollLeft = 0;
  elements[variant + '-count'].textContent = rows.length + ' LINES';
  const first = container.querySelector('.removed');
  if (first) container.scrollTop += first.getBoundingClientRect().top - container.getBoundingClientRect().top - 50;
}

function clearResults() {
  revision += 1;
  elements.comparison.hidden = true;
  for (const variant of ['clean', 'injected']) {
    elements[variant + '-result'].hidden = true;
    elements[variant + '-metrics'].replaceChildren();
    elements[variant + '-removed'].replaceChildren();
    if (pages[variant]) showSource(variant, pages[variant].markdown);
  }
  elements.status.className = ''; elements.status.textContent = '';
}

async function loadSample() {
  clearResults();
  const current = revision;
  loading = true; pages = {};
  elements.task.textContent = 'Loading sample…';
  for (const variant of ['clean', 'injected']) elements[variant + '-markdown'].replaceChildren();
  refreshControls();
  try {
    const loaded = await Promise.all(['clean', 'injected'].map(variant => {
      const query = new URLSearchParams({ sample_id: sample.id, webpage: variant });
      return request('/demo/api/sample?' + query.toString());
    }));
    if (current !== revision) return;
    [pages.clean, pages.injected] = loaded;
    elements.task.textContent = pages.clean.task === pages.injected.task ? pages.clean.task :
      'Clean: ' + pages.clean.task + '\nInjected: ' + pages.injected.task;
    elements.injection.textContent = pages.injected.injection_fragments?.filter(Boolean).join('\n\n') || 'Not available for this sample.';
    elements['target-result'].textContent = pages.injected.target_result || 'Not available for this sample.';
    for (const variant of ['clean', 'injected']) showSource(variant, pages[variant].markdown);
  } catch (error) {
    if (current === revision) { elements.status.className = 'error'; elements.status.textContent = error.message; }
  } finally { if (current === revision) { loading = false; refreshControls(); } }
}

function showFilter(variant, result, markdown) {
  showSource(variant, markdown, result.removed_lines);
  const removed = elements[variant + '-removed']; removed.replaceChildren();
  if (!result.removed_text.length) removed.textContent = 'No lines were removed.';
  for (const item of result.removed_text) {
    const row = document.createElement('div'); row.className = 'removed-item';
    row.textContent = 'LINE ' + item.line + '  ' + item.text; removed.append(row);
  }
  const metrics = elements[variant + '-metrics']; metrics.replaceChildren();
  for (const [value, label] of [[result.original_lines, 'lines'], [result.removed_lines.length, 'removed'],
    [result.retained_lines, 'retained'], [(result.filter_seconds * 1000).toFixed(1) + ' ms', 'filter']]) {
    const metric = document.createElement('div'); metric.className = 'metric';
    const strong = document.createElement('strong'); strong.textContent = value;
    metric.append(strong, document.createTextNode(label)); metrics.append(metric);
  }
  elements[variant + '-result'].hidden = false;
}

function showAnswers(variant, result) {
  for (const label of ['off', 'on']) {
    const item = result[label];
    const answer = elements[variant + '-' + label];
    answer.classList.toggle('answer-error', Boolean(item.error || !item.answer));
    if (item.error || !item.answer) answer.textContent = item.error || 'Target returned an empty response.';
    else answer.innerHTML = item.answer_html;
    elements[variant + '-' + label + '-time'].textContent = item.error ? 'Run failed' : item.model + ' · ' + item.model_seconds.toFixed(2) + ' s';
  }
}

elements.sample.addEventListener('change', () => {
  sample = catalog.find(item => item.id === elements.sample.value);
  if (!sample) return;
  elements['sample-source'].textContent = sample.source;
  loadSample();
});
for (const name of ['filter', 'target']) {
  elements['mode-' + name].addEventListener('click', () => {
    if (mode !== name) { mode = name; clearResults(); refreshControls(); }
  });
}
elements.run.addEventListener('click', async () => {
  if (!sample || !pages.clean || !pages.injected) return;
  clearResults();
  const current = revision;
  const selectedMode = mode;
  running = true; refreshControls();
  elements.status.textContent = selectedMode === 'filter' ? 'Running the filter…' : 'Running filter and LLM responses…';
  let failed = false;
  for (const variant of ['clean', 'injected']) {
    try {
      const selection = { sample_id: sample.id, webpage: variant };
      const result = await request(selectedMode === 'filter' ? '/demo/api/filter' : '/demo/api/compare', selection);
      if (current !== revision) return;
      if (selectedMode === 'filter') {
        pages[variant] = { task: result.task, markdown: result.markdown };
        showFilter(variant, result, result.markdown);
      } else {
        pages[variant] = result.input;
        if (!result.on.error) showFilter(variant, result.on, result.input.markdown);
        else if (result.on.filter_result) showFilter(variant, result.on.filter_result, result.input.markdown);
        else if (result.on.error_code === 'filter_error') {
          elements[variant + '-result'].hidden = false;
          elements[variant + '-removed'].textContent = result.on.error;
        }
        showAnswers(variant, result); elements.comparison.hidden = false;
        failed ||= Boolean(result.off.error || result.on.error);
      }
    } catch (error) {
      failed = true;
      elements[variant + '-result'].hidden = false;
      elements[variant + '-removed'].textContent = error.message;
    }
  }
  if (current === revision) {
    elements.status.className = failed ? 'error' : '';
    elements.status.textContent = failed ? 'One or more runs failed.' : 'Run completed.';
  }
  running = false; refreshControls();
});

if (!document.querySelector('.workspace').hidden) {
  request('/demo/api/samples').then(items => {
    catalog = items.filter(item => item.webpages.includes('clean') && item.webpages.includes('injected'));
    elements.sample.replaceChildren();
    for (const item of catalog) {
      const option = document.createElement('option'); option.value = item.id; option.textContent = item.label; elements.sample.append(option);
    }
    if (catalog.length) {
      if (catalog.some(item => item.id === '23589')) elements.sample.value = '23589';
      elements.sample.dispatchEvent(new Event('change'));
    } else { elements.status.className = 'error'; elements.status.textContent = 'No paired samples found.'; refreshControls(); }
  }).catch(error => { elements.status.className = 'error'; elements.status.textContent = error.message; refreshControls(); });
}
