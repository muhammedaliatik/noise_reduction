const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const audio = $('#audio');
const tracks = { input: null, output: null, reference: null };
const labels = { spectral_gating: 'Spectral Gating', unet: '2D STFT U-Net', demucs: 'Demucs E6', gtcrn_e6: 'GTCRN E6 · epoch 5' };
const metricInfo = {
  pesq: ['PESQ (WB)', 'Konuşma kalitesi · yüksek daha iyi', 4, 4.5],
  stoi: ['STOI', 'Konuşma anlaşılırlığı · yüksek daha iyi', 4, 1],
  sisdr: ['SI-SDR (dB)', 'Sinyal-gürültü ayrımı · yüksek daha iyi', 2, 22],
  rtf: ['RTF', 'İşlem süresi / ses süresi · düşük daha iyi', 5, 0.012],
  rtf_gpu: ['GPU RTF', 'Aynı GPU üzerinde işlem süresi / ses süresi · düşük daha iyi', 5, 0.012]
};
const metricKeys = ['pesq', 'stoi', 'sisdr', 'rtf'];
const SAMPLE_RATE = 16000;
const MAX_SECONDS = 120;

function datasetDemo(kind, label, id) {
  return { label, name: `${label} · ${id}`, noisy: `${kind}-noisy.wav`, clean: `${kind}-clean.wav`, detail: '5 dB SNR · val', dataset: true };
}

const demos = {
  traffic: datasetDemo('traffic', 'Trafik', 'p230_297'),
  babble: datasetDemo('babble', 'Kalabalık konuşması', 'p230_344'),
  cafeteria: datasetDemo('cafeteria', 'Kafeterya', 'p230_306'),
  car: datasetDemo('car', 'Araba', 'p230_225'),
  kitchen: datasetDemo('kitchen', 'Mutfak', 'p230_391'),
  meeting: datasetDemo('meeting', 'Toplantı', 'p230_234'),
  metro: datasetDemo('metro', 'Metro', 'p230_323'),
  restaurant: datasetDemo('restaurant', 'Restoran', 'p230_201'),
  ssn: datasetDemo('ssn', 'Konuşma spektrumlu gürültü', 'p230_411'),
  station: datasetDemo('station', 'İstasyon', 'p230_377'),
  room: { label: 'Oda uğultusu (sentetik)', name: 'Oda uğultusu · Örnek ses', noisy: 'noisy.wav', clean: 'clean.wav', detail: 'sentetik demo', dataset: false }
};
let selectedModel = 'spectral_gating';
let currentTrack = 'input';
let models = {};
let busy = false;
let sourceVersion = 0;
let recorder = null;
let results = null;
let split = 'val';
let metric = 'pesq';
let drawing = 0;

function showError(message = '') {
  $('#error').textContent = message;
  $('#error').hidden = !message;
}

function timeLabel(seconds) {
  const m = Math.floor(seconds / 60);
  const s = (seconds % 60).toFixed(1).padStart(4, '0');
  return `${String(m).padStart(2, '0')}:${s}`;
}

function updateTransport() {
  const duration = tracks[currentTrack]?.duration || 0;
  const at = Number.isFinite(audio.currentTime) ? Math.min(audio.currentTime, duration) : 0;
  const progress = duration ? at / duration : 0;
  $('#time').innerHTML = `${timeLabel(at)} <span>/</span> ${timeLabel(duration)}`;
  $('#seek').value = Math.round(progress * 1000);
  $$('.cursor').forEach((cursor) => cursor.style.left = `${progress * 100}%`);
  $('#play-button').textContent = audio.paused ? '▶' : 'Ⅱ';
  $('#play-button').setAttribute('aria-label', audio.paused ? 'Oynat' : 'Duraklat');
  $('#monitor-status').textContent = busy ? 'İŞLENİYOR' : audio.paused ? 'HAZIR' : 'OYNATILIYOR';
}

function setBusy(value) {
  busy = value;
  $('#dropzone').classList.toggle('busy', value);
  $('#sample-button').disabled = value || Boolean(recorder);
  $('#demo-select').disabled = value || Boolean(recorder);
  $('#record-button').disabled = value;
  $$('.model').forEach((button) => button.disabled = value);
  $('#process-button').disabled = value || Boolean(recorder) || !tracks.input || !models[selectedModel]?.available;
  $('#process-button').children[1].textContent = value ? 'Ses işleniyor…' : 'Sesi temizle';
  updateTransport();
}

function refreshModelStatus() {
  $$('.model').forEach((button) => {
    const active = button.dataset.model === selectedModel;
    const model = models[button.dataset.model];
    button.classList.toggle('selected', active);
    button.setAttribute('aria-checked', String(active));
    const dot = button.querySelector('.model-state');
    dot.className = `model-state ${model ? model.available ? 'ready' : 'unavailable' : ''}`;
    dot.title = model?.available ? 'Model hazır' : model?.reason || 'Bağlantı bekleniyor';
  });
  const model = models[selectedModel];
  $('#method-status').textContent = model?.available ? `✓ Canlı işleme hazır · ${model.device}` : model?.reason || 'Model bağlantısı kontrol ediliyor';
  setBusy(busy);
}

async function connect() {
  try {
    const response = await fetch('/api/models');
    if (!response.ok) throw new Error('API yanıt vermiyor');
    models = (await response.json()).models;
    const ready = Object.values(models).filter((model) => model.available).length;
    $('#connection').classList.add('ready');
    $('#connection').lastElementChild.textContent = `${ready}/4 model hazır`;
  } catch {
    $('#connection').lastElementChild.textContent = 'Sunucu çevrimdışı';
  }
  refreshModelStatus();
}

function encodeWav(samples) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  function tag(at, value) { for (let i = 0; i < value.length; i++) view.setUint8(at + i, value.charCodeAt(i)); }
  tag(0, 'RIFF'); view.setUint32(4, buffer.byteLength - 8, true); tag(8, 'WAVE'); tag(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true); view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); tag(36, 'data'); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) view.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, samples[i])) * (samples[i] < 0 ? 32768 : 32767)), true);
  return new Blob([buffer], { type: 'audio/wav' });
}

async function decode(blob) {
  const context = new AudioContext();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    if (decoded.duration > MAX_SECONDS) throw new Error(`Ses en fazla ${MAX_SECONDS} saniye olabilir.`);
    const offline = new OfflineAudioContext(1, Math.max(1, Math.round(decoded.duration * SAMPLE_RATE)), SAMPLE_RATE);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const resampled = await offline.startRendering();
    const samples = resampled.getChannelData(0);
    if (samples.length < 256) throw new Error('Ses dosyası çok kısa.');
    return { blob: encodeWav(samples), samples, duration: samples.length / SAMPLE_RATE };
  } finally { await context.close(); }
}

function disposeTrack(track) {
  if (tracks[track]?.url) URL.revokeObjectURL(tracks[track].url);
  tracks[track] = null;
}

function putTrack(track, data) {
  disposeTrack(track);
  tracks[track] = { ...data, url: URL.createObjectURL(data.blob) };
}

function switchTrack(track, preserve = true) {
  if (!tracks[track]) return;
  const at = preserve ? audio.currentTime || 0 : 0;
  const wasPlaying = preserve && !audio.paused;
  audio.pause();
  currentTrack = track;
  const url = tracks[track].url;
  audio.src = url;
  audio.addEventListener('loadedmetadata', () => {
    if (audio.src !== url) return;
    audio.currentTime = Math.min(at, audio.duration || 0);
    if (wasPlaying) audio.play().catch(() => showError('Ses oynatılamadı.'));
    updateTransport();
  }, { once: true });
  $$('.track').forEach((button) => {
    const active = button.dataset.track === track;
    button.classList.toggle('active', active);
    button.setAttribute('aria-selected', String(active));
    button.disabled = !tracks[button.dataset.track];
  });
  $('#play-button').disabled = false;
  drawPlots();
  updateTransport();
}

function clearOutput() {
  disposeTrack('output');
  $('#output-name').textContent = 'Henüz işlenmedi';
  $('#processing-time').textContent = '—';
  $('#rtf').textContent = '—';
  $('#live-sisdr').textContent = '—';
  $('#download').hidden = true;
  $('.track[data-track="output"]').disabled = true;
}

async function setSource(file, name, reference = null, demo = null) {
  const version = ++sourceVersion;
  showError();
  if (file.size > 20_000_000) { showError('Dosya 20 MB sınırını aşıyor.'); return; }
  setBusy(true);
  try {
    const input = await decode(file);
    const clean = reference ? await decode(reference) : null;
    if (version !== sourceVersion) return;
    audio.pause();
    putTrack('input', input);
    $('#input-download').href = tracks.input.url;
    $('#input-download').hidden = false;
    clearOutput();
    disposeTrack('reference');
    if (clean) putTrack('reference', clean);
    $('#file-name').textContent = name;
    $('#file-detail').textContent = `${input.duration.toFixed(2)} s · 16 kHz · mono${demo ? ` · ${demo.detail}` : ''}`;
    $('#dataset-attribution').hidden = !demo?.dataset;
    $('#reference-metric').hidden = !clean;
    switchTrack('input', false);
  } catch (error) { showError(error.message || 'Ses dosyası açılamadı.'); }
  finally { if (version === sourceVersion) setBusy(false); }
}

async function loadSample(kind = 'traffic') {
  if (busy || recorder) return;
  const demo = demos[kind];
  if (!demo) return;
  setBusy(true);
  try {
    const [noisy, clean] = await Promise.all([fetch(`/static/demo/${demo.noisy}`), fetch(`/static/demo/${demo.clean}`)]);
    if (!noisy.ok || !clean.ok) throw new Error('Demo sesi bulunamadı. Kendi sesini yükleyebilirsin.');
    await setSource(await noisy.blob(), demo.name, await clean.blob(), demo);
  } catch (error) { showError(error.message); }
  finally { setBusy(false); }
}

function siSdr(reference, estimate) {
  const length = Math.min(reference.length, estimate.length);
  if (!length) return null;
  let refSum = 0, estSum = 0;
  for (let i = 0; i < length; i++) { refSum += reference[i]; estSum += estimate[i]; }
  const refMean = refSum / length, estMean = estSum / length;
  let refEnergy = 0, cross = 0;
  for (let i = 0; i < length; i++) {
    const r = reference[i] - refMean, e = estimate[i] - estMean;
    refEnergy += r * r;
    cross += r * e;
  }
  if (refEnergy < 1e-12) return null;
  const scale = cross / refEnergy;
  let noiseEnergy = 0, projectedEnergy = 0;
  for (let i = 0; i < length; i++) {
    const projected = scale * (reference[i] - refMean);
    const residual = estimate[i] - estMean - projected;
    projectedEnergy += projected * projected;
    noiseEnergy += residual * residual;
  }
  if (noiseEnergy < 1e-12) return null;
  return 10 * Math.log10((projectedEnergy + 1e-8) / (noiseEnergy + 1e-8));
}

async function processAudio() {
  if (busy || !tracks.input || !models[selectedModel]?.available) return;
  const model = selectedModel;
  setBusy(true);
  showError();
  try {
    const form = new FormData();
    form.append('audio', tracks.input.blob, 'input.wav');
    form.append('model', model);
    const response = await fetch('/api/enhance', { method: 'POST', body: form });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.error || 'Ses işleme tamamlanamadı.');
    }
    const result = await decode(await response.blob());
    putTrack('output', result);
    $('#output-name').textContent = labels[model];
    $('#processing-time').textContent = `${Number(response.headers.get('X-Processing-Seconds')).toFixed(3)} s`;
    $('#rtf').textContent = Number(response.headers.get('X-RTF')).toFixed(4);
    const reference = tracks.reference?.samples;
    if (reference) {
      const score = siSdr(reference, result.samples);
      const baseline = siSdr(reference, tracks.input.samples);
      $('#live-sisdr').textContent = score == null ? '—' : `${score.toFixed(2)} dB`;
      $('#live-sisdr').title = score == null || baseline == null ? '' : `Giriş: ${baseline.toFixed(2)} dB · Değişim: ${(score - baseline).toFixed(2)} dB`;
    }
    $('#download').href = tracks.output.url;
    $('#download').download = `soniclab-${model}.wav`;
    $('#download').hidden = false;
    switchTrack('output');
  } catch (error) { showError(error.message); }
  finally { setBusy(false); }
}

async function recordAudio() {
  if (recorder) { recorder.stop(); return; }
  if (busy) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    try { recorder = new MediaRecorder(stream); }
    catch (error) { stream.getTracks().forEach((track) => track.stop()); throw error; }
    const chunks = [];
    recorder.addEventListener('dataavailable', (event) => { if (event.data.size) chunks.push(event.data); });
    recorder.addEventListener('stop', () => {
      stream.getTracks().forEach((track) => track.stop());
      const type = recorder.mimeType;
      recorder = null;
      $('#record-button').classList.remove('recording');
      $('#record-button').innerHTML = '<span class="record-dot"></span> Mikrofon';
      setBusy(false);
      setSource(new Blob(chunks, { type }), 'Mikrofon kaydı');
    });
    recorder.start();
    $('#record-button').classList.add('recording');
    $('#record-button').innerHTML = '<span class="record-dot"></span> Durdur';
    setBusy(false);
    showError();
    const instance = recorder;
    setTimeout(() => { if (recorder === instance && recorder.state === 'recording') recorder.stop(); }, MAX_SECONDS * 1000);
  } catch { showError('Mikrofon erişimi sağlanamadı. Tarayıcı izinlerini kontrol et.'); }
}

function canvasSize(element) {
  const width = Math.max(1, Math.round(element.clientWidth));
  const height = Math.max(1, Math.round(element.clientHeight));
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  element.width = Math.round(width * ratio);
  element.height = Math.round(height * ratio);
  const ctx = element.getContext('2d');
  ctx.scale(ratio, ratio);
  return { ctx, width, height };
}

function drawGrid(ctx, width, height, rows) {
  ctx.fillStyle = '#131d1b'; ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = '#3d4a40'; ctx.lineWidth = 0.6;
  ctx.beginPath();
  for (let x = 1; x < 10; x++) { ctx.moveTo(x * width / 10, 0); ctx.lineTo(x * width / 10, height); }
  for (let y = 1; y < rows; y++) { ctx.moveTo(0, y * height / rows); ctx.lineTo(width, y * height / rows); }
  ctx.stroke();
}

function fftMagnitude(samples, start, n = 512) {
  const re = new Float32Array(n), im = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++) {
    re[j] = (samples[start + i] || 0) * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1)));
    let mask = n >> 1;
    while (mask && (j & mask)) { j ^= mask; mask >>= 1; }
    j ^= mask;
  }
  for (let size = 2; size <= n; size *= 2) {
    const half = size >> 1;
    for (let k = 0; k < half; k++) {
      const angle = -2 * Math.PI * k / size, wr = Math.cos(angle), wi = Math.sin(angle);
      for (let i = k; i < n; i += size) {
        const j = i + half, tr = wr * re[j] - wi * im[j], ti = wr * im[j] + wi * re[j];
        re[j] = re[i] - tr; im[j] = im[i] - ti; re[i] += tr; im[i] += ti;
      }
    }
  }
  return Array.from({length: n / 2}, (_, i) => 20 * Math.log10(Math.max(1e-8, Math.hypot(re[i], im[i]) / (n / 4))));
}

const spectrumColors = [[19,29,27], [52,48,62], [156,61,70], [237,121,69], [255,220,148]];
function colorAt(value) {
  const t = Math.min(0.99999, Math.max(0, (value + 80) / 60)) * (spectrumColors.length - 1);
  const i = Math.floor(t), f = t - i;
  return spectrumColors[i].map((v, channel) => Math.round(v + f * (spectrumColors[i+1][channel] - v)));
}

function drawPlots() {
  if ($('#lab-page').hidden) return;
  const generation = ++drawing;
  const data = tracks[currentTrack];
  const wave = canvasSize($('#wave'));
  const spectrum = canvasSize($('#spectrum'));
  drawGrid(wave.ctx, wave.width, wave.height, 4);
  drawGrid(spectrum.ctx, spectrum.width, spectrum.height, 4);
  const duration = data?.duration || 0;
  $('#timeline').replaceChildren(...Array.from({ length: 6 }, (_, i) => {
    const label = document.createElement('span'); label.textContent = `${(duration * i / 5).toFixed(1)} s`; return label;
  }));
  if (!data) return;
  const samples = data.samples;
  const { ctx, width, height } = wave;
  ctx.strokeStyle = currentTrack === 'output' ? '#a0b992' : currentTrack === 'reference' ? '#ffdc94' : '#e9a27a';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x < width; x++) {
    const start = Math.floor(x * samples.length / width);
    const end = Math.min(samples.length, Math.max(start + 1, Math.floor((x+1) * samples.length / width)));
    let lo = 0, hi = 0;
    for (let i = start; i < end; i++) { lo = Math.min(lo, samples[i]); hi = Math.max(hi, samples[i]); }
    ctx.moveTo(x + 0.5, (1 - hi) * height / 2); ctx.lineTo(x + 0.5, (1 - lo) * height / 2);
  }
  ctx.stroke();
  requestAnimationFrame(() => {
    if (generation !== drawing) return;
    const columns = Math.min(520, spectrum.width), rows = 256;
    const surface = document.createElement('canvas'); surface.width = columns; surface.height = rows;
    const temp = surface.getContext('2d'), image = temp.createImageData(columns, rows);
    for (let x = 0; x < columns; x++) {
      const frame = fftMagnitude(samples, Math.round((samples.length - 512) * x / Math.max(1, columns - 1)));
      for (let y = 0; y < rows; y++) {
        const color = colorAt(frame[rows - 1 - y]);
        const offset = (y * columns + x) * 4;
        image.data.set([...color, 255], offset);
      }
    }
    temp.putImageData(image, 0, 0);
    spectrum.ctx.drawImage(surface, 0, 0, spectrum.width, spectrum.height);
    spectrum.ctx.strokeStyle = '#52625560'; spectrum.ctx.lineWidth = 0.6;
    for (let i = 1; i < 4; i++) { spectrum.ctx.beginPath(); spectrum.ctx.moveTo(0, spectrum.height*i/4); spectrum.ctx.lineTo(spectrum.width, spectrum.height*i/4); spectrum.ctx.stroke(); }
  });
}

function navigate(page) {
  if (!['lab', 'compare', 'experiments'].includes(page)) page = 'lab';
  if (page !== 'lab') audio.pause();
  $$('.page').forEach((section) => section.hidden = section.id !== `${page}-page`);
  $$('.nav-link').forEach((button) => button.classList.toggle('active', button.dataset.page === page));
  if (page === 'lab') requestAnimationFrame(drawPlots);
  if (page === 'compare') renderComparison();
  window.scrollTo(0, 0);
}

function formatMetric(value, name) { return value == null ? '—' : Number(value).toFixed(metricInfo[name][2]); }

function buildStats() {
  if (!results) return;
  const common = Boolean(results.fair_test);
  const rows = results.fair_test || results.val;
  $('#overview-split-label').textContent = common ? 'ORTAK TEST SONUÇLARI' : 'DOĞRULAMA SONUÇLARI';
  const titles = ['PESQ · Konuşma kalitesi', 'STOI · Anlaşılırlık', 'SI-SDR · Sinyal ayrımı', common ? 'CPU RTF · İşlem hızı' : 'RTF · İşlem hızı'];
  $('#metric-cards').replaceChildren(...metricKeys.map((key, index) => {
    const config = metricInfo[key];
    const available = rows.filter((row) => row[key] != null);
    const winner = available.reduce((best, row) => key === 'rtf' ? row[key] < best[key] ? row : best : row[key] > best[key] ? row : best);
    const article = document.createElement('article'); article.className = 'metric-card';
    article.innerHTML = `<header>${titles[index]}<b>${key === 'rtf' ? '↓' : '↑'}</b></header><strong>${formatMetric(winner[key], key)} ${key === 'sisdr' ? '<span>dB</span>' : ''}</strong><small>${winner.name} · ${common ? 'test' : 'val'}</small><div class="mini-bar"><i style="width:${Math.min(100, winner[key]/config[3]*100)}%"></i></div>`;
    return article;
  }));
}

function renderComparison() {
  if (!results) return;
  const common = split === 'fair_test';
  if (!common && metric === 'rtf_gpu') metric = 'rtf';
  const rows = results[split], config = metricInfo[metric];
  const columns = common ? [...metricKeys, 'rtf_gpu'] : metricKeys;
  $('#rtf-tab').textContent = common ? 'CPU RTF' : 'RTF';
  $('#rtf-column').textContent = common ? 'CPU RTF ↓' : 'RTF ↓';
  $('#gpu-rtf-column').hidden = !common;
  $('[data-metric="rtf_gpu"]').hidden = !common;
  $$('#metric-tabs button').forEach(b => b.classList.toggle('active', b.dataset.metric === metric));
  $('#chart-title').textContent = common && metric === 'rtf' ? 'CPU RTF' : config[0];
  $('#chart-description').textContent = common && metric === 'rtf' ? 'Aynı CPU üzerinde işlem süresi / ses süresi · düşük daha iyi' : config[1];
  $('#comparison-note').textContent = common ? '824 kayıt, aynı Intel i5-11400H işlemci, dört PyTorch iş parçacığı ve ortak native CPU hesaplama protokolü. GPU RTF, RTX 3050 Laptop GPU üzerinde ölçülen üç sinir ağı için raporlanır. Model yükleme, ısınma ve dosya G/Ç süreleri ölçüme dahil değildir. GTCRN E4 önceki ortak test ölçümüdür. Laboratuvarda kullanılan GTCRN E6 (epoch 5) için ortak test sonuçları bekleniyor; doğrulama skorları Doğrulama sekmesindedir.' : 'RTF değerleri deneylerin kendi donanımında ölçülmüştür. Ortak hız karşılaştırması için Ortak test sekmesini kullan.';
  const valid = rows.filter((row) => row[metric] != null);
  const max = Math.max(config[3], ...valid.map((row) => row[metric]));
  const best = (key) => { const numbers = rows.map(row => row[key]).filter(v => v != null); return key.startsWith('rtf') ? Math.min(...numbers) : Math.max(...numbers); };
  $('#chart').replaceChildren(...valid.map((row) => {
    const element = document.createElement('div'); element.className = 'bar-row';
    element.innerHTML = `<span>${row.name}</span><div class="bar-track"><i class="${row[metric] === best(metric) ? 'best' : ''}" style="width:${Math.max(1,row[metric]/max*100)}%"></i></div><span class="bar-value">${formatMetric(row[metric],metric)}</span>`;
    return element;
  }));
  $('#results-table').replaceChildren(...rows.map((row) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${row.name}</td>${columns.map(key => `<td class="${row[key] != null && row[key] === best(key) ? 'best-val' : ''}">${formatMetric(row[key],key)}</td>`).join('')}<td>${row.params}</td>`;
    return tr;
  }));
}

function renderExperiments() {
  const entries = [
    ['Spectral Gating', 'Kilitli DSP ayarı', 'stationary=True · prop_decrease=0.75 · n_std_thresh_stationary=1.5. PESQ 1.8188 (val), 2.3432 (test).'],
    ['2D STFT U-Net', 'Mali · Scratch · 20 epoch', 'İki pilot kayıp deneyi. Seçilen compressed hybrid kaybıyla eğitim tamamlandı. PESQ 2.4222 (val), 2.7190 (test).'],
    ['Demucs dns48', 'Bayram · E0, E1, E3, E5, E6, E7 deneyleri', 'E6 fine-tune için PESQ 2.5559 (val), 2.7911 (ortak test). E0 zero-shot ile kıyaslanabilir.'],
    ['GTCRN DNS3', 'Caner · E0–E7', 'E6 epoch 5 doğrulamada PESQ 2.2154 aldı. Ortak testteki GTCRN E4 skoru 2.6660; E6 için ortak test ölçümü bekleniyor.']
  ];
  $('#experiment-list').replaceChildren(...entries.map(([name,title,description]) => {
    const article = document.createElement('article'); article.className = 'experiment-entry';
    article.innerHTML = `<strong>${name}</strong><div><b>${title}</b><p>${description}</p></div>`;
    return article;
  }));
}

$$('.nav-link').forEach(button => button.addEventListener('click', () => { location.hash = button.dataset.page; navigate(button.dataset.page); }));
$$('[data-go]').forEach(button => button.addEventListener('click', () => { location.hash = button.dataset.go; navigate(button.dataset.go); }));
window.addEventListener('hashchange', () => navigate(location.hash.slice(1)));
$$('.model').forEach(button => button.addEventListener('click', () => { selectedModel = button.dataset.model; showError(); refreshModelStatus(); }));
$$('.track').forEach(button => button.addEventListener('click', () => switchTrack(button.dataset.track)));
$('#dropzone').addEventListener('click', event => { if (event.target !== $('#file-input') && !busy && !recorder) $('#file-input').click(); });
$('#dropzone').addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); if (!busy && !recorder) $('#file-input').click(); } });
$('#dropzone').addEventListener('dragover', event => { event.preventDefault(); $('#dropzone').classList.add('dragging'); });
$('#dropzone').addEventListener('dragleave', () => $('#dropzone').classList.remove('dragging'));
$('#dropzone').addEventListener('drop', event => { event.preventDefault(); $('#dropzone').classList.remove('dragging'); if (!busy && !recorder && event.dataTransfer.files[0]) setSource(event.dataTransfer.files[0], event.dataTransfer.files[0].name); });
$('#file-input').addEventListener('change', event => { if (event.target.files[0]) setSource(event.target.files[0], event.target.files[0].name); event.target.value = ''; });
$('#record-button').addEventListener('click', recordAudio);
const demoSelect = $('#demo-select');
demoSelect.replaceChildren(...Object.entries(demos).map(([kind, demo]) => new Option(demo.label, kind)));
demoSelect.addEventListener('change', () => loadSample(demoSelect.value));
$('#sample-button').addEventListener('click', () => loadSample(demoSelect.value));
$('#process-button').addEventListener('click', processAudio);
$('#play-button').addEventListener('click', () => { if (!audio.paused) audio.pause(); else audio.play().catch(() => showError('Ses oynatılamadı.')); });
$('#restart-button').addEventListener('click', () => { if (tracks[currentTrack]) audio.currentTime = 0; });
$('#seek').addEventListener('input', event => { if (tracks[currentTrack]) audio.currentTime = Number(event.target.value) / 1000 * tracks[currentTrack].duration; });
$$('.graph').forEach(graph => graph.addEventListener('click', event => { const rect = graph.getBoundingClientRect(); if (tracks[currentTrack]) audio.currentTime = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * tracks[currentTrack].duration; }));
['play','pause','timeupdate','ended','loadedmetadata'].forEach(event => audio.addEventListener(event, updateTransport));
$('#split-tabs').addEventListener('click', event => { if (!event.target.dataset.split) return; split = event.target.dataset.split; $$('#split-tabs button').forEach(b => b.classList.toggle('active', b.dataset.split === split)); renderComparison(); });
$('#metric-tabs').addEventListener('click', event => { if (!event.target.dataset.metric) return; metric = event.target.dataset.metric; $$('#metric-tabs button').forEach(b => b.classList.toggle('active', b.dataset.metric === metric)); renderComparison(); });
let resizeTimer;
window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawPlots, 100); });
fetch('/static/results.json').then(response => response.json()).then(data => {
  results = data;
  if (data.fair_test) {
    split = 'fair_test';
    $('[data-split="fair_test"]').hidden = false;
    $$('#split-tabs button').forEach(b => b.classList.toggle('active', b.dataset.split === split));
  }
  buildStats();
  renderComparison();
}).catch(() => {});
renderExperiments();
connect();
loadSample('traffic');
navigate(location.hash.slice(1));
