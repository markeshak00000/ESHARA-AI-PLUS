/* ESHARA ACCESS LAB — browser-first educational prototype.
 * Camera frames are processed locally by MediaPipe. The custom KNN classifier
 * is trained only from samples explicitly recorded by the user.
 */
import { knnPredict, evaluateKnn } from './classifier.js';

const APP_VERSION = '1.1.0';
const DATA_KEY = 'eshara.access.dataset.v2';
const SETTINGS_KEY = 'eshara.access.settings.v1';
const LANGUAGES_KEY = 'eshara.access.languages.v1';
const MEDIAPIPE_VERSION = '1.2.3';
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const FRAME_COUNT = 12;
const SAMPLE_INTERVAL_MS = 95;
const MAX_SAMPLES = 140; // shared localStorage budget across all language packs
const FEATURE_SIZE = 132; // two hands × (wrist position + 21 normalized 3D points)
const $ = (id) => document.getElementById(id);

const el = {
  video: $('cameraVideo'), canvas: $('cameraCanvas'), frame: $('cameraFrame'), guide: $('cameraGuide'),
  start: $('startCameraBtn'), stop: $('stopCameraBtn'), cameraState: $('cameraState'), frameStatus: $('frameStatus'),
  feedback: $('cameraFeedback'), mirror: $('mirrorToggle'), handCount: $('handCount'), fps: $('fpsValue'), sessionTime: $('sessionTime'),
  cameraStateHome: $('systemCamera'), cameraStateHomeText: $('systemCameraText'), visionStateHome: $('systemVision'), visionStateHomeText: $('systemVisionText'),
  modelStateHome: $('systemModel'), modelStateHomeText: $('systemModelText'),
  prediction: $('predictionText'), predictionHint: $('predictionHint'), similarityText: $('similarityText'), similarityBar: $('similarityBar'),
  modelPill: $('liveModelState'), phrase: $('phraseOutput'), append: $('appendPhraseBtn'), clearPhrase: $('clearPhraseBtn'), speak: $('speakBtn'),
  signName: $('signNameInput'), signSource: $('signSourceInput'), addSign: $('addSignBtn'), classSelect: $('classSelect'),
  consent: $('captureConsent'), record: $('recordSampleBtn'), captureProgress: $('captureProgress'), captureMessage: $('captureMessage'),
  train: $('trainModelBtn'), clearClass: $('clearClassBtn'), trainingFeedback: $('trainingFeedback'),
  homeClassCount: $('homeClassCount'), homeSampleCount: $('homeSampleCount'), homeModelState: $('homeModelState'), homeModelHint: $('homeModelHint'), homePackCount: $('homePackCount'),
  trainingClassCount: $('trainingClassCount'), trainingSampleCount: $('trainingSampleCount'), trainingStatus: $('trainingStatus'), progressList: $('datasetProgressList'),
  dataSamples: $('dataTotalSamples'), dataClasses: $('dataTotalClasses'), dataAccuracy: $('dataAccuracy'), storageState: $('storageState'),
  classChart: $('classChart'), evaluationResult: $('evaluationResult'), runEvaluation: $('runEvaluationBtn'),
  languageGrid: $('languageGrid'), addLanguage: $('addLanguageBtn'), dictionaryCount: $('dictionaryCount'), activeLanguageName: $('activeLanguageName'),
  activeLanguageStatus: $('activeLanguageStatus'), vocabularyList: $('vocabularyList'), dictionarySearch: $('dictionarySearch'), signVideoInput: $('signVideoInput'),
  reverseText: $('reverseText'), translateText: $('translateTextBtn'), clearReverse: $('clearReverseBtn'), reverseResults: $('reverseResults'), reverseCount: $('reverseCount'),
  export: $('exportDataBtn'), import: $('importDataInput'), deleteAll: $('deleteAllDataBtn'), backupMessage: $('backupMessage'),
  darkToggle: $('darkModeToggle'), contrastToggle: $('contrastToggle'), largeTextToggle: $('largeTextToggle'), speechToggle: $('speechToggle'),
  install: $('installBtn'), installFromSettings: $('installFromSettingsBtn'), connection: $('connectionStatus'), toast: $('toast'),
  modal: $('modalBackdrop'), modalTitle: $('modalTitle'), modalBody: $('modalBody'), modalConfirm: $('confirmModalBtn'), modalCancel: $('cancelModalBtn'), modalClose: $('closeModalBtn')
};

const storedDataState = loadDataset();
let activeLanguage = storedDataState.activeLanguage || 'ESL';
let allPacks = storedDataState.packs || { ESL: emptyPack() };
let dataset = allPacks[activeLanguage] || emptyPack();
let settings = loadSettings();
let languages = loadLanguages();
let cameraStream = null;
let handLandmarker = null;
let DrawingUtilsClass = null;
let handConnections = null;
let drawingUtils = null;
let visionReady = false;
let visionLoading = false;
let animationId = 0;
let lastVideoTime = -1;
let lastSampleAt = 0;
let lastFpsAt = 0;
let fpsFrames = 0;
let latestFrameFeatures = null;
let sequenceBuffer = [];
let captureFrames = [];
let isCapturing = false;
let captureStartedAt = 0;
let captureTimeout = 0;
let modelReady = dataset.labels.length > 0 && dataset.labels.every(label => dataset.samples.filter(sample => sample.label === label).length >= 3);
let validationMetrics = null;
let predictionHistory = [];
let currentPrediction = null;
let phrase = [];
let cameraStartedAt = 0;
let toastTimer = 0;
let pendingVideoLabel = '';
let deferredInstallPrompt = null;
let modalAction = null;
let currentQuizIndex = 0;
let quizScore = 0;
let quizAnswered = false;
let sessionTicker = 0;
const videoObjectUrls = new Map();

const defaultLanguages = [
  { id: 'ESL', code: 'ESL', name: 'لغة الإشارة المصرية', region: 'مصر', status: 'active', note: 'حزمة تجريبية. يجب مراجعة كل مفردة محليًا مع مستخدمي اللغة.' },
  { id: 'ASL', code: 'ASL', name: 'لغة الإشارة الأمريكية', region: 'الولايات المتحدة وأجزاء من كندا', status: 'planned', note: 'تحتاج بيانات ASL مستقلة وفيديوهات موثقة.' },
  { id: 'BSL', code: 'BSL', name: 'لغة الإشارة البريطانية', region: 'المملكة المتحدة', status: 'planned', note: 'ليست نسخة من ASL؛ تحتاج بيانات BSL مستقلة.' },
  { id: 'LSF', code: 'LSF', name: 'لغة الإشارة الفرنسية', region: 'فرنسا ومجتمعات أخرى', status: 'planned', note: 'تحتاج قاموسًا وبيانات مصنفة خاصة بها.' },
  { id: 'DGS', code: 'DGS', name: 'لغة الإشارة الألمانية', region: 'ألمانيا', status: 'planned', note: 'تحتاج بيانات DGS ومراجعة من المجتمع.' },
  { id: 'LIBRAS', code: 'LIBRAS', name: 'لغة الإشارة البرازيلية', region: 'البرازيل', status: 'planned', note: 'تحتاج بيانات Libras مستقلة.' },
  { id: 'ISL-IN', code: 'ISL-IN', name: 'لغة الإشارة الهندية', region: 'الهند', status: 'planned', note: 'تحتاج بيانات ISL خاصة بالمجتمع الهندي.' },
  { id: 'SA-SL', code: 'SA-SL', name: 'لغة الإشارة السعودية', region: 'السعودية', status: 'planned', note: 'تحتاج مفردات معتمدة ومراجعة محلية.' },
  { id: 'JSL', code: 'JSL', name: 'لغة الإشارة اليابانية', region: 'اليابان', status: 'planned', note: 'حزمة مستقلة تحتاج بيانات JSL موثقة.' },
  { id: 'LSE', code: 'LSE', name: 'لغة الإشارة الإسبانية', region: 'إسبانيا', status: 'planned', note: 'حزمة مستقلة تحتاج بيانات LSE موثقة.' },
  { id: 'AUSLAN', code: 'AUSLAN', name: 'لغة الإشارة الأسترالية', region: 'أستراليا', status: 'planned', note: 'حزمة مستقلة تحتاج بيانات Auslan موثقة.' },
  { id: 'NZSL', code: 'NZSL', name: 'لغة الإشارة النيوزيلندية', region: 'نيوزيلندا', status: 'planned', note: 'حزمة مستقلة تحتاج بيانات NZSL موثقة.' },
  { id: 'LIS', code: 'LIS', name: 'لغة الإشارة الإيطالية', region: 'إيطاليا', status: 'planned', note: 'حزمة مستقلة تحتاج بيانات LIS موثقة.' },
  { id: 'NGT', code: 'NGT', name: 'لغة الإشارة الهولندية', region: 'هولندا', status: 'planned', note: 'حزمة مستقلة تحتاج بيانات NGT موثقة.' }
];

const quizQuestions = [
  { q: 'أي عبارة تصف لغات الإشارة بدقة؟', options: ['لغة واحدة موحدة في كل العالم', 'لغات طبيعية مختلفة لها مفردات وقواعد', 'مجموعة إيماءات عشوائية فقط', 'ترجمة حرفية للكلام المنطوق'], answer: 1, explain: 'لغات الإشارة لغات طبيعية مستقلة، ولا توجد لغة إشارة عالمية واحدة.' },
  { q: 'ما الذي يخرجه Hand Landmarker؟', options: ['المعنى اللغوي الكامل', 'ترجمة الجملة إلى العربية', 'نقاطًا مرجعية لليد ومعلومات عنها', 'نطقًا صوتيًا تلقائيًا'], answer: 2, explain: 'MediaPipe يحدد نقاط اليد؛ نموذج التصنيف المنفصل هو الذي يتعلم ربط الأنماط بالتسميات.' },
  { q: 'لماذا نسجل عينات متنوعة؟', options: ['لزيادة حجم الملف فقط', 'حتى لا يتعلم النظام ظروف تصوير واحدة فقط', 'لإلغاء الاختبار', 'لمنع اختلاف أداء الأشخاص'], answer: 1, explain: 'تغيير الزاوية والإضاءة والخلفية والأشخاص يساعد على اختبار قدرة النموذج على التعميم.' },
  { q: 'ما السلوك الصحيح عند تسجيل فيديو لشخص آخر؟', options: ['نشره تلقائيًا', 'استخدامه دون إخباره', 'الحصول على موافقة واضحة واحترام حقوقه', 'إزالة اسم صاحبه ثم نشره'], answer: 2, explain: 'البيانات الحركية والمرئية تتطلب موافقة واضحة واحترام الخصوصية وحقوق صاحبها.' },
  { q: 'هل يمكن تحويل قاموس ASL مباشرة إلى BSL؟', options: ['نعم، الإشارات متطابقة', 'لا، لكل لغة مفرداتها وبنيتها', 'نعم، يكفي تغيير اسم اللغة', 'فقط إذا كان الموقع عربيًا'], answer: 1, explain: 'ASL وBSL لغتان مختلفتان؛ يجب توفير بيانات مستقلة لكل لغة.' }
];

function emptyPack() {
  return { labels: [], sources: {}, samples: [], updatedAt: null };
}
function sanitizePack(raw) {
  if (!raw || !Array.isArray(raw.labels) || !Array.isArray(raw.samples)) return emptyPack();
  const labels = raw.labels.filter(x => typeof x === 'string' && x.length <= 40).slice(0, 100);
  const allowed = new Set(labels);
  return {
    labels,
    sources: raw.sources && typeof raw.sources === 'object' ? raw.sources : {},
    samples: raw.samples.filter(s => allowed.has(s.label) && Array.isArray(s.frames) && s.frames.length === FRAME_COUNT && s.frames.every(f => Array.isArray(f) && f.length === FEATURE_SIZE && f.every(Number.isFinite))).slice(0, MAX_SAMPLES),
    updatedAt: raw.updatedAt || null
  };
}
function loadDataset() {
  try {
    const raw = JSON.parse(localStorage.getItem(DATA_KEY) || 'null');
    if (raw && raw.version === 3 && raw.packs && typeof raw.packs === 'object') {
      const packs = {};
      for (const [id, pack] of Object.entries(raw.packs)) packs[id] = sanitizePack(pack);
      if (!packs.ESL) packs.ESL = emptyPack();
      const active = packs[raw.activeLanguage] ? raw.activeLanguage : 'ESL';
      return { activeLanguage: active, packs };
    }
    // Keep an earlier single-language dataset compatible as the Egyptian pack.
    if (raw && raw.version === 2 && Array.isArray(raw.labels) && Array.isArray(raw.samples)) {
      return { activeLanguage: 'ESL', packs: { ESL: sanitizePack(raw) } };
    }
  } catch (error) { console.warn('تعذرت قراءة مجموعة البيانات:', error); }
  return { activeLanguage: 'ESL', packs: { ESL: emptyPack() } };
}

function saveDataset() {
  dataset.updatedAt = new Date().toISOString();
  allPacks[activeLanguage] = dataset;
  try {
    const serialized = JSON.stringify({ version: 3, activeLanguage, packs: allPacks });
    // localStorage commonly has a small per-site quota; leave a safety margin.
    if (serialized.length * 2 > 4_000_000) {
      showToast('اقتربت بياناتك من حد التخزين المحلي. صدّر نسخة وقلّل العينات قبل المتابعة.');
      return false;
    }
    localStorage.setItem(DATA_KEY, serialized);
    return true;
  } catch (error) {
    showToast('مساحة التخزين غير كافية. صدّر بياناتك أو قلّل عدد العينات.');
    console.error(error);
    return false;
  }
}
function loadSettings() {
  try { return { speech: true, ...(JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}')) }; }
  catch { return { speech: true }; }
}
function saveSettings() { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); }
function loadLanguages() {
  try {
    const saved = JSON.parse(localStorage.getItem(LANGUAGES_KEY) || 'null');
    if (Array.isArray(saved)) {
      const merged = new Map(defaultLanguages.map(item => [item.id, item]));
      for (const item of saved) {
        if (item && typeof item.id === 'string' && typeof item.name === 'string') {
          merged.set(item.id, { ...merged.get(item.id), ...item });
        }
      }
      return [...merged.values()];
    }
  } catch { /* use defaults */ }
  return [...defaultLanguages];
}
function saveLanguages() { localStorage.setItem(LANGUAGES_KEY, JSON.stringify(languages)); }

function showToast(message) {
  el.toast.textContent = message;
  el.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.remove('show'), 3000);
}
function setFeedback(message, isError = false) {
  el.feedback.textContent = message;
  el.feedback.classList.toggle('error', isError);
}
function setTrainingFeedback(message, isError = false) {
  el.trainingFeedback.textContent = message;
  el.trainingFeedback.style.background = isError ? '#fff1ef' : '';
  el.trainingFeedback.style.color = isError ? '#b56b61' : '';
}
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}
function navigate(view) {
  const target = $(`view-${view}`);
  if (!target) return;
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v === target));
  document.querySelectorAll('[data-view]').forEach(btn => btn.classList.toggle('active', btn.dataset.view === view));
  const names = { home: 'الرئيسية', studio: 'الاستوديو المباشر', training: 'مختبر التدريب', dictionary: 'قاموس الإشارات', reverse: 'التواصل العكسي', academy: 'أكاديمية المعرفة', data: 'البيانات والتقييم', settings: 'الإعدادات والخصوصية' };
  $('viewTitle').textContent = names[view] || 'إشارة';
  window.scrollTo({ top: 0, behavior: 'smooth' });
  if (view === 'dictionary') { renderVocabulary(); renderVocabularyVideos(); }
  if (view === 'data') renderDataPage();
  if (view === 'home') renderHomeStats();
}

document.addEventListener('click', event => {
  const viewButton = event.target.closest('[data-view]');
  if (viewButton) navigate(viewButton.dataset.view);
});

function updateConnection() {
  const online = navigator.onLine;
  el.connection.classList.toggle('offline', !online);
  el.connection.innerHTML = `<i></i>${online ? 'متصل' : 'غير متصل'}`;
}
window.addEventListener('online', updateConnection);
window.addEventListener('offline', updateConnection);
updateConnection();

function applySettings() {
  document.body.classList.toggle('dark-mode', Boolean(settings.dark));
  document.body.classList.toggle('high-contrast', Boolean(settings.contrast));
  document.body.classList.toggle('large-text', Boolean(settings.largeText));
  el.darkToggle.checked = Boolean(settings.dark);
  el.contrastToggle.checked = Boolean(settings.contrast);
  el.largeTextToggle.checked = Boolean(settings.largeText);
  el.speechToggle.checked = settings.speech !== false;
}
function updateSystemStatus() {
  el.cameraStateHome.className = `system-indicator ${cameraStream ? 'ok' : 'neutral'}`;
  el.cameraStateHomeText.textContent = cameraStream ? 'تعمل' : 'لم تبدأ';
  el.visionStateHome.className = `system-indicator ${visionReady ? 'ok' : visionLoading ? 'warn' : 'neutral'}`;
  el.visionStateHomeText.textContent = visionReady ? 'جاهز' : visionLoading ? 'يحمّل…' : 'لم يحمّل';
  el.modelStateHome.className = `system-indicator ${modelReady ? 'ok' : 'neutral'}`;
  el.modelStateHomeText.textContent = modelReady ? 'مدرّب' : 'بانتظار التدريب';
}
function renderHomeStats() {
  const sampleCount = dataset.samples.length;
  el.homeClassCount.textContent = dataset.labels.length.toLocaleString('ar-EG');
  el.homeSampleCount.textContent = sampleCount.toLocaleString('ar-EG');
  el.homePackCount.textContent = Object.keys(allPacks).length.toLocaleString('ar-EG');
  el.homeModelState.textContent = modelReady ? 'جاهز' : 'غير مدرّب';
  el.homeModelHint.textContent = modelReady ? 'النموذج يستخدم بياناتك الحالية' : 'سجّل عينات ثم درّب النموذج';
  updateSystemStatus();
}

function updateTrainingViews() {
  const sampleCount = dataset.samples.length;
  el.trainingClassCount.textContent = dataset.labels.length.toLocaleString('ar-EG');
  el.trainingSampleCount.textContent = sampleCount.toLocaleString('ar-EG');
  el.trainingStatus.textContent = modelReady ? 'جاهز' : 'غير جاهز';
  el.homeClassCount.textContent = dataset.labels.length.toLocaleString('ar-EG');
  el.homeSampleCount.textContent = sampleCount.toLocaleString('ar-EG');
  el.homeModelState.textContent = modelReady ? 'جاهز' : 'غير مدرّب';
  el.homeModelHint.textContent = modelReady ? 'النموذج يستخدم بياناتك الحالية' : 'سجّل عينات ثم درّب النموذج';
  el.homePackCount.textContent = Object.keys(allPacks).length.toLocaleString('ar-EG');
  el.dataSamples.textContent = sampleCount.toLocaleString('ar-EG');
  el.dataClasses.textContent = dataset.labels.length.toLocaleString('ar-EG');
  el.dataAccuracy.textContent = validationMetrics ? `${validationMetrics.accuracy}%` : '—';
  updateSystemStatus();
  renderProgressList();
  renderVocabulary();
  renderLanguages();
  renderVocabularyVideos();
  renderDataPage();
  renderHomeStats();
}

function renderClassSelect() {
  const current = el.classSelect.value;
  el.classSelect.replaceChildren();
  if (!dataset.labels.length) {
    const option = document.createElement('option'); option.value = ''; option.textContent = 'لا توجد فئات بعد'; el.classSelect.append(option);
  } else {
    const placeholder = document.createElement('option'); placeholder.value = ''; placeholder.textContent = 'اختر إشارة لتسجيل عينة…'; el.classSelect.append(placeholder);
    for (const label of dataset.labels) { const option = document.createElement('option'); option.value = label; option.textContent = label; el.classSelect.append(option); }
    if (dataset.labels.includes(current)) el.classSelect.value = current;
  }
  updateRecordAvailability();
}

function renderProgressList() {
  if (!dataset.labels.length) {
    el.progressList.innerHTML = '<div class="empty-state compact"><span>⌁</span><b>لا توجد بيانات بعد</b><small>أضف فئة وسجّل عينات من الكاميرا.</small></div>';
    return;
  }
  el.progressList.innerHTML = '';
  for (const label of dataset.labels) {
    const count = dataset.samples.filter(sample => sample.label === label).length;
    const row = document.createElement('div'); row.className = 'dataset-progress-item';
    const top = document.createElement('div'); top.className = 'dataset-progress-top';
    const name = document.createElement('b'); name.textContent = label;
    const total = document.createElement('small'); total.textContent = `${count} عينة`;
    top.append(name, total);
    const track = document.createElement('div'); track.className = 'dataset-progress-bar';
    const bar = document.createElement('span'); bar.style.width = `${Math.min(100, count / 20 * 100)}%`; track.append(bar);
    row.append(top, track); el.progressList.append(row);
  }
}

function renderLanguages() {
  el.languageGrid.innerHTML = '';
  for (const lang of languages) {
    const card = document.createElement('article');
    card.className = `language-card ${lang.id === activeLanguage ? 'active-language' : ''}`;
    const top = document.createElement('div'); top.className = 'language-card-top';
    const code = document.createElement('span'); code.className = 'language-code'; code.textContent = lang.code;
    const status = document.createElement('span'); status.className = `language-status ${lang.status === 'active' ? 'available' : ''}`; status.textContent = lang.status === 'active' ? 'تجريبية' : lang.status === 'draft' ? 'حزمة مخصصة' : 'قالب فارغ';
    top.append(code, status);
    const name = document.createElement('b'); name.textContent = lang.name;
    const region = document.createElement('small'); region.textContent = lang.region || lang.note || 'حزمة قابلة للتخصيص';
    card.append(top, name, region);
    const pack = allPacks[lang.id] || emptyPack();
    const action = document.createElement('button'); action.type = 'button';
    action.className = lang.id === activeLanguage ? 'btn btn-outline btn-sm' : 'btn btn-secondary btn-sm';
    action.style.marginTop = 'auto';
    action.textContent = lang.id === activeLanguage ? 'الحزمة المفتوحة' : `فتح مساحة البيانات · ${pack.labels.length} فئة`;
    action.disabled = lang.id === activeLanguage;
    action.dataset.activateLanguage = lang.id;
    card.append(action);
    el.languageGrid.append(card);
  }
}

function renderVocabulary() {
  el.dictionaryCount.textContent = `${dataset.labels.length} مفردة`;
  const active = languages.find(x => x.id === activeLanguage) || languages[0];
  el.activeLanguageName.textContent = active?.name || 'حزمة اللغة';
  el.activeLanguageStatus.textContent = active?.status === 'active' ? `حزمة تجريبية محلية · ${dataset.labels.length} مفردة تحتاج مراجعة` : `مساحة بيانات مستقلة · ${dataset.labels.length} مفردة · لا توجد ترجمة جاهزة`;
  const query = normalizeArabic(el.dictionarySearch.value || '');
  const labels = dataset.labels.filter(label => normalizeArabic(label).includes(query));
  el.vocabularyList.innerHTML = '';
  if (!labels.length) {
    el.vocabularyList.innerHTML = '<div class="empty-state"><span>▤</span><b>لا توجد مفردات مطابقة</b><small>سجّل فئاتك في مختبر التدريب أو غيّر عبارة البحث.</small></div>';
    return;
  }
  for (const label of labels) {
    const count = dataset.samples.filter(sample => sample.label === label).length;
    const row = document.createElement('div'); row.className = 'vocabulary-row';
    const mark = document.createElement('span'); mark.className = 'vocabulary-mark'; mark.textContent = '✋';
    const info = document.createElement('div'); info.className = 'vocabulary-info';
    const title = document.createElement('b'); title.textContent = label;
    const meta = document.createElement('small'); meta.textContent = `${count} عينة · ${dataset.sources[label] || 'المصدر لم يُسجل بعد'}`;
    info.append(title, meta);
    const actions = document.createElement('div'); actions.className = 'vocabulary-actions';
    const videoBtn = document.createElement('button'); videoBtn.className = 'btn btn-secondary btn-sm'; videoBtn.type = 'button'; videoBtn.dataset.addVideo = label; videoBtn.textContent = '＋ فيديو شرح';
    const selectBtn = document.createElement('button'); selectBtn.className = 'btn btn-outline btn-sm'; selectBtn.type = 'button'; selectBtn.dataset.useLabel = label; selectBtn.textContent = 'استخدمها';
    actions.append(videoBtn, selectBtn); row.append(mark, info, actions); el.vocabularyList.append(row);
  }
}

function normalizeArabic(value) {
  return String(value || '').toLowerCase().normalize('NFKC').replace(/[\u064B-\u065F\u0670\u0640]/g, '').replace(/[إأآٱ]/g, 'ا').replace(/ى/g, 'ي').replace(/ة/g, 'ه').replace(/[^\p{L}\p{N}\s]/gu, ' ').replace(/\s+/g, ' ').trim();
}

function renderDataPage() {
  if (!el.classChart) return;
  const counts = dataset.labels.map(label => ({ label, count: dataset.samples.filter(s => s.label === label).length }));
  el.classChart.innerHTML = '';
  if (!counts.length) {
    el.classChart.innerHTML = '<div class="empty-state compact"><span>▥</span><b>لا توجد بيانات لعرضها</b><small>بعد تسجيل العينات ستظهر مقارنة الفئات هنا.</small></div>';
  } else {
    const max = Math.max(1, ...counts.map(x => x.count));
    for (const item of counts) {
      const row = document.createElement('div'); row.className = 'chart-row';
      const top = document.createElement('div'); top.className = 'chart-row-top';
      const name = document.createElement('b'); name.textContent = item.label;
      const amount = document.createElement('small'); amount.textContent = `${item.count} عينة`;
      top.append(name, amount);
      const track = document.createElement('div'); track.className = 'chart-track';
      const bar = document.createElement('span'); bar.style.width = `${item.count / max * 100}%`; track.append(bar);
      row.append(top, track); el.classChart.append(row);
    }
  }
  if (validationMetrics) {
    el.evaluationResult.innerHTML = `<strong>${validationMetrics.accuracy}%</strong><span>دقة اختبار داخلية · ${validationMetrics.tested} عينة من ${validationMetrics.classes} فئة</span>`;
  } else {
    el.evaluationResult.innerHTML = '<strong>—</strong><span>لم يُنفذ اختبار بعد.</span>';
  }
}

function addLabel() {
  const label = el.signName.value.trim().replace(/\s+/g, ' ');
  if (!label) return setTrainingFeedback('اكتب اسم الإشارة أولًا.', true);
  if (label.length > 40) return setTrainingFeedback('اختصر الاسم إلى 40 حرفًا.', true);
  if (dataset.labels.includes(label)) { el.classSelect.value = label; return showToast('هذه الفئة موجودة بالفعل.'); }
  if (dataset.labels.length >= 100) return setTrainingFeedback('وصلت إلى الحد الأقصى للفئات في هذه النسخة.', true);
  dataset.labels.push(label);
  dataset.sources[label] = el.signSource.value.trim() || 'لم يُحدد مصدر توثيق بعد';
  if (!saveDataset()) { dataset.labels.pop(); delete dataset.sources[label]; return; }
  el.signName.value = ''; el.signSource.value = ''; renderClassSelect(); el.classSelect.value = label;
  invalidateModel(); updateTrainingViews();
  setTrainingFeedback(`أُضيفت فئة «${label}». سجّل عيّنات حركية مختلفة لها.`);
  showToast('تمت إضافة الفئة إلى مجموعتك.');
}

function normalizeHand(landmarks) {
  if (!Array.isArray(landmarks) || landmarks.length !== 21) return null;
  const wrist = landmarks[0];
  let scale = 0;
  for (const p of landmarks) scale = Math.max(scale, Math.hypot(p.x - wrist.x, p.y - wrist.y, p.z - wrist.z));
  if (!Number.isFinite(scale) || scale < 0.0001) return null;
  const out = [wrist.x, wrist.y, wrist.z];
  for (const p of landmarks) out.push((p.x - wrist.x) / scale, (p.y - wrist.y) / scale, (p.z - wrist.z) / scale);
  return out.length === 66 && out.every(Number.isFinite) ? out : null;
}
function frameFeatures(result) {
  const hands = [];
  for (const hand of (result?.landmarks || [])) {
    const vector = normalizeHand(hand);
    if (vector) hands.push({ x: hand.reduce((s,p) => s + p.x, 0) / hand.length, vector });
  }
  hands.sort((a,b) => a.x - b.x);
  const zero = Array(66).fill(0);
  const left = hands[0]?.vector || zero;
  const right = hands[1]?.vector || zero;
  return [...left, ...right];
}

async function loadVision() {
  if (visionReady) return true;
  if (visionLoading) {
    while (visionLoading) await new Promise(resolve => setTimeout(resolve, 100));
    return visionReady;
  }
  visionLoading = true; updateSystemStatus();
  setFeedback('يتم تحميل محرك الرؤية وملف نموذج اليد لأول مرة…');
  try {
    const mp = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/vision_bundle.mjs`);
    DrawingUtilsClass = mp.DrawingUtils;
    handConnections = mp.HandLandmarker.HAND_CONNECTIONS;
    const vision = await mp.FilesetResolver.forVisionTasks(WASM_URL);
    const options = {
      baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
      runningMode: 'VIDEO', numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    };
    try { handLandmarker = await mp.HandLandmarker.createFromOptions(vision, options); }
    catch (gpuError) {
      console.warn('GPU delegate failed; retrying with CPU.', gpuError);
      options.baseOptions.delegate = 'CPU';
      handLandmarker = await mp.HandLandmarker.createFromOptions(vision, options);
    }
    visionReady = true;
    setFeedback('محرك الرؤية جاهز. يمكنك تشغيل الكاميرا الآن.');
    return true;
  } catch (error) {
    console.error(error);
    setFeedback('تعذر تحميل MediaPipe. تحقق من الإنترنت أو جرّب شبكة أخرى ثم أعد المحاولة.', true);
    showToast('فشل تحميل محرك الرؤية.');
    return false;
  } finally { visionLoading = false; updateSystemStatus(); }
}

async function startCamera() {
  if (cameraStream) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    setFeedback('المتصفح لا يدعم تشغيل الكاميرا هنا. افتح الموقع عبر HTTPS أو localhost وباستخدام Chrome أو Edge أو Safari حديث.', true);
    return;
  }
  el.start.disabled = true;
  const ready = await loadVision();
  if (!ready) { el.start.disabled = false; return; }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 30 } }
    });
    el.video.srcObject = cameraStream;
    await el.video.play();
    el.frame.classList.add('active');
    el.start.disabled = true; el.stop.disabled = false;
    el.cameraState.classList.add('active'); el.cameraState.innerHTML = '<i></i> تعمل';
    el.frameStatus.textContent = 'تحليل الإطارات';
    cameraStartedAt = Date.now(); lastFpsAt = performance.now(); fpsFrames = 0;
    sequenceBuffer = []; lastVideoTime = -1;
    drawingUtils = new DrawingUtilsClass(el.canvas.getContext('2d'));
    resizeCanvas();
    setFeedback('الكاميرا تعمل. ضع يدك كاملة داخل الإطار وانتظر ظهور نقاط التتبع.');
    updateRecordAvailability(); updateSystemStatus();
    sessionTicker = window.setInterval(updateSessionTime, 1000);
    loop();
  } catch (error) {
    console.error(error);
    cameraStream = null;
    el.start.disabled = false;
    const message = error.name === 'NotAllowedError' ? 'لم تسمح باستخدام الكاميرا. فعّل الإذن من إعدادات المتصفح.' : error.name === 'NotFoundError' ? 'لم يتم العثور على كاميرا متاحة على الجهاز.' : 'تعذر تشغيل الكاميرا. تأكد أنها ليست مستخدمة في تطبيق آخر.';
    setFeedback(message, true);
  }
}

function resizeCanvas() {
  if (!el.video.videoWidth) return;
  el.canvas.width = el.video.videoWidth;
  el.canvas.height = el.video.videoHeight;
  el.video.style.transform = el.mirror.checked ? 'scaleX(-1)' : 'scaleX(1)';
  el.canvas.style.transform = el.mirror.checked ? 'scaleX(-1)' : 'scaleX(1)';
}
function loop() {
  if (!cameraStream || !handLandmarker) return;
  if (el.video.readyState >= 2 && el.video.currentTime !== lastVideoTime) {
    lastVideoTime = el.video.currentTime;
    const now = performance.now();
    try {
      const result = handLandmarker.detectForVideo(el.video, now);
      drawHands(result);
      const count = result.landmarks?.length || 0;
      el.handCount.textContent = String(count);
      el.frameStatus.textContent = count ? `${count} يد مكتشفة` : 'ابحث عن اليد داخل الإطار';
      fpsFrames++;
      if (now - lastFpsAt >= 1000) {
        el.fps.textContent = String(Math.round(fpsFrames * 1000 / (now - lastFpsAt)));
        fpsFrames = 0; lastFpsAt = now;
      }
      const features = count ? frameFeatures(result) : null;
      latestFrameFeatures = features;
      let sequenceUpdated = false;
      if (features && now - lastSampleAt >= SAMPLE_INTERVAL_MS) {
        sequenceBuffer.push(features);
        sequenceUpdated = true;
        if (sequenceBuffer.length > FRAME_COUNT) sequenceBuffer.shift();
        lastSampleAt = now;
      }
      if (isCapturing && features && now - captureStartedAt >= 0) {
        if (!captureFrames.length || now - (captureFrames._lastAt || 0) >= SAMPLE_INTERVAL_MS) {
          captureFrames.push(features);
          captureFrames._lastAt = now;
          const progress = Math.min(100, captureFrames.length / FRAME_COUNT * 100);
          el.captureProgress.style.width = `${progress}%`;
          el.captureMessage.textContent = `تم التقاط ${captureFrames.length} من ${FRAME_COUNT} إطارًا`;
          if (captureFrames.length >= FRAME_COUNT) finishCapture();
        }
      }
      if (sequenceUpdated && !isCapturing && modelReady && sequenceBuffer.length === FRAME_COUNT) maybePredict(sequenceBuffer);
      if (!count && !isCapturing) setLivePrediction(null);
    } catch (error) { console.error('Frame processing error:', error); }
  }
  animationId = requestAnimationFrame(loop);
}
function drawHands(result) {
  const ctx = el.canvas.getContext('2d');
  if (el.canvas.width !== el.video.videoWidth || el.canvas.height !== el.video.videoHeight) resizeCanvas();
  ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
  const connections = handConnections;
  if (connections && result.landmarks) {
    for (const landmarks of result.landmarks) {
      drawingUtils.drawConnectors(landmarks, connections, { color: '#49d5ba', lineWidth: 3 });
      drawingUtils.drawLandmarks(landmarks, { color: '#ecfffa', fillColor: '#188b80', lineWidth: 1, radius: 3 });
    }
  }
}
function stopCamera() {
  if (animationId) cancelAnimationFrame(animationId);
  animationId = 0;
  if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
  cameraStream = null;
  el.video.srcObject = null;
  el.frame.classList.remove('active');
  const ctx = el.canvas.getContext('2d'); ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
  el.start.disabled = false; el.stop.disabled = true;
  el.cameraState.classList.remove('active'); el.cameraState.innerHTML = '<i></i> متوقفة';
  el.frameStatus.textContent = 'بانتظار تشغيل الكاميرا';
  el.handCount.textContent = '0'; el.fps.textContent = '—';
  clearInterval(sessionTicker); el.sessionTime.textContent = '00:00';
  if (isCapturing) cancelCapture('تم إيقاف الكاميرا قبل اكتمال العينة.');
  setFeedback('أُوقفت الكاميرا. لم يتم رفع الفيديو إلى خادم التطبيق.');
  sequenceBuffer = []; latestFrameFeatures = null;
  updateRecordAvailability(); updateSystemStatus();
}
function updateSessionTime() {
  if (!cameraStartedAt) return;
  const seconds = Math.max(0, Math.floor((Date.now() - cameraStartedAt) / 1000));
  el.sessionTime.textContent = `${String(Math.floor(seconds/60)).padStart(2,'0')}:${String(seconds%60).padStart(2,'0')}`;
}

function updateRecordAvailability() {
  el.record.disabled = !cameraStream || !el.classSelect.value || !el.consent.checked || isCapturing;
  if (!el.consent.checked) el.captureMessage.textContent = 'وافق على حفظ نقاط الحركة محليًا قبل التسجيل.';
  else if (!cameraStream) el.captureMessage.textContent = 'شغّل الكاميرا أولًا.';
  else if (!el.classSelect.value) el.captureMessage.textContent = 'اختر فئة الإشارة أولًا.';
  else if (!isCapturing) el.captureMessage.textContent = 'جاهز لتسجيل عينة جديدة.';
}
function startCapture() {
  if (!cameraStream) return setTrainingFeedback('شغّل الكاميرا أولًا.', true);
  if (!el.consent.checked) return setTrainingFeedback('يجب الموافقة على حفظ نقاط حركة اليد محليًا قبل التسجيل.', true);
  const label = el.classSelect.value;
  if (!label) return setTrainingFeedback('اختر فئة الإشارة التي تسجلها.', true);
  const allSampleCount = Object.values(allPacks).reduce((sum, pack) => sum + (pack?.samples?.length || 0), 0);
  if (allSampleCount >= MAX_SAMPLES) return setTrainingFeedback(`وصلت إلى حد النسخة المحلية (${MAX_SAMPLES} عينة موزعة على كل حزم اللغات). صدّر بياناتك قبل حذف أو استبدال عينات.`, true);
  isCapturing = true; captureFrames = []; captureFrames._lastAt = 0; captureStartedAt = performance.now();
  el.captureProgress.style.width = '0%'; el.record.textContent = '● جارٍ التسجيل…'; el.record.disabled = true;
  el.captureMessage.textContent = 'نفّذ الإشارة بهدوء أمام الكاميرا.';
  setTrainingFeedback(`نسجل الآن عينة لفئة «${label}». حافظ على ظهور اليد طوال مدة الالتقاط.`);
  clearTimeout(captureTimeout);
  captureTimeout = setTimeout(() => { if (isCapturing) cancelCapture('لم تُلتقط إطارات كافية. ثبّت اليد داخل الإطار وحاول مرة أخرى.'); }, 6500);
}
function finishCapture() {
  if (!isCapturing) return;
  clearTimeout(captureTimeout);
  const label = el.classSelect.value;
  const frames = captureFrames.slice(0, FRAME_COUNT).map(frame => frame.map(n => Number(n.toFixed(4))));
  isCapturing = false; captureFrames = [];
  if (frames.length !== FRAME_COUNT) return cancelCapture('لم تكتمل العينة. حاول مجددًا.');
  dataset.samples.push({ label, frames, createdAt: new Date().toISOString(), source: dataset.sources[label] || '', captureDevice: 'browser-camera' });
  if (!saveDataset()) { dataset.samples.pop(); }
  else {
    invalidateModel();
    updateTrainingViews();
    const count = dataset.samples.filter(s => s.label === label).length;
    setTrainingFeedback(`حُفظت العينة رقم ${count} للفئة «${label}». سجّل عينات أخرى مع تغيير بسيط في الزاوية والمسافة والإيقاع.`);
    showToast('تم حفظ عينة الحركة محليًا.');
  }
  el.captureProgress.style.width = '100%'; el.record.textContent = '● تسجيل عينة';
  updateRecordAvailability();
}
function cancelCapture(message) {
  clearTimeout(captureTimeout); isCapturing = false; captureFrames = [];
  el.captureProgress.style.width = '0%'; el.record.textContent = '● تسجيل عينة';
  el.captureMessage.textContent = message; updateRecordAvailability(); setTrainingFeedback(message, true);
}

function evaluateSplit() {
  return evaluateKnn(dataset.labels, dataset.samples);
}
function maybePredict(sequence) {
  const result = knnPredict(sequence, dataset.samples, true);
  if (!result) { predictionHistory = []; setLivePrediction(null); return; }
  predictionHistory.push(result.label);
  if (predictionHistory.length > 5) predictionHistory.shift();
  const votes = new Map(); predictionHistory.forEach(label => votes.set(label, (votes.get(label)||0)+1));
  const stable = [...votes.entries()].sort((a,b)=>b[1]-a[1])[0];
  if (stable && stable[1] >= 3) {
    const same = dataset.samples.filter(s => s.label === stable[0]);
    const current = knnPredict(sequence, same, false);
    currentPrediction = current ? { ...current, label: stable[0] } : result;
    setLivePrediction(currentPrediction);
  }
}
function setLivePrediction(result) {
  if (!result) {
    currentPrediction = null;
    el.prediction.textContent = '—'; el.predictionHint.textContent = modelReady ? 'لم تتطابق الحركة الحالية مع عيناتك بدرجة كافية.' : 'سجّل عينات لكل إشارة ثم جهّز النموذج.';
    el.similarityText.textContent = '—'; el.similarityBar.style.width = '0%';
    el.append.disabled = true; el.speak.disabled = true; return;
  }
  el.prediction.textContent = result.label;
  el.predictionHint.textContent = 'تعرّف النموذج على نمط يشبه إحدى عينات التدريب المحلية.';
  el.similarityText.textContent = `${result.similarity}% تشابه`;
  el.similarityBar.style.width = `${result.similarity}%`;
  el.append.disabled = false; el.speak.disabled = phrase.length === 0;
}
function invalidateModel() {
  modelReady = false; validationMetrics = null; predictionHistory = [];
  el.modelPill.textContent = 'يحتاج إعادة تدريب';
  el.modelPill.style.background = '#fbf4e8'; el.modelPill.style.color = '#ae874b';
  setLivePrediction(null); renderDataPage(); updateSystemStatus();
}
function trainModel() {
  const counts = dataset.labels.map(label => ({ label, count: dataset.samples.filter(s => s.label === label).length }));
  if (!counts.length) return setTrainingFeedback('أضف فئة واحدة على الأقل ثم سجّل عينات.', true);
  const weak = counts.filter(x => x.count < 3);
  if (weak.length) return setTrainingFeedback(`لا يمكن تجهيز النموذج بعد. تحتاج كل فئة إلى 3 عينات على الأقل. فئات تحتاج عينات: ${weak.map(x => `${x.label} (${x.count})`).join('، ')}`, true);
  const evaluation = evaluateSplit();
  if (!evaluation) return setTrainingFeedback('تعذر إنشاء مجموعة اختبار. أضف عينات أكثر لكل فئة.', true);
  validationMetrics = evaluation;
  modelReady = true;
  el.modelPill.textContent = 'مدرّب محليًا'; el.modelPill.style.background = '#e8f6ef'; el.modelPill.style.color = '#338b70';
  el.trainingStatus.textContent = 'جاهز';
  setTrainingFeedback(`اكتمل تجهيز نموذج KNN. الاختبار الداخلي الأولي: ${evaluation.accuracy}% (${evaluation.correct}/${evaluation.tested}). النتيجة تتأثر بصغر البيانات ولا تمثل أداءً عامًا.`);
  showToast('تم تجهيز نموذج التصنيف المحلي.');
  updateTrainingViews();
}
function runEvaluation() {
  if (dataset.labels.length < 1) return showToast('أضف فئات وعينات أولًا.');
  const evalResult = evaluateSplit();
  if (!evalResult) return showToast('يلزم 3 عينات على الأقل لكل فئة مؤهلة للاختبار.');
  validationMetrics = evalResult;
  renderDataPage();
  showToast(`نتيجة الاختبار الداخلي: ${evalResult.accuracy}%`);
}

function addPhraseToken() {
  if (!currentPrediction) return;
  phrase.push(currentPrediction.label);
  renderPhrase();
}
function renderPhrase() {
  el.phrase.innerHTML = '';
  if (!phrase.length) {
    const empty = document.createElement('span'); empty.className = 'empty-phrase'; empty.textContent = 'الإشارات التي تضيفها ستظهر هنا.'; el.phrase.append(empty);
  } else {
    phrase.forEach((word, index) => {
      const token = document.createElement('button'); token.type = 'button'; token.className = 'phrase-token'; token.textContent = `${word} ×`;
      token.title = 'إزالة الكلمة'; token.addEventListener('click', () => { phrase.splice(index,1); renderPhrase(); }); el.phrase.append(token);
    });
  }
  el.speak.disabled = phrase.length === 0;
}
function speakPhrase() {
  if (!settings.speech) return showToast('النطق معطّل من الإعدادات.');
  if (!('speechSynthesis' in window)) return showToast('هذا المتصفح لا يدعم النطق الصوتي.');
  if (!phrase.length) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(phrase.join('، '));
  utterance.lang = 'ar-EG'; utterance.rate = 0.9;
  const voices = window.speechSynthesis.getVoices();
  const arabicVoice = voices.find(v => v.lang?.toLowerCase().startsWith('ar-eg')) || voices.find(v => v.lang?.toLowerCase().startsWith('ar'));
  if (arabicVoice) utterance.voice = arabicVoice;
  window.speechSynthesis.speak(utterance);
}

// IndexedDB stores user-added educational sign videos separately from landmark data.
function openMediaDB() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('eshara-media', 1);
    request.onupgradeneeded = () => { const db = request.result; if (!db.objectStoreNames.contains('videos')) db.createObjectStore('videos'); };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}
async function saveSignVideo(label, file) {
  const db = await openMediaDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction('videos', 'readwrite');
    tx.objectStore('videos').put(file, label);
    tx.oncomplete = () => { db.close(); resolve(); };
    tx.onerror = () => { db.close(); reject(tx.error); };
  });
}
async function getSignVideoUrl(label) {
  if (videoObjectUrls.has(label)) return videoObjectUrls.get(label);
  const db = await openMediaDB();
  const blob = await new Promise((resolve, reject) => {
    const tx = db.transaction('videos', 'readonly');
    const req = tx.objectStore('videos').get(label);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
    tx.oncomplete = () => db.close();
  });
  if (!blob) return null;
  const url = URL.createObjectURL(blob); videoObjectUrls.set(label, url); return url;
}
async function renderReverseResults(words) {
  el.reverseResults.innerHTML = '';
  let matched = 0;
  for (const word of words) {
    const label = dataset.labels.find(x => normalizeArabic(x) === normalizeArabic(word));
    if (!label) continue;
    matched++;
    const card = document.createElement('article'); card.className = 'reverse-result-card';
    const title = document.createElement('b'); title.textContent = label;
    const meta = document.createElement('small'); meta.textContent = 'مفردة موجودة في قاموسك المحلي';
    card.append(title, meta);
    const videoUrl = await getSignVideoUrl(label).catch(() => null);
    if (videoUrl) {
      const video = document.createElement('video'); video.src = videoUrl; video.controls = true; video.playsInline = true; card.append(video);
    } else {
      const note = document.createElement('div'); note.className = 'missing-video'; note.textContent = 'لا يوجد فيديو شرح لهذه المفردة بعد. أضف فيديو موثقًا من صفحة القاموس.'; card.append(note);
    }
    el.reverseResults.append(card);
  }
  el.reverseCount.textContent = `${matched} مفردة مطابقة`;
  if (!matched) el.reverseResults.innerHTML = '<div class="empty-state"><span>⌕</span><b>لا توجد كلمات مطابقة في قاموسك</b><small>أضف الكلمات من مختبر التدريب أو وثّق مفرداتك أولًا.</small></div>';
}

async function renderVocabularyVideos() {
  const rows = [...el.vocabularyList.querySelectorAll('.vocabulary-row')];
  for (const row of rows) {
    const label = row.querySelector('[data-add-video]')?.dataset.addVideo;
    if (!label) continue;
    const url = await getSignVideoUrl(label).catch(() => null);
    if (url) {
      const btn = row.querySelector('[data-add-video]');
      if (btn) { btn.textContent = '▶ فيديو محفوظ'; btn.title = 'استبدال فيديو الشرح'; }
    }
  }
}

function normalizeSearchAndTranslate() {
  const raw = el.reverseText.value.trim();
  if (!raw) return showToast('اكتب عبارة أولًا.');
  const words = normalizeArabic(raw).split(' ').filter(Boolean);
  renderReverseResults(words);
}

function switchLanguagePack(id) {
  const language = languages.find(x => x.id === id);
  if (!language) return;
  if (id === activeLanguage) return;
  saveDataset();
  if (!allPacks[id]) allPacks[id] = emptyPack();
  activeLanguage = id;
  dataset = allPacks[id];
  validationMetrics = null;
  invalidateModel();
  saveDataset();
  renderClassSelect();
  updateTrainingViews();
  navigate('dictionary');
  showToast(`تم فتح مساحة بيانات ${language.name}. لا تحتوي على مفردات موثقة مسبقًا.`);
}
function addLanguagePack() {
  const name = window.prompt('اسم لغة الإشارة التي تريد إنشاء حزمة مستقلة لها:');
  if (!name || !name.trim()) return;
  const clean = name.trim().slice(0, 60);
  const codeInput = window.prompt('اختصار فريد للحزمة (مثل JSL):', clean.replace(/[^A-Za-z]/g,'').slice(0,8).toUpperCase() || 'CUSTOM');
  if (!codeInput) return;
  const code = codeInput.toUpperCase().replace(/[^A-Z0-9-]/g,'').slice(0,12);
  if (!code || languages.some(x => x.id.toLowerCase() === code.toLowerCase())) return showToast('اختصار غير صالح أو مستخدم بالفعل.');
  languages.push({ id: code, code, name: clean, region: 'يحدد لاحقًا', status: 'draft', note: 'تحتاج قاموسًا موثقًا ومقاطع تدريب ومراجعة من المجتمع.' });
  allPacks[code] = emptyPack();
  saveLanguages();
  switchLanguagePack(code);
  renderLanguages();
}
function exportDataset() {
  const payload = { app: 'ESHARA ACCESS LAB', version: APP_VERSION, exportedAt: new Date().toISOString(), activeLanguage, packs: allPacks, languages };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob); const a = document.createElement('a');
  a.href = url; a.download = `eshara-all-language-packs-${new Date().toISOString().slice(0,10)}.json`; a.click(); URL.revokeObjectURL(url);
  el.backupMessage.textContent = 'تم إنشاء نسخة JSON لحزم اللغات وبيانات التدريب. فيديوهات القاموس لا تدخل ضمن النسخة.';
}
function importDatasetFile(file) {
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) return showToast('حجم الملف أكبر من 25 ميجابايت.');
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const parsed = JSON.parse(String(reader.result));
      let importedPacks = {};
      if (parsed.packs && typeof parsed.packs === 'object') {
        for (const [id, pack] of Object.entries(parsed.packs)) importedPacks[id] = sanitizePack(pack);
      } else {
        const incoming = parsed.data || parsed;
        if (!Array.isArray(incoming.labels) || !Array.isArray(incoming.samples)) throw new Error('صيغة الملف غير معروفة.');
        importedPacks[activeLanguage] = sanitizePack(incoming);
      }
      const totalSamples = Object.values(importedPacks).reduce((sum, pack) => sum + pack.samples.length, 0);
      const totalLabels = Object.values(importedPacks).reduce((sum, pack) => sum + pack.labels.length, 0);
      if (!totalLabels || !totalSamples) throw new Error('لم يتم العثور على عينات متوافقة مع إصدار البيانات الحالي.');
      const mergedPacks = { ...allPacks, ...importedPacks };
      const mergedSampleCount = Object.values(mergedPacks).reduce((sum, pack) => sum + pack.samples.length, 0);
      if (mergedSampleCount > MAX_SAMPLES) throw new Error(`النسخة المحلية تستوعب ${MAX_SAMPLES} عينة إجمالًا. قلّل البيانات أو استخدم حزمًا أصغر ثم أعد الاستيراد.`);
      allPacks = mergedPacks;
      if (Array.isArray(parsed.languages)) {
        const byId = new Map(languages.map(x => [x.id, x]));
        parsed.languages.forEach(lang => { if (lang && typeof lang.id === 'string' && typeof lang.name === 'string') byId.set(lang.id, lang); });
        languages = [...byId.values()]; saveLanguages();
      }
      if (parsed.activeLanguage && allPacks[parsed.activeLanguage]) activeLanguage = parsed.activeLanguage;
      dataset = allPacks[activeLanguage] || emptyPack();
      if (!saveDataset()) return;
      invalidateModel(); validationMetrics = null; renderClassSelect(); updateTrainingViews();
      el.backupMessage.textContent = `تم استيراد ${totalSamples} عينة ضمن ${totalLabels} فئة موزعة على ${Object.keys(importedPacks).length} حزمة.`;
      showToast('تم استيراد البيانات. افتح كل حزمة وأعد تدريبها قبل الاستخدام.');
    } catch (error) { showToast(error.message || 'تعذر قراءة ملف البيانات.'); }
  };
  reader.readAsText(file);
}
function showConfirm(title, html, confirmText, action) {
  el.modalTitle.textContent = title; el.modalBody.innerHTML = html; el.modalConfirm.textContent = confirmText;
  modalAction = action; el.modal.hidden = false;
}
function closeModal() { el.modal.hidden = true; modalAction = null; }
function deleteAllData() {
  showConfirm('حذف بيانات الحزمة الحالية؟', `سيتم حذف الفئات والعينات الخاصة بحزمة ${escapeHtml(activeLanguage)} من هذا المتصفح فقط. لا يمكن التراجع بعد التأكيد. احتفظ بنسخة JSON أولًا.`, 'حذف بيانات الحزمة', () => {
    dataset = emptyPack(); allPacks[activeLanguage] = dataset;
    saveDataset(); invalidateModel(); validationMetrics = null; renderClassSelect(); updateTrainingViews(); renderDataPage();
    el.backupMessage.textContent = 'حُذفت بيانات الحزمة الحالية فقط.'; showToast('تم حذف بيانات الحزمة الحالية.');
  });
}
function deleteCurrentClass() {
  const label = el.classSelect.value;
  if (!label) return showToast('اختر فئة أولًا.');
  showConfirm('حذف الفئة المحددة؟', `سيتم حذف «${escapeHtml(label)}» وكل عيناتها من مجموعة بياناتك.`, 'حذف الفئة', () => {
    dataset.labels = dataset.labels.filter(x => x !== label);
    dataset.samples = dataset.samples.filter(s => s.label !== label);
    delete dataset.sources[label];
    saveDataset(); invalidateModel(); renderClassSelect(); updateTrainingViews(); setTrainingFeedback(`حُذفت الفئة «${label}» وعيناتها.`);
  });
}

function renderQuiz() {
  const q = quizQuestions[currentQuizIndex];
  if (!q) return;
  quizAnswered = false;
  $('quizScore').textContent = `${quizScore} / ${currentQuizIndex}`;
  const area = $('quizArea'); area.innerHTML = '';
  const question = document.createElement('p'); question.className = 'quiz-question'; question.textContent = `${currentQuizIndex + 1}. ${q.q}`;
  const opts = document.createElement('div'); opts.className = 'quiz-options';
  q.options.forEach((option,index) => {
    const button = document.createElement('button'); button.type = 'button'; button.className = 'quiz-option'; button.textContent = option;
    button.addEventListener('click', () => {
      if (quizAnswered) return;
      quizAnswered = true;
      const correct = index === q.answer;
      if (correct) quizScore++;
      [...opts.children].forEach((child,i) => { child.disabled = true; if (i === q.answer) child.classList.add('correct'); else if (i === index) child.classList.add('wrong'); });
      const feedback = document.createElement('div'); feedback.className = 'quiz-feedback'; feedback.textContent = `${correct ? 'إجابة صحيحة. ' : 'ليست الإجابة الصحيحة. '}${q.explain}`; area.append(feedback);
      const next = document.createElement('button'); next.type = 'button'; next.className = 'btn btn-primary btn-sm quiz-next'; next.textContent = currentQuizIndex === quizQuestions.length - 1 ? 'عرض النتيجة' : 'السؤال التالي';
      next.addEventListener('click', () => {
        currentQuizIndex++;
        if (currentQuizIndex >= quizQuestions.length) {
          area.innerHTML = `<div class="quiz-feedback">انتهى الاختبار. نتيجتك ${quizScore} من ${quizQuestions.length}. يمكنك إعادة المحاولة لترسيخ المفاهيم.</div>`;
          $('quizScore').textContent = `${quizScore} / ${quizQuestions.length}`;
          const restart = document.createElement('button'); restart.className = 'btn btn-outline btn-sm quiz-next'; restart.textContent = 'إعادة الاختبار'; restart.addEventListener('click', () => { currentQuizIndex = 0; quizScore = 0; renderQuiz(); }); area.append(restart);
        } else renderQuiz();
      });
      area.append(next); $('quizScore').textContent = `${quizScore} / ${currentQuizIndex + 1}`;
    });
    opts.append(button);
  });
  area.append(question, opts);
}

function applyThemeFromMedia() {
  if (settings.dark === undefined) settings.dark = window.matchMedia?.('(prefers-color-scheme: dark)').matches || false;
  applySettings();
}

function setupPWA() {
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('./sw.js').then(reg => console.info('Service worker ready:', reg.scope)).catch(err => console.warn('Service worker registration failed:', err));
    });
  }
  window.addEventListener('beforeinstallprompt', event => {
    event.preventDefault(); deferredInstallPrompt = event; el.install.hidden = false;
  });
  window.addEventListener('appinstalled', () => { deferredInstallPrompt = null; el.install.hidden = true; showToast('تم تثبيت إشارة على جهازك.'); });
}
async function promptInstall() {
  if (deferredInstallPrompt) {
    deferredInstallPrompt.prompt();
    await deferredInstallPrompt.userChoice;
    deferredInstallPrompt = null; el.install.hidden = true;
  } else {
    showToast('من قائمة المتصفح اختر «إضافة إلى الشاشة الرئيسية» أو «Install app».');
  }
}

// Event wiring
el.start.addEventListener('click', startCamera);
el.stop.addEventListener('click', stopCamera);
el.mirror.addEventListener('change', () => { if (cameraStream) resizeCanvas(); });
el.addSign.addEventListener('click', addLabel);
el.signName.addEventListener('keydown', e => { if (e.key === 'Enter') addLabel(); });
el.classSelect.addEventListener('change', updateRecordAvailability);
el.consent.addEventListener('change', updateRecordAvailability);
el.record.addEventListener('click', startCapture);
el.train.addEventListener('click', trainModel);
el.clearClass.addEventListener('click', deleteCurrentClass);
el.append.addEventListener('click', addPhraseToken);
el.clearPhrase.addEventListener('click', () => { phrase = []; renderPhrase(); });
el.speak.addEventListener('click', speakPhrase);
el.addLanguage.addEventListener('click', addLanguagePack);
el.languageGrid.addEventListener('click', event => { const button = event.target.closest('[data-activate-language]'); if (button) switchLanguagePack(button.dataset.activateLanguage); });
el.dictionarySearch.addEventListener('input', renderVocabulary);
el.vocabularyList.addEventListener('click', async event => {
  const videoBtn = event.target.closest('[data-add-video]');
  const useBtn = event.target.closest('[data-use-label]');
  if (videoBtn) { pendingVideoLabel = videoBtn.dataset.addVideo; el.signVideoInput.click(); }
  if (useBtn) { el.reverseText.value = useBtn.dataset.useLabel; navigate('reverse'); normalizeSearchAndTranslate(); }
});
el.signVideoInput.addEventListener('change', async () => {
  const file = el.signVideoInput.files?.[0];
  if (!file || !pendingVideoLabel) return;
  if (!file.type.startsWith('video/')) { showToast('اختر ملف فيديو صالحًا.'); return; }
  if (file.size > 12 * 1024 * 1024) { showToast('اختر فيديو أقل من 12 ميجابايت.'); return; }
  try { await saveSignVideo(pendingVideoLabel, file); if (videoObjectUrls.has(pendingVideoLabel)) { URL.revokeObjectURL(videoObjectUrls.get(pendingVideoLabel)); videoObjectUrls.delete(pendingVideoLabel); } renderVocabulary(); await renderVocabularyVideos(); showToast('تم حفظ فيديو الإشارة على هذا الجهاز.'); }
  catch (error) { console.error(error); showToast('تعذر حفظ الفيديو.'); }
  el.signVideoInput.value = ''; pendingVideoLabel = '';
});
el.translateText.addEventListener('click', normalizeSearchAndTranslate);
el.clearReverse.addEventListener('click', () => { el.reverseText.value = ''; el.reverseResults.innerHTML = '<div class="empty-state"><span>⇄</span><b>اكتب عبارة للبدء</b><small>سيعرض النظام الكلمات التي يملك لها بيانات في قاموسك.</small></div>'; el.reverseCount.textContent = 'بانتظار البحث'; });
el.export.addEventListener('click', exportDataset);
el.import.addEventListener('change', () => { importDatasetFile(el.import.files?.[0]); el.import.value = ''; });
el.deleteAll.addEventListener('click', deleteAllData);
el.runEvaluation.addEventListener('click', runEvaluation);
el.darkToggle.addEventListener('change', () => { settings.dark = el.darkToggle.checked; saveSettings(); applySettings(); });
el.contrastToggle.addEventListener('change', () => { settings.contrast = el.contrastToggle.checked; saveSettings(); applySettings(); });
el.largeTextToggle.addEventListener('change', () => { settings.largeText = el.largeTextToggle.checked; saveSettings(); applySettings(); });
el.speechToggle.addEventListener('change', () => { settings.speech = el.speechToggle.checked; saveSettings(); });
el.install.addEventListener('click', promptInstall);
el.installFromSettings.addEventListener('click', promptInstall);
el.modalCancel.addEventListener('click', closeModal);
el.modalClose.addEventListener('click', closeModal);
el.modal.addEventListener('click', event => { if (event.target === el.modal) closeModal(); });
el.modalConfirm.addEventListener('click', () => { const action = modalAction; closeModal(); action?.(); });
window.addEventListener('beforeunload', stopCamera);

// Init
function init() {
  applyThemeFromMedia();
  renderClassSelect();
  renderLanguages();
  renderVocabulary();
  renderQuiz();
  updateTrainingViews();
  updateRecordAvailability();
  setupPWA();
}
init();
