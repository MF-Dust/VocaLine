/* ============================================================
   VocaLine · application logic
   Vanilla JS + Material Web Components (local ESM vendor).
   Data contract: window.LESSON_DATA (see data/lesson.js).
   ============================================================ */

import '@material/web/button/text-button.js';
import '@material/web/chips/filter-chip.js';
import '@material/web/dialog/dialog.js';
import '@material/web/iconbutton/icon-button.js';
import '@material/web/iconbutton/filled-tonal-icon-button.js';
import '@material/web/select/outlined-select.js';
import '@material/web/select/select-option.js';
import '@material/web/slider/slider.js';
import '@material/web/tabs/primary-tab.js';
import '@material/web/tabs/tabs.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const DATA = window.LESSON_DATA;
const sections = DATA && Array.isArray(DATA.sections) ? DATA.sections : [];
const questions = DATA && Array.isArray(DATA.questions) ? DATA.questions : [];
const dict = (DATA && DATA.dict) || {};

const el = {
  docTitle: $('#docTitle'),
  pageTitle: $('#pageTitle'),
  cnTitle: $('#cnTitle'),
  pageNum: $('#pageNum'),
  prevBtn: $('#prevBtn'),
  nextBtn: $('#nextBtn'),
  sectionTabs: $('#sectionTabs'),
  questionCol: $('#questionCol'),
  questionList: $('#questionList'),
  questionCount: $('#questionCount'),
  transcriptCol: $('#transcriptCol'),
  transcriptBody: $('#transcriptBody'),
  divider: $('#divider'),
  workspace: $('#workspace'),
  player: $('#player'),
  playBtn: $('#playBtn'),
  seekSlider: $('#seekSlider'),
  curTime: $('#curTime'),
  durTime: $('#durTime'),
  speedSel: $('#speedSel'),
  muteBtn: $('#muteBtn'),
  transcriptToggle: $('#transcriptToggle'),
  onlyTranscriptBtn: $('#onlyTranscriptBtn'),
  blankBtn: $('#blankBtn'),
  revealAllBtn: $('#revealAllBtn'),
  resetBtn: $('#resetBtn'),
  followBtn: $('#followBtn'),
  autoNextBtn: $('#autoNextBtn'),
  fontMinusBtn: $('#fontMinusBtn'),
  fontLevelBtn: $('#fontLevelBtn'),
  fontPlusBtn: $('#fontPlusBtn'),
  helpBtn: $('#helpBtn'),
  themeBtn: $('#themeBtn'),
  dropOverlay: $('#dropOverlay'),
  helpDialog: $('#helpDialog'),
  helpCloseBtn: $('#helpCloseBtn'),
  importBtn: $('#importBtn'),
  audioInput: $('#audioInput'),
  importQuestionsBtn: $('#importQuestionsBtn'),
  questionsInput: $('#questionsInput'),
  questionTextDialog: $('#questionTextDialog'),
  questionTextarea: $('#questionTextarea'),
  questionTextFileBtn: $('#questionTextFileBtn'),
  questionTextCancelBtn: $('#questionTextCancelBtn'),
  questionTextImportBtn: $('#questionTextImportBtn'),
  segmentBtn: $('#segmentBtn'),
  segmentDialog: $('#segmentDialog'),
  silenceSlider: $('#silenceSlider'),
  sensitivitySlider: $('#sensitivitySlider'),
  silenceValue: $('#silenceValue'),
  sensitivityValue: $('#sensitivityValue'),
  segmentCancelBtn: $('#segmentCancelBtn'),
  segmentApplyBtn: $('#segmentApplyBtn'),
  editDialog: $('#editDialog'),
  editDialogTitle: $('#editDialogTitle'),
  editTextarea: $('#editTextarea'),
  editCancelBtn: $('#editCancelBtn'),
  editSaveBtn: $('#editSaveBtn'),
  toast: $('#toast'),
};

let curIdx = 0;
let expectedTabIndex = 0;
let currentQuestions = [];
let qMap = null;
let transcriptVisible = true;
let onlyTranscript = false;
let blankMode = true;
let followMode = true;
let autoNext = false;
let colRatio = 0.5;
let fontStep = 2;
const FONT_STEPS = [0.8, 0.9, 1, 1.12, 1.25, 1.4, 1.6];
const FONT_DEFAULT = 2;

let lastPlayingIdx = -1;
let lastActiveQ = -1;
let stopTimer = null;
let pendingSeek = null;
let wordClickTimer = null;
let seeking = false;
let progScrollUntil = 0;
let followPausedUntil = 0;
let toastTimer = null;
let currentSec = null;
let importSettings = { minSilenceMs: 400, sensitivity: 50 };
let editingSentIdx = -1;
let asrJob = null;
let asrPollTimer = null;
let asrUi = { state: 'idle', progress: 0, message: '', text: '', canApply: false, paused: false };

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[c]));

function formatTime(sec) {
  const t = Math.max(0, Number(sec) || 0);
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
}

function showSnackbar(message) {
  if (!el.toast) return;
  el.toast.textContent = message;
  el.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.toast.classList.remove('show'), 2600);
}

/* ============================================================
   Tokenisation & sentence model
   ============================================================ */

function tokenize(text) {
  const re = /[A-Za-z0-9'’\-]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9'’\-\u4e00-\u9fff]+|\s+/g;
  const out = [];
  for (const match of String(text || '').matchAll(re)) {
    const t = match[0];
    let kind = 'punct';
    if (/^\s+$/.test(t)) kind = 'space';
    else if (/^[A-Za-z0-9'’\-]+$/.test(t)) kind = 'word';
    else if (/^[\u4e00-\u9fff]$/.test(t)) kind = 'word';
    out.push({ kind, text: t });
  }
  return out;
}

function wordKey(word) {
  return String(word || '').toLowerCase()
    .replace(/[’]/g, "'")
    .replace(/[^a-z0-9']/g, '')
    .replace(/^'+|'+$/g, '');
}

function findPhraseIndices(words, phrase) {
  const needle = String(phrase || '').toLowerCase().replace(/[’]/g, "'")
    .split(/[^a-z0-9']+/).filter(Boolean);
  if (!needle.length) return [];
  const hits = [];
  for (let i = 0; i + needle.length <= words.length; i++) {
    let ok = true;
    for (let j = 0; j < needle.length; j++) {
      if (words[i + j] !== needle[j]) { ok = false; break; }
    }
    if (ok) hits.push(i);
  }
  return hits;
}

function buildTokenModel(sent) {
  const tokens = tokenize(sent.text);
  const wordTokenIdx = [];
  const words = [];
  const wordIndexByToken = new Map();

  tokens.forEach((tok, ti) => {
    if (tok.kind !== 'word') return;
    wordIndexByToken.set(ti, words.length);
    wordTokenIdx.push(ti);
    words.push(wordKey(tok.text));
  });

  const blankSet = new Set();
  for (const phrase of sent.blanks || []) {
    for (const start of findPhraseIndices(words, phrase)) {
      for (let j = 0; j < String(phrase).split(/\s+/).filter(Boolean).length; j++) {
        blankSet.add(start + j);
      }
    }
  }
  for (const [ti, wi] of wordIndexByToken) {
    if (blankSet.has(wi)) tokens[ti].blank = true;
  }

  const linkBefore = new Map();
  for (const marker of sent.links || []) {
    const idxs = findPhraseIndices(words, marker.pair || '');
    if (!idxs.length) continue;
    const last = idxs[idxs.length - 1];
    const anchor = wordTokenIdx[last];
    const arr = linkBefore.get(anchor) || [];
    arr.push(marker);
    linkBefore.set(anchor, arr);
  }

  const weakAt = new Map();
  for (const marker of sent.weak || []) {
    const key = wordKey(marker.word);
    words.forEach((w, wi) => {
      if (w === key) weakAt.set(wordTokenIdx[wi], marker);
    });
  }

  return { tokens, linkBefore, weakAt };
}

function renderSentence(sent, secIdx, sentIdx) {
  const model = buildTokenModel(sent);
  const unit = sent.imported ? '段' : '句';
  let html = `<div class="sentence${sent.imported ? ' imported' : ''}" data-sent-id="${secIdx}-${sentIdx}" data-start="${sent.start}" data-end="${sent.end}" role="button" tabindex="0" aria-label="播放第 ${sentIdx + 1} ${unit}">`;

  if (sent.imported && sent.placeholder) {
    html += `<span class="placeholder-text">${escapeHtml(sent.text)}</span>`;
  } else {
    if (sent.speaker) {
      const spk = String(sent.speaker).toLowerCase();
      const cls = ['m', 'w', 't'].includes(spk) ? `speaker-${spk}` : 'speaker-other';
      html += `<span class="speaker-tag ${cls}">${escapeHtml(sent.speaker)}</span>`;
    }

    model.tokens.forEach((tok, ti) => {
      const links = model.linkBefore.get(ti);
      if (links) {
        for (const marker of links) {
          const tip = [marker.pair, marker.note].filter(Boolean).join(' · ');
          html += `<span class="link-mark link-${escapeHtml(marker.type || 'cv_link')}" data-label="${escapeHtml(marker.label || '')}" title="${escapeHtml(tip)}"></span>`;
        }
      }

      if (tok.kind !== 'word') {
        html += escapeHtml(tok.text);
        return;
      }

      if (tok.blank) {
        const width = Math.max(4, tok.text.length);
        const dots = '•'.repeat(Math.min(8, Math.max(3, Math.round(width / 1.5))));
        html += `<span class="blank" role="button" tabindex="0" data-word="${escapeHtml(tok.text)}" style="--blank-w:${width}ch" title="点击揭示答案">` +
          `<span class="blank-cover">${dots}</span>` +
          `<span class="blank-word" data-w="${escapeHtml(tok.text)}">${escapeHtml(tok.text)}</span>` +
          `</span>`;
        return;
      }

      const weak = model.weakAt.get(ti);
      html += `<span class="t-word${weak ? ' weak-word' : ''}" data-w="${escapeHtml(tok.text)}">${escapeHtml(tok.text)}</span>`;
      if (weak) {
        html += `<span class="weak-mark" title="${escapeHtml(weak.note || '')}">(${escapeHtml(weak.label || '')})</span>`;
      }
    });
  }

  if (sent.imported) {
    html += `<md-icon-button class="sent-edit" data-edit="${sentIdx}" aria-label="编辑本段文本" title="编辑本段文本">` +
      `<svg class="icon"><use href="icons/sprite.svg#i-pencil"></use></svg></md-icon-button>`;
  }
  html += '</div>';
  return html;
}

function wrapWordsForDict(text) {
  return escapeHtml(text).split(/(\s+)/).map((segment) =>
    /^\s+$/.test(segment) ? segment : `<span class="t-word">${segment}</span>`
  ).join('');
}

/* ============================================================
   Question rendering & mapping
   ============================================================ */

function renderQuestion(q, i) {
  const qNo = q.id ?? (i + 1);
  const correct = String(q.answer || '').split('');
  const options = (q.options || []).map((opt) => {
    const isAnswer = correct.includes(opt.key);
    return `<button type="button" class="q-option" data-key="${escapeHtml(opt.key)}" data-answer="${isAnswer}" aria-pressed="false">
      <span class="q-key">${escapeHtml(opt.key)}</span>
      <span class="q-text">${wrapWordsForDict(opt.text)}</span>
    </button>`;
  }).join('');

  return `<article class="question-card" data-qindex="${i}" data-qno="${qNo}">
    <div class="question-card__head">
      <span class="q-number">${qNo}</span>
      <p class="q-prompt">${wrapWordsForDict(q.prompt)}</p>
      <div class="q-actions">
        <md-icon-button class="q-locate" data-locate="${i}" aria-label="定位原文" title="定位原文">
          <svg class="icon"><use href="icons/sprite.svg#i-locate"></use></svg>
        </md-icon-button>
        <md-text-button class="q-reveal" data-reveal="${i}">答案</md-text-button>
      </div>
    </div>
    <div class="q-options">${options}</div>
  </article>`;
}

const MAP_STOP = new Set(('the a an is are am was were be been being do does did to of in on at for with and or but if it its this that these those ' +
  'you your i we he she they his her their our my me him them us what which who whom whose how why when where can could will would shall should ' +
  'may might must not no yes so as by from up down out over under again then than there here very just only also too more most much many some any ' +
  'all both each few other such own same about into during before after between while because').split(' '));

function stem(w) {
  if (w.length <= 3) return w;
  if (/ies$/.test(w)) return w.slice(0, -3) + 'y';
  if (/ing$/.test(w) && w.length > 5) return w.replace(/(\w)\1?ing$/, '$1');
  if (/ed$/.test(w) && w.length > 4) return w.replace(/(\w)\1?ed$/, '$1');
  if (/es$/.test(w)) return w.slice(0, -2);
  if (/s$/.test(w)) return w.slice(0, -1);
  return w;
}

function stemHit(a, b) {
  if (a === b) return true;
  return a.length >= 4 && b.length >= 4 && (a.startsWith(b) || b.startsWith(a));
}

function contentStems(str, minLen = 4) {
  return String(str || '').toLowerCase().replace(/[^a-z' ]/g, ' ').split(/\s+/)
    .filter((w) => w.length >= minLen && !MAP_STOP.has(w))
    .map(stem);
}

function sentenceText(sent) {
  return tokenize(sent.text).filter((t) => t.kind === 'word').map((t) => t.text).join(' ');
}

function buildQuestionMap(sec, secQs) {
  const sents = sec.sentences || [];
  const n = sents.length;
  const k = secQs.length;
  const qStarts = new Array(k).fill(0);
  if (!n || !k) return { qStarts, sentQ: new Array(n).fill(-1) };

  const sentStems = sents.map((s) => contentStems(sentenceText(s)));
  const qWeights = secQs.map((q) => {
    const correct = (q.options || []).filter((o) => String(q.answer).split('').includes(o.key));
    const weights = new Map();
    const add = (items, weight) => items.forEach((x) => weights.set(x, (weights.get(x) || 0) + weight));
    add(contentStems(q.prompt), 1);
    correct.forEach((o) => add(contentStems(o.text), 3));
    return weights;
  });

  const anchorIdx = secQs.map((q) => q.anchorSent
    ? sents.findIndex((s) => s.id === q.anchorSent)
    : -1);

  let minStart = 0;
  for (let i = 0; i < k; i++) {
    const maxAllowed = Math.max(minStart, n - (k - 1 - i) - 1);
    let best = -1;
    let bestScore = 0;
    const ai = anchorIdx[i];
    if (ai >= minStart && ai <= maxAllowed) {
      best = ai;
    } else {
      const weights = qWeights[i];
      const expected = (i + 0.5) * n / k;
      for (let si = minStart; si <= maxAllowed && si < n; si++) {
        let score = 0;
        weights.forEach((weight, keyword) => {
          if (sentStems[si].some((s) => stemHit(keyword, s))) score += weight;
        });
        if (score <= 0) continue;
        if (best < 0 || score > bestScore) { best = si; bestScore = score; continue; }
        if (score === bestScore && Math.abs(si - expected) <= Math.abs(best - expected)) best = si;
      }
    }
    qStarts[i] = best >= 0 ? best : Math.min(minStart, n - 1);
    minStart = qStarts[i] + 1;
  }

  const sentQ = new Array(n).fill(-1);
  for (let i = 0; i < k; i++) {
    const from = qStarts[i];
    const to = i + 1 < k ? qStarts[i + 1] : n;
    for (let s = from; s < to; s++) if (sentQ[s] < 0) sentQ[s] = i;
  }
  return { qStarts, sentQ };
}

function numberTranscriptQuestions(secQs) {
  if (!qMap) return;
  qMap.qStarts.forEach((si, qi) => {
    const sentence = el.transcriptBody.querySelector(`.sentence[data-sent-id="${curIdx}-${si}"]`);
    if (!sentence) return;
    const q = secQs[qi];
    const qNo = q && q.id != null ? q.id : qi + 1;
    const chip = document.createElement('span');
    chip.className = 'q-anchor';
    chip.textContent = 'Q' + qNo;
    chip.title = `第 ${qNo} 题的答案句：${q ? q.prompt : ''}`;
    sentence.insertBefore(chip, sentence.firstChild);
  });
}

/* ============================================================
   Rendering
   ============================================================ */

function renderTabs() {
  el.sectionTabs.innerHTML = sections.map((sec, i) => {
    const label = sec.title || `Text ${i + 1}`;
    const tip = sec.cnTitle ? ` title="${escapeHtml(label + ' · ' + sec.cnTitle)}"` : '';
    return `<md-primary-tab${tip}>${escapeHtml(label)}</md-primary-tab>`;
  }).join('');
  expectedTabIndex = curIdx;
  el.sectionTabs.activeTabIndex = curIdx;
}

function matchesSection(question, sec, index) {
  if (!question || !sec) return false;
  const secKey = sec.sectionIndex ?? sec.id ?? (index + 1);
  const value = question.section ?? 1;
  return value === secKey || value === index + 1 || String(value) === String(secKey);
}

function renderEmpty() {
  currentSec = null;
  currentQuestions = [];
  document.body.classList.add('is-empty');
  el.docTitle.textContent = (DATA && DATA.meta && DATA.meta.title) || 'VocaLine';
  el.pageTitle.textContent = '声线精听工作台';
  el.cnTitle.textContent = '离线就绪';
  el.cnTitle.style.display = '';
  el.pageNum.textContent = '0 / 0';
  el.prevBtn.disabled = true;
  el.nextBtn.disabled = true;
  el.segmentBtn.disabled = true;
  el.questionCount.textContent = '待导入';
  el.questionList.innerHTML = `
    <div class="welcome-card">
      <div class="welcome-card__badge">
        <svg class="icon icon--26"><use href="icons/sprite.svg#i-headphones"></use></svg>
      </div>
      <h2 class="welcome-card__title">开始你的离线精听课堂</h2>
      <p class="welcome-card__desc">导入一段本地听力音频即可自动按静音分段，并支持 SenseVoice 本地转写、挖空训练与划词查义。</p>
      <div class="welcome-card__actions">
        <button type="button" class="cta-btn cta-btn--primary" data-import-action="import-audio">
          <svg class="icon"><use href="icons/sprite.svg#i-file-audio"></use></svg>
          导入本地音频
        </button>
        <button type="button" class="cta-btn cta-btn--ghost" data-import-action="import-questions">
          <svg class="icon"><use href="icons/sprite.svg#i-file-text"></use></svg>
          导入题目
        </button>
      </div>
      <p class="welcome-card__hint">支持直接将 MP3 / WAV / M4A 拖放到窗口任意位置</p>
    </div>`;
  el.transcriptBody.innerHTML = `
    <div class="welcome-steps">
      <div class="welcome-step">
        <span class="welcome-step__num">01</span>
        <div>
          <b>本地解码与自动分段</b>
          <p>浏览器内按音量包络切分句子，音频全程留在本地不上传。</p>
        </div>
      </div>
      <div class="welcome-step">
        <span class="welcome-step__num">02</span>
        <div>
          <b>SenseVoice 本地一键转录</b>
          <p>导入音频后可随时启动、暂停或取消本地识别，自动生成带时间戳原文与挖空。</p>
        </div>
      </div>
      <div class="welcome-step">
        <span class="welcome-step__num">03</span>
        <div>
          <b>单句精听 · 语音标注 · 查词定位</b>
          <p>点击任意句子精听，双击单词或划选短语即看音标释义与上下文出现位置。</p>
        </div>
      </div>
    </div>`;
  el.player.removeAttribute('src');
  el.player.load();
  updatePlayIcon();
}

function renderCurrent() {
  const sec = sections[curIdx];
  if (!sec) {
    renderEmpty();
    return;
  }
  document.body.classList.remove('is-empty');
  cancelWordClick();
  currentSec = sec;

  el.docTitle.textContent = (DATA.meta && DATA.meta.title) || 'VocaLine';
  el.pageTitle.textContent = sec.title || `Text ${curIdx + 1}`;
  el.cnTitle.textContent = sec.cnTitle || '';
  el.cnTitle.style.display = sec.cnTitle ? '' : 'none';
  el.pageNum.textContent = `${curIdx + 1} / ${sections.length}`;
  el.prevBtn.disabled = curIdx === 0;
  el.nextBtn.disabled = curIdx === sections.length - 1;
  el.segmentBtn.disabled = !sec.imported;

  expectedTabIndex = curIdx;
  el.sectionTabs.activeTabIndex = curIdx;

  currentQuestions = questions.filter((q) => matchesSection(q, sec, curIdx));
  el.questionCount.textContent = sec.imported
    ? `${(sec.sentences || []).length} 段`
    : `${currentQuestions.length} 题`;

  qMap = buildQuestionMap(sec, currentQuestions);

  if (sec.imported) {
    el.questionList.innerHTML = renderImportInfo(sec);
  } else {
    el.questionList.innerHTML = currentQuestions.length
      ? currentQuestions.map(renderQuestion).join('')
      : '<p class="empty-state">本段暂无题目。</p>';
  }

  el.transcriptBody.innerHTML = (sec.sentences || []).map((sent, si) => renderSentence(sent, curIdx, si)).join('');
  numberTranscriptQuestions(currentQuestions);

  lastPlayingIdx = -1;
  lastActiveQ = -1;
  el.questionList.scrollTop = 0;
  el.transcriptBody.scrollTop = 0;

  applyBlankMode();
  applyTranscriptState();
  loadSectionAudio(sec);
}

/* ============================================================
   Layout: transcript visibility, columns, font scale
   ============================================================ */

function applyTranscriptState() {
  if (onlyTranscript) transcriptVisible = true;

  document.body.classList.toggle('only-t', onlyTranscript);
  el.transcriptCol.classList.toggle('is-hidden', !transcriptVisible);
  el.questionCol.classList.toggle('is-hidden', onlyTranscript);
  el.divider.classList.toggle('is-hidden', !transcriptVisible || onlyTranscript);

  el.transcriptToggle.selected = transcriptVisible;
  el.transcriptToggle.label = transcriptVisible ? '隐藏原文' : '显示原文';
  el.onlyTranscriptBtn.selected = onlyTranscript;
  el.onlyTranscriptBtn.label = onlyTranscript ? '恢复双栏' : '只看原文';

  applyColRatio();
  applyFontScale();

  requestAnimationFrame(() => {
    if (followMode && lastPlayingIdx >= 0) onPlayingSentenceChanged(lastPlayingIdx);
  });
}

function applyColRatio() {
  const both = transcriptVisible && !onlyTranscript;
  el.questionCol.style.flex = both ? `${colRatio} 1 0` : '1 1 0';
  el.transcriptCol.style.flex = both ? `${1 - colRatio} 1 0` : '1 1 0';
}

function applyFontScale() {
  const qScale = clamp(colRatio / 0.5, 0.82, 1.18) * FONT_STEPS[fontStep];
  const tScale = clamp((1 - colRatio) / 0.5, 0.82, 1.18) * FONT_STEPS[fontStep];
  el.questionList.style.setProperty('--fs', qScale.toFixed(3));
  el.transcriptBody.style.setProperty('--fs', tScale.toFixed(3));
  el.fontLevelBtn.textContent = `${Math.round(FONT_STEPS[fontStep] * 100)}%`;
  el.fontMinusBtn.disabled = fontStep <= 0;
  el.fontPlusBtn.disabled = fontStep >= FONT_STEPS.length - 1;
}

function setFontStep(step) {
  fontStep = clamp(step, 0, FONT_STEPS.length - 1);
  applyFontScale();
}

function applyBlankMode() {
  document.body.classList.toggle('blank-off', !blankMode);
  el.blankBtn.selected = blankMode;
  el.blankBtn.label = blankMode ? '挖空' : '挖空已关';
}

/* ============================================================
   Scrolling helpers
   ============================================================ */

function scrollPanelTo(container, target, ratio = 0.35) {
  if (!container || !target) return;
  const cr = container.getBoundingClientRect();
  const tr = target.getBoundingClientRect();
  const top = container.scrollTop + (tr.top - cr.top) - cr.height * ratio;
  progScrollUntil = Date.now() + 300;
  try {
    container.scrollTo({ top: Math.max(0, top), behavior: 'smooth' });
  } catch (_) {
    container.scrollTop = Math.max(0, top);
  }
}

function setupFollowPause() {
  const pause = () => { followPausedUntil = Date.now() + 6000; };
  el.transcriptBody.addEventListener('wheel', pause, { passive: true });
  el.transcriptBody.addEventListener('touchstart', pause, { passive: true });
  el.transcriptBody.addEventListener('scroll', () => {
    if (Date.now() < progScrollUntil) {
      progScrollUntil = Date.now() + 250;
      return;
    }
    pause();
  }, { passive: true });
}

/* ============================================================
   Audio
   ============================================================ */

function sectionAudioSrc(sec) {
  if (!sec) return '';
  if (sec.audio) return sec.audio;
  if (sec.audio_file) return `audio/${sec.audio_file}`;
  return '';
}

function sectionWindow(sec) {
  if (!sec) return { start: 0, end: 0 };
  const start = Math.max(0, Number(sec.start) || 0);
  const end = Number(sec.end) || Number(sec.duration) || 0;
  return { start, end: Math.max(start, end) };
}

function applySectionWindow() {
  const { start, end } = sectionWindow(currentSec);
  const fileDuration = Number.isFinite(el.player.duration) ? el.player.duration : 0;
  const max = end && fileDuration ? Math.min(end, fileDuration) : (end || fileDuration || 0);
  el.seekSlider.min = start;
  el.seekSlider.max = max || 0;
  el.durTime.textContent = formatTime(Math.max(0, max - start));
}

function loadSectionAudio(sec) {
  const player = el.player;
  const src = sectionAudioSrc(sec);
  clearTimeout(stopTimer);
  stopTimer = null;
  cancelPendingSeek();
  player.pause();
  player.src = src;
  player.load();
  player.playbackRate = parseFloat(el.speedSel.value || '1') || 1;

  const { start, end } = sectionWindow(sec);
  el.seekSlider.min = start;
  el.seekSlider.max = end || 0;
  el.seekSlider.value = start;
  el.curTime.textContent = '0:00';
  el.durTime.textContent = formatTime(Math.max(0, end - start));
  el.playBtn.disabled = !src;
  el.seekSlider.disabled = !src;
  updatePlayIcon();
}

function updatePlayIcon() {
  const playing = !el.player.paused && !el.player.ended;
  document.body.classList.toggle('is-playing', playing);
  el.playBtn.innerHTML = `<svg class="icon icon--28"><use href="icons/sprite.svg#i-${playing ? 'pause' : 'play'}"></use></svg>`;
  el.playBtn.setAttribute('aria-label', playing ? '暂停' : '播放');
}

function cancelWordClick() {
  if (wordClickTimer) {
    clearTimeout(wordClickTimer);
    wordClickTimer = null;
  }
}

function cancelPendingSeek() {
  if (!pendingSeek) return;
  clearTimeout(pendingSeek.timer);
  el.player.removeEventListener('seeked', pendingSeek.onSeeked);
  pendingSeek = null;
}

// Seeking a large MP3 is asynchronous. Calling play() immediately after
// setting currentTime makes playback start from the old position, so wait
// for the `seeked` event first.
function seekThenPlay(time, onStarted) {
  cancelPendingSeek();
  const player = el.player;
  const startPlay = () => {
    cancelPendingSeek();
    if (typeof onStarted === 'function') onStarted();
    player.play().catch(() => {});
  };
  if (Math.abs(player.currentTime - time) < 0.03) {
    startPlay();
    return;
  }
  const onSeeked = () => {
    if (pendingSeek && pendingSeek.onSeeked === onSeeked) startPlay();
  };
  const timer = setTimeout(() => {
    if (pendingSeek && pendingSeek.timer === timer) startPlay();
  }, 1200);
  pendingSeek = { timer, onSeeked };
  player.addEventListener('seeked', onSeeked, { once: true });
  player.currentTime = time;
}

function togglePlay() {
  if (!currentSec || !sectionAudioSrc(currentSec)) return;
  cancelWordClick();
  if (el.player.paused) {
    clearTimeout(stopTimer);
    stopTimer = null;
    const { start, end } = sectionWindow(currentSec);
    const t = el.player.currentTime;
    if ((end && t >= end - 0.05) || t < start) {
      seekThenPlay(start);
      return;
    }
    cancelPendingSeek();
    el.player.play().catch(() => {});
  } else {
    cancelPendingSeek();
    el.player.pause();
  }
}

function playSentence(sentenceEl) {
  if (!sentenceEl || !currentSec || !sectionAudioSrc(currentSec)) return;
  const start = parseFloat(sentenceEl.dataset.start);
  const end = parseFloat(sentenceEl.dataset.end);
  if (!Number.isFinite(start)) return;

  clearTimeout(stopTimer);
  stopTimer = null;

  const rate = el.player.playbackRate || 1;
  const span = ((Number.isFinite(end) ? end - start : 3) + 0.25) / rate;
  seekThenPlay(start, () => {
    stopTimer = setTimeout(() => {
      el.player.pause();
      stopTimer = null;
    }, Math.max(300, span * 1000));
  });
}

function onPlayingSentenceChanged(sentenceIdx) {
  const sentence = el.transcriptBody.querySelector(`.sentence[data-sent-id="${curIdx}-${sentenceIdx}"]`);
  if (followMode && transcriptVisible && sentence && Date.now() > followPausedUntil) {
    scrollPanelTo(el.transcriptBody, sentence, 0.30);
  }

  if (!qMap || !qMap.sentQ) return;
  const qi = qMap.sentQ[sentenceIdx];
  if (qi == null || qi < 0 || qi === lastActiveQ) return;
  lastActiveQ = qi;
  markActiveQuestion(qi, false);
}

function markActiveQuestion(qi, doScroll = true) {
  $$('.question-card.active', el.questionList).forEach((node) => node.classList.remove('active'));
  const card = el.questionList.querySelector(`.question-card[data-qindex="${qi}"]`);
  if (!card) return;
  card.classList.add('active');
  lastActiveQ = qi;
  if (doScroll && transcriptVisible && !onlyTranscript) scrollPanelTo(el.questionList, card, 0.40);
}

/* ============================================================
   Question actions
   ============================================================ */

function toggleOption(optionEl) {
  const selected = !optionEl.classList.contains('selected');
  optionEl.classList.toggle('selected', selected);
  optionEl.setAttribute('aria-pressed', String(selected));
}

function revealQuestion(qi) {
  const card = el.questionList.querySelector(`.question-card[data-qindex="${qi}"]`);
  if (!card) return;
  card.querySelectorAll('.q-option[data-answer="true"]').forEach((opt) => opt.classList.add('correct'));
  const btn = card.querySelector('[data-reveal]');
  if (btn) {
    btn.disabled = true;
    btn.textContent = '已显示';
  }
}

function revealAll() {
  $$('.blank', el.transcriptBody).forEach((blank) => blank.classList.add('revealed'));
  currentQuestions.forEach((_, i) => revealQuestion(i));
  const blankCount = $$('.blank', el.transcriptBody).length;
  if (!blankCount && !currentQuestions.length) showSnackbar('本段没有可揭示的内容');
}

function locateQuestion(qi) {
  if (!qMap || !qMap.qStarts) return;
  const si = qMap.qStarts[qi];
  if (si == null) return;

  if (!transcriptVisible || onlyTranscript) {
    transcriptVisible = true;
    onlyTranscript = false;
    applyTranscriptState();
  }

  const sentence = el.transcriptBody.querySelector(`.sentence[data-sent-id="${curIdx}-${si}"]`);
  if (!sentence) return;
  followPausedUntil = 0;
  scrollPanelTo(el.transcriptBody, sentence, 0.28);
  $$('.sentence.flash', el.transcriptBody).forEach((node) => node.classList.remove('flash'));
  void sentence.offsetWidth;
  sentence.classList.add('flash');
  setTimeout(() => sentence.classList.remove('flash'), 1800);
  markActiveQuestion(qi);
}

function resetSection() {
  fontStep = FONT_DEFAULT;
  colRatio = 0.5;
  renderCurrent();
  el.player.currentTime = 0;
  showSnackbar('已重置本段');
}

/* ============================================================
   Section navigation
   ============================================================ */

function goSection(index) {
  const next = clamp(index, 0, sections.length - 1);
  if (next === curIdx) return;
  if (asrJob) resetAsr();
  curIdx = next;
  renderCurrent();
}

/* ============================================================
   Dictionary lookup & popups
   ============================================================ */

const dictNorm = {};
Object.entries(dict).forEach(([key, value]) => {
  dictNorm[key.toLowerCase().replace(/[^a-z']/g, '')] = value;
});

const POS_RE = /^(n|v|vt|vi|adj|adv|prep|conj|pron|num|int|art|aux|abbr|modal|link-v|det)\.\s*/i;
let lastPop = { term: '', at: 0 };
let popupKeepUntil = 0;

function normalizeWord(word) {
  return String(word || '').toLowerCase()
    .replace(/[’]/g, "'")
    .replace(/[^a-z']/g, '')
    .replace(/^'+|'+$/g, '');
}

function lemmaCandidates(word) {
  const candidates = [word];
  const push = (x) => { if (x && x.length >= 2 && !candidates.includes(x)) candidates.push(x); };
  if (word.endsWith("'s")) push(word.slice(0, -2));
  if (word.endsWith('ies')) push(word.slice(0, -3) + 'y');
  if (word.endsWith('es')) { push(word.slice(0, -2)); push(word.slice(0, -1)); }
  if (word.endsWith('s')) push(word.slice(0, -1));
  if (word.endsWith('ed')) { push(word.slice(0, -2)); push(word.slice(0, -1)); }
  if (word.endsWith('ing')) push(word.slice(0, -3));
  if (word.endsWith('ly')) push(word.slice(0, -2));
  if (word.endsWith('er')) { push(word.slice(0, -2)); push(word.slice(0, -1)); }
  if (word.endsWith('est')) push(word.slice(0, -3));
  return candidates;
}

function lookupLocal(word) {
  const clean = normalizeWord(word);
  for (const candidate of lemmaCandidates(clean)) {
    const entry = dictNorm[candidate];
    if (entry) return { entry, matched: candidate };
  }
  return null;
}

function sensesToHtml(entry) {
  let senses = entry.zh;
  if (!Array.isArray(senses)) senses = senses ? [senses] : [];
  return senses.map((sense) => {
    const match = String(sense).match(POS_RE);
    const pos = match ? match[1] : '';
    const body = match ? String(sense).slice(match[0].length) : String(sense);
    return `<span class="w-zh-sense">${pos ? `<span class="w-pos">${escapeHtml(pos)}.</span>` : ''}${escapeHtml(body)}</span>`;
  }).join('');
}

function firstZh(entry) {
  let senses = entry && entry.zh;
  if (!Array.isArray(senses)) senses = senses ? [senses] : [];
  if (!senses.length) return (entry && entry.en) || '';
  return String(senses[0]).replace(POS_RE, '').split(/[；;]|\s\/\s/)[0].slice(0, 46);
}

let PHRASE_IDX = null;

function sentenceWords(sent) {
  return tokenize(sent.text).filter((t) => t.kind === 'word').map((t) => wordKey(t.text));
}

function buildPhraseIndex() {
  const index = [];
  sections.forEach((sec, si) => {
    (sec.sentences || []).forEach((sent, sj) => {
      index.push({ secIdx: si, sentIdx: sj, words: sentenceWords(sent), sent });
    });
  });
  return index;
}

function findPhrase(phrase) {
  if (!PHRASE_IDX) PHRASE_IDX = buildPhraseIndex();
  const needle = String(phrase || '').toLowerCase().replace(/[’]/g, "'")
    .replace(/[^a-z0-9'\s-]/g, ' ').split(/[\s-]+/).filter(Boolean);
  if (!needle.length) return [];
  const hits = [];
  for (const row of PHRASE_IDX) {
    const words = row.words;
    for (let i = 0; i + needle.length <= words.length; i++) {
      let ok = true;
      for (let j = 0; j < needle.length; j++) {
        const a = words[i + j];
        const b = needle[j];
        if (a !== b && stem(a) !== stem(b)) { ok = false; break; }
      }
      if (ok) {
        hits.push({ secIdx: row.secIdx, sentIdx: row.sentIdx, i0: i, i1: i + needle.length - 1, sent: row.sent });
        break;
      }
    }
  }
  return hits;
}

const MARK_TYPE = { cv_link: '连读', assimilation: '同化', plosive: '失爆', weak: '弱读' };

function phraseMarks(hit) {
  const words = sentenceWords(hit.sent);
  const out = [];
  for (const marker of hit.sent.links || []) {
    const idxs = findPhraseIndices(words, marker.pair || '');
    if (!idxs.length) continue;
    const a = idxs[0];
    const b = idxs[idxs.length - 1];
    if (a >= hit.i0 && b <= hit.i1) {
      out.push(`${MARK_TYPE[marker.type] || marker.type} ${marker.pair || ''}${marker.note ? `（${marker.note}）` : ''}`);
    }
  }
  for (const marker of hit.sent.weak || []) {
    const wi = words.indexOf(wordKey(marker.word));
    if (wi >= hit.i0 && wi <= hit.i1) out.push(`弱读 ${marker.word}${marker.label ? ` ${marker.label}` : ''}`);
  }
  return out.join('；');
}

function sentenceWithHit(sent, i0, i1) {
  let html = '';
  let wi = -1;
  for (const tok of tokenize(sent.text)) {
    const isWord = tok.kind === 'word';
    if (isWord) wi++;
    const inside = isWord && wi >= i0 && wi <= i1;
    html += inside ? `<b>${escapeHtml(tok.text)}</b>` : escapeHtml(tok.text);
  }
  return html;
}

function closePopups() {
  $$('.word-popup').forEach((node) => node.remove());
}

function positionPopup(popup, event) {
  const margin = 10;
  const x = event && Number.isFinite(event.clientX) ? event.clientX : window.innerWidth / 2;
  const y = event && Number.isFinite(event.clientY) ? event.clientY : 120;
  const rect = popup.getBoundingClientRect();
  let left = x + 14;
  let top = y + 16;
  if (left + rect.width + margin > window.innerWidth) left = x - rect.width - 14;
  if (top + rect.height + margin > window.innerHeight) top = y - rect.height - 14;
  popup.style.left = `${clamp(left, margin, Math.max(margin, window.innerWidth - rect.width - margin))}px`;
  popup.style.top = `${clamp(top, margin, Math.max(margin, window.innerHeight - rect.height - margin))}px`;
}

function bindPopup(popup) {
  popup.querySelector('.w-close')?.addEventListener('click', () => popup.remove());
  popup.querySelectorAll('.w-occ').forEach((occ) => {
    occ.addEventListener('click', () => {
      const secIdx = parseInt(occ.dataset.sec, 10);
      const sentIdx = parseInt(occ.dataset.sent, 10);
      const i0 = parseInt(occ.dataset.i0, 10);
      const i1 = parseInt(occ.dataset.i1, 10);
      popup.remove();
      jumpToSentence(secIdx, sentIdx, i0, i1);
    });
  });
}

function occurrencesHtml(hits) {
  if (!hits.length) return '<div class="w-miss">本篇材料里没有找到这个搭配。</div>';
  let html = `<div class="w-sec-title">在原文中出现 ${hits.length} 处（点一下跳过去听）</div>`;
  hits.slice(0, 4).forEach((hit) => {
    const spk = (hit.sent.speaker || '').toUpperCase();
    const marks = phraseMarks(hit);
    html += `<div class="w-occ" data-sec="${hit.secIdx}" data-sent="${hit.sentIdx}" data-i0="${hit.i0}" data-i1="${hit.i1}">` +
      (spk ? `<span class="w-occ-spk">${escapeHtml(spk)}</span>` : '') +
      sentenceWithHit(hit.sent, hit.i0, hit.i1) +
      (marks ? `<div class="w-drill">${escapeHtml(marks)}</div>` : '') +
      '</div>';
  });
  if (hits.length > 4) html += `<div class="w-tip">还有 ${hits.length - 4} 处未列出。</div>`;
  return html;
}

function showWordPopup(word, event) {
  const clean = normalizeWord(word);
  if (!clean) return;
  if (lastPop.term === clean && Date.now() - lastPop.at < 420) return;
  lastPop = { term: clean, at: Date.now() };
  popupKeepUntil = Date.now() + 350;
  closePopups();

  const hit = lookupLocal(clean);
  const hits = findPhrase(clean);
  const popup = document.createElement('div');
  popup.className = 'word-popup';

  let html = `<button class="w-close" type="button" aria-label="关闭">×</button>` +
    `<div class="w-head">${escapeHtml(word.replace(/[’]/g, "'"))}</div>`;

  if (hit) {
    const entry = hit.entry;
    html += `<div class="w-ipa">${entry.ipa ? `/${escapeHtml(entry.ipa)}/` : ''}</div>`;
    html += `<div class="w-zh">${sensesToHtml(entry) || '<span class="w-zh-sense">（暂无中文释义）</span>'}</div>`;
    if (entry.en) html += `<div class="w-en"><b>EN</b> ${escapeHtml(entry.en)}</div>`;
  } else {
    html += `<div class="w-ipa"></div><div class="w-zh"><span class="w-miss">本次材料未收录该词。</span></div>`;
  }

  html += occurrencesHtml(hits);
  popup.innerHTML = html;
  document.body.appendChild(popup);
  positionPopup(popup, event);
  bindPopup(popup);
}

function showPhrasePopup(phrase, event, hadBlank = false) {
  const clean = String(phrase || '').toLowerCase().replace(/[’]/g, "'")
    .replace(/[^a-z0-9'\s]/g, ' ').replace(/\s+/g, ' ').trim();
  if (!clean) return;
  lastPop = { term: `phrase:${clean}`, at: Date.now() };
  popupKeepUntil = Date.now() + 350;
  closePopups();

  const words = clean.split(' ').filter(Boolean);
  const whole = lookupLocal(clean.replace(/[^a-z']/g, ''));
  const parts = words.map((w) => ({ word: w, hit: lookupLocal(w) }));
  const hits = findPhrase(clean);

  const popup = document.createElement('div');
  popup.className = 'word-popup';
  let html = `<button class="w-close" type="button" aria-label="关闭">×</button>` +
    `<div class="w-head">${escapeHtml(phrase)}</div>`;

  if (whole) {
    html += `<div class="w-ipa">${whole.entry.ipa ? `/${escapeHtml(whole.entry.ipa)}/` : ''}</div>` +
      `<div class="w-zh">${sensesToHtml(whole.entry) || '<span class="w-zh-sense">（暂无中文释义）</span>'}</div>`;
    if (whole.entry.en) html += `<div class="w-en"><b>EN</b> ${escapeHtml(whole.entry.en)}</div>`;
  } else {
    html += `<div class="w-sec-title">该短语未单独收录 · 逐词释义</div><div class="w-phrase-words">` +
      parts.map((p) => `<div><b>${escapeHtml(p.word)}</b><span>${p.hit ? escapeHtml(firstZh(p.hit.entry)) : '—'}</span></div>`).join('') +
      '</div>';
    if (hadBlank) html += '<div class="w-tip">选区里有挖空词，已自动跳过（不显示答案）。</div>';
  }

  html += occurrencesHtml(hits);
  popup.innerHTML = html;
  document.body.appendChild(popup);
  positionPopup(popup, event);
  bindPopup(popup);
}

function phraseFromSelection(selection) {
  if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
    return { text: '', display: '', hadBlank: false };
  }
  let raw = '';
  let hadBlank = false;
  try {
    const fragment = selection.getRangeAt(0).cloneContents();
    if (fragment.querySelectorAll) {
      hadBlank = Boolean(fragment.querySelector('.blank'));
      fragment.querySelectorAll('.speaker-tag, .weak-mark, .link-mark, .blank, .q-anchor, .q-number')
        .forEach((node) => node.remove());
    }
    raw = fragment.textContent || '';
  } catch (_) {
    raw = selection.toString();
  }
  const display = raw.replace(/\s+/g, ' ')
    .replace(/^[^A-Za-z0-9]+/, '')
    .replace(/[^A-Za-z0-9'\u2019)\]]+$/, '')
    .trim();
  const text = raw.replace(/[’]/g, "'")
    .replace(/[^A-Za-z0-9'\-\s]/g, ' ')
    .replace(/\s+/g, ' ').trim();
  return { text, display: display || text, hadBlank };
}

function highlightPhraseRange(sentenceEl, i0, i1) {
  if (!sentenceEl || !Number.isFinite(i0)) return;
  const nodes = sentenceEl.querySelectorAll('.t-word, .blank');
  for (let i = i0; i <= i1 && i < nodes.length; i++) nodes[i].classList.add('phrase-hit');
  setTimeout(() => {
    for (let i = i0; i <= i1 && i < nodes.length; i++) nodes[i].classList.remove('phrase-hit');
  }, 5000);
}

function jumpToSentence(secIdx, sentIdx, i0, i1) {
  transcriptVisible = true;
  onlyTranscript = false;
  if (secIdx !== curIdx) {
    curIdx = secIdx;
    renderCurrent();
  } else {
    applyTranscriptState();
  }
  const sentence = el.transcriptBody.querySelector(`.sentence[data-sent-id="${secIdx}-${sentIdx}"]`);
  if (!sentence) return;
  followPausedUntil = 0;
  scrollPanelTo(el.transcriptBody, sentence, 0.28);
  $$('.sentence.flash', el.transcriptBody).forEach((node) => node.classList.remove('flash'));
  void sentence.offsetWidth;
  sentence.classList.add('flash');
  setTimeout(() => sentence.classList.remove('flash'), 1800);
  if (Number.isFinite(i0)) highlightPhraseRange(sentence, i0, i1);
  playSentence(sentence);
}

/* ============================================================
   Audio import & local auto-segmentation (Web Audio API)
   ------------------------------------------------------------
   The audio never leaves the browser. We decode it, build a
   20 ms RMS envelope, find voiced runs, merge short silences
   and split overly long runs at their quietest point.
   ============================================================ */

const SEG_FRAME_SEC = 0.02;
const MAX_SEG_SEC = 12;
const PLACEHOLDER_PREFIX = '第 ';
const PLACEHOLDER_HINT = '双击编辑原文';
const segmentPlaceholder = (i) => `${PLACEHOLDER_PREFIX}${i + 1} 段 · ${PLACEHOLDER_HINT}`;

function rmsEnvelope(buffer) {
  const channels = [];
  for (let c = 0; c < buffer.numberOfChannels; c++) channels.push(buffer.getChannelData(c));
  const frame = Math.max(1, Math.round(buffer.sampleRate * SEG_FRAME_SEC));
  const env = [];
  for (let i = 0; i < buffer.length; i += frame) {
    const end = Math.min(i + frame, buffer.length);
    let sum = 0;
    let n = 0;
    for (let j = i; j < end; j++) {
      let v = 0;
      for (const ch of channels) v += ch[j];
      v /= channels.length;
      sum += v * v;
      n++;
    }
    env.push(Math.sqrt(sum / Math.max(1, n)));
  }
  return env;
}

function smoothEnvelope(env) {
  return env.map((v, i) => {
    const a = env[Math.max(0, i - 1)];
    const b = env[Math.min(env.length - 1, i + 1)];
    return (a + 2 * v + b) / 4;
  });
}

function detectSegments(env, duration, settings) {
  if (!env.length || !duration) return [{ start: 0, end: duration }];

  const smooth = smoothEnvelope(env);
  const sorted = [...smooth].sort((a, b) => a - b);
  const floor = sorted[Math.floor(sorted.length * 0.08)] || 0;
  const peak = sorted[Math.floor(sorted.length * 0.96)] || floor;
  const sens = clamp(Number(settings.sensitivity) || 0, 0, 100) / 100;
  const threshold = floor + (peak - floor) * (0.36 - 0.30 * sens);
  const voiced = smooth.map((v) => v > threshold);

  const runs = [];
  let start = -1;
  for (let i = 0; i < voiced.length; i++) {
    if (voiced[i] && start < 0) start = i;
    if ((!voiced[i] || i === voiced.length - 1) && start >= 0) {
      runs.push([start, voiced[i] ? i + 1 : i]);
      start = -1;
    }
  }
  if (!runs.length) return [{ start: 0, end: duration }];

  const minSilFrames = Math.max(1, Math.round((Number(settings.minSilenceMs) || 400) / 20));
  const merged = [[...runs[0]]];
  for (let i = 1; i < runs.length; i++) {
    const prev = merged[merged.length - 1];
    if (runs[i][0] - prev[1] < minSilFrames) prev[1] = runs[i][1];
    else merged.push([...runs[i]]);
  }

  const minFrames = Math.max(2, Math.round(0.30 / SEG_FRAME_SEC));
  const kept = merged.filter((r) => r[1] - r[0] >= minFrames);
  const base = kept.length ? kept : merged;

  const maxFrames = Math.round(MAX_SEG_SEC / SEG_FRAME_SEC);
  const out = [];
  for (const run of base) {
    const len = run[1] - run[0];
    if (len <= maxFrames) { out.push(run); continue; }
    const parts = Math.ceil(len / maxFrames);
    const chunk = Math.ceil(len / parts);
    for (let a = run[0]; a < run[1]; a += chunk) {
      let b = Math.min(a + chunk, run[1]);
      if (b < run[1]) {
        let best = b;
        let bestV = Infinity;
        const lo = Math.max(a + 2, b - 10);
        const hi = Math.min(run[1] - 1, b + 10);
        for (let k = lo; k <= hi; k++) {
          if (smooth[k] < bestV) { bestV = smooth[k]; best = k; }
        }
        b = best + 1;
      }
      out.push([a, b]);
    }
  }

  return out.map(([a, b]) => ({
    start: Math.max(0, +(a * SEG_FRAME_SEC - 0.08).toFixed(3)),
    end: Math.min(duration, +(b * SEG_FRAME_SEC + 0.12).toFixed(3)),
  })).filter((seg) => seg.end - seg.start > 0.15);
}

async function segmentAudio(file, settings) {
  const AudioCtor = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtor) throw new Error('当前浏览器不支持 Web Audio');
  const ctx = new AudioCtor();
  try {
    const arrayBuffer = await file.arrayBuffer();
    const buffer = await ctx.decodeAudioData(arrayBuffer);
    return { segments: detectSegments(rmsEnvelope(buffer), buffer.duration, settings), duration: buffer.duration };
  } finally {
    ctx.close().catch(() => {});
  }
}

function makeSegmentSentences(segments, oldTexts = []) {
  const stamp = Date.now();
  return segments.map((seg, i) => {
    const old = oldTexts[i];
    const reuse = typeof old === 'string' && old && !old.includes(PLACEHOLDER_HINT);
    return {
      id: `imp_${stamp}_${i}`,
      text: reuse ? old : segmentPlaceholder(i),
      placeholder: !reuse,
      start: seg.start,
      end: seg.end,
      imported: true,
      blanks: [],
      links: [],
      weak: [],
    };
  });
}

function renderImportInfo(sec) {
  const count = (sec.sentences || []).length;
  return `<div class="import-info">
    <div class="import-info__head">
      <span class="import-info__icon"><svg class="icon"><use href="icons/sprite.svg#i-audio-lines"></use></svg></span>
      <div>
        <div class="import-info__name">${escapeHtml(sec.fileName || '导入的音频')}</div>
        <div class="import-info__sub">本地自动分段 · 音频未上传</div>
      </div>
    </div>
    <div class="import-info__stats">
      <div class="import-stat"><b>${count}</b><span>自动分段</span></div>
      <div class="import-stat"><b>${formatTime(sec.duration || 0)}</b><span>总时长</span></div>
      <div class="import-stat"><b>${sec.silenceMs || 400}ms</b><span>静音间隔</span></div>
    </div>
    <div class="import-info__actions">
      <md-text-button data-import-action="resegment">
        <svg slot="icon" class="icon"><use href="icons/sprite.svg#i-scissors"></use></svg>重新分段
      </md-text-button>
      <md-text-button data-import-action="clear">
        <svg slot="icon" class="icon"><use href="icons/sprite.svg#i-trash-2"></use></svg>移除
      </md-text-button>
    </div>
    <p class="import-info__hint">点击段落单独播放；双击段落文字可填写原文。灵敏度越高，分出的段落越短。</p>
    ${renderAsrBox()}
  </div>`;
}

function renderAsrBox() {
  const ui = asrUi;
  const running = ui.state === 'running' || ui.state === 'paused';
  const stateLabel = {
    idle: '未开始', running: '转录中', paused: '已暂停',
    done: '已完成', cancelled: '已取消', error: '出错',
  }[ui.state] || ui.state;
  const text = ui.text
    ? `<div class="asr-text">${escapeHtml(ui.text.slice(-600))}</div>`
    : '';
  return `<div class="asr-box">
    <div class="asr-box__head">
      <svg class="icon"><use href="icons/sprite.svg#i-sparkles"></use></svg>
      本地 ASR 转录
      <span class="asr-state">${escapeHtml(stateLabel)}${ui.message ? ' · ' + escapeHtml(ui.message) : ''}</span>
    </div>
    <div class="asr-progress"><span style="width:${Math.round(ui.progress * 100)}%"></span></div>
    <div class="asr-actions">
      <md-text-button data-import-action="asr-start" ${running ? 'disabled' : ''}>
        <svg slot="icon" class="icon"><use href="icons/sprite.svg#i-play"></use></svg>开始转录
      </md-text-button>
      <md-text-button data-import-action="asr-pause" ${running ? '' : 'disabled'}>
        <svg slot="icon" class="icon"><use href="icons/sprite.svg#i-${ui.paused ? 'play' : 'pause'}"></use></svg>
        ${ui.paused ? '继续' : '暂停'}
      </md-text-button>
      <md-text-button data-import-action="asr-cancel" ${running ? '' : 'disabled'}>
        <svg slot="icon" class="icon"><use href="icons/sprite.svg#i-x"></use></svg>取消
      </md-text-button>
      <md-text-button data-import-action="asr-apply" ${ui.canApply ? '' : 'disabled'}>
        <svg slot="icon" class="icon"><use href="icons/sprite.svg#i-check"></use></svg>应用原文
      </md-text-button>
    </div>
    ${text}
    <p class="asr-hint">音频上传到本机服务后由本地模型转录，不会访问外网；可随时暂停或取消。</p>
  </div>`;
}

function refreshImportInfo() {
  if (currentSec && currentSec.imported) {
    el.questionList.innerHTML = renderImportInfo(currentSec);
  }
}

async function apiGet(url) {
  const response = await fetch(url);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

async function apiPost(url, body, contentType) {
  const options = { method: 'POST' };
  if (body !== undefined) {
    options.body = body;
    if (contentType) options.headers = { 'Content-Type': contentType };
  }
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function stopAsrPolling() {
  if (asrPollTimer) {
    clearInterval(asrPollTimer);
    asrPollTimer = null;
  }
}

function resetAsr() {
  stopAsrPolling();
  asrJob = null;
  asrUi = { state: 'idle', progress: 0, message: '', text: '', canApply: false, paused: false };
  refreshImportInfo();
}

const ASR_BLANK_STOP = new Set((
  'about after again also always another because been before being between could every first from have ' +
  'here into just like might more most much must never next only other over really right same should ' +
  'since some still sure than that their them then there these they this those through under until very ' +
  'well were what when where which while with would your i me my we us our you he him she it its ' +
  'a an the and or but if so as at by for in of on to up out off no not yes one two ten hello okay well'
).split(' '));

function autoBlanksJs(text) {
  const words = String(text || '').match(/[A-Za-z][A-Za-z'’-]*/g) || [];
  const candidates = [];
  const seen = new Set();
  for (const word of words) {
    const key = word.toLowerCase().replace('’', "'").replace(/^'+|'+$/g, '');
    if (key.length < 4 || ASR_BLANK_STOP.has(key) || seen.has(key)) continue;
    seen.add(key);
    candidates.push(word);
  }
  const limit = words.length >= 9 ? 2 : 1;
  return candidates
    .sort((a, b) => b.replace(/'/g, '').length - a.replace(/'/g, '').length)
    .slice(0, limit);
}

async function startAsr() {
  const sec = currentSec;
  if (!sec || !sec.imported || !sec._file) return;
  stopAsrPolling();
  asrUi = { state: 'running', progress: 0, message: '准备中', text: '', canApply: false, paused: false };
  refreshImportInfo();
  try {
    const name = encodeURIComponent(sec.fileName || 'audio.mp3');
    const data = await apiPost(`/api/asr/start?name=${name}`, await sec._file.arrayBuffer(), 'application/octet-stream');
    asrJob = data.job;
    asrUi.message = data.mock ? '模拟转录中' : '转录中';
    refreshImportInfo();
    pollAsr();
  } catch (error) {
    asrUi.state = 'error';
    asrUi.message = error.message;
    refreshImportInfo();
  }
}

function pollAsr() {
  stopAsrPolling();
  asrPollTimer = setInterval(async () => {
    if (!asrJob) return;
    try {
      const status = await apiGet(`/api/asr/status?job=${encodeURIComponent(asrJob)}`);
      asrUi.state = status.state;
      asrUi.progress = status.progress || 0;
      asrUi.message = status.message || '';
      asrUi.text = status.text || '';
      asrUi.paused = status.state === 'paused';
      asrUi.canApply = status.state === 'done';
      refreshImportInfo();
      if (['done', 'cancelled', 'error'].includes(status.state)) stopAsrPolling();
    } catch (error) {
      stopAsrPolling();
      asrUi.state = 'error';
      asrUi.message = error.message;
      refreshImportInfo();
    }
  }, 700);
}

async function controlAsr(action) {
  if (!asrJob) return;
  try {
    await apiPost(`/api/asr/control?job=${encodeURIComponent(asrJob)}&action=${action}`);
  } catch (error) {
    showSnackbar('操作失败：' + error.message);
  }
}

async function applyAsrResult() {
  if (!asrJob) return;
  try {
    const result = await apiGet(`/api/asr/result?job=${encodeURIComponent(asrJob)}`);
    const segments = result.segments || [];
    if (!segments.length) throw new Error('转写结果为空');
    const sec = currentSec;
    if (!sec || !sec.imported) return;
    const stamp = Date.now();
    sec.sentences = segments.map((seg, i) => ({
      id: `asr_${stamp}_${i}`,
      text: String(seg.text || '').trim(),
      start: Number(seg.start) || 0,
      end: Number(seg.end) || 0,
      imported: true,
      blanks: autoBlanksJs(seg.text),
      links: [],
      weak: [],
    })).filter((sent) => sent.text);
    if (!sec.sentences.length) throw new Error('没有可用的句子');
    sec.start = sec.sentences[0].start;
    sec.end = sec.sentences[sec.sentences.length - 1].end;
    sec.duration = Math.max(0, sec.end - sec.start);
    asrUi.canApply = false;
    renderCurrent();
    showSnackbar(`已应用 ${sec.sentences.length} 句转录原文`);
  } catch (error) {
    showSnackbar('应用失败：' + error.message);
  }
}

async function openImport(file) {
  if (!file) return;
  if (asrJob) resetAsr();
  showSnackbar('正在本地解码音频…');
  try {
    const { segments, duration } = await segmentAudio(file, importSettings);
    const url = URL.createObjectURL(file);
    const shortName = file.name.length > 18 ? file.name.slice(0, 18) + '…' : file.name;
    const sec = {
      id: `import_${Date.now()}`,
      title: `导入 · ${shortName}`,
      cnTitle: '自动分段',
      audio: url,
      duration: duration,
      imported: true,
      fileName: file.name,
      silenceMs: importSettings.minSilenceMs,
      sentences: makeSegmentSentences(segments),
    };
    sec._file = file;
    sections.push(sec);
    curIdx = sections.length - 1;
    renderTabs();
    renderCurrent();
    showSnackbar(`已导入「${file.name}」，自动分成 ${segments.length} 段`);
  } catch (error) {
    console.error(error);
    showSnackbar('音频解码失败：' + (error && error.message ? error.message : '格式不支持'));
  }
}

async function resegmentCurrent() {
  const sec = currentSec;
  if (!sec || !sec.imported || !sec._file) return;
  showSnackbar('正在重新分段…');
  try {
    const { segments, duration } = await segmentAudio(sec._file, importSettings);
    const oldTexts = sec.sentences.map((s) => s.text);
    sec.sentences = makeSegmentSentences(segments, oldTexts);
    sec.duration = duration;
    sec.silenceMs = importSettings.minSilenceMs;
    renderCurrent();
    showSnackbar(`已重新分成 ${segments.length} 段`);
  } catch (error) {
    showSnackbar('重新分段失败：' + (error && error.message ? error.message : ''));
  }
}

function removeImportedSection() {
  if (!currentSec || !currentSec.imported) return;
  if (asrJob) {
    controlAsr('cancel');
    resetAsr();
  }
  URL.revokeObjectURL(currentSec.audio);
  const at = sections.indexOf(currentSec);
  if (at >= 0) sections.splice(at, 1);
  curIdx = clamp(at >= 0 ? Math.min(at, sections.length - 1) : 0, 0, Math.max(0, sections.length - 1));
  renderTabs();
  renderCurrent();
  showSnackbar('已移除导入的音频');
}

function openSegmentDialog() {
  if (!currentSec || !currentSec.imported) return;
  el.silenceSlider.value = importSettings.minSilenceMs;
  el.sensitivitySlider.value = importSettings.sensitivity;
  el.silenceValue.textContent = `${importSettings.minSilenceMs} ms`;
  el.sensitivityValue.textContent = `${importSettings.sensitivity}%`;
  if (typeof el.segmentDialog.show === 'function') el.segmentDialog.show().catch(() => {});
}

function openEditDialog(sentIdx) {
  if (!currentSec || !currentSec.imported) return;
  const sent = currentSec.sentences[sentIdx];
  if (!sent) return;
  editingSentIdx = sentIdx;
  el.editDialogTitle.textContent = `编辑第 ${sentIdx + 1} 段文本`;
  el.editTextarea.value = sent.placeholder ? '' : sent.text;
  if (typeof el.editDialog.show === 'function') el.editDialog.show().catch(() => {});
  requestAnimationFrame(() => el.editTextarea.focus());
}

function saveEdit() {
  const sec = currentSec;
  if (!sec || !sec.imported || editingSentIdx < 0) return;
  const sent = sec.sentences[editingSentIdx];
  if (!sent) return;
  const value = el.editTextarea.value.trim();
  sent.placeholder = !value;
  sent.text = value || segmentPlaceholder(editingSentIdx);
  el.editDialog.close();
  editingSentIdx = -1;
  renderCurrent();
  showSnackbar('已保存段落文本');
}

/* ============================================================
   Question import
   ============================================================ */

const OPTION_KEYS = 'ABCDEFGH';

function parseQuestionOptions(raw) {
  const list = Array.isArray(raw) ? raw : [];
  return list.map((item, index) => {
    const fallback = OPTION_KEYS[index] || String(index + 1);
    if (typeof item === 'string') {
      const match = item.match(/^\s*([A-Za-z])\s*[\.、:：\)]\s*(.*)$/);
      return {
        key: (match ? match[1] : fallback).toUpperCase(),
        text: (match ? match[2] : item).trim(),
      };
    }
    if (item && typeof item === 'object') {
      return {
        key: String(item.key ?? item.label ?? fallback).toUpperCase(),
        text: String(item.text ?? item.content ?? '').trim(),
      };
    }
    return null;
  }).filter((option) => option && option.text);
}

function normalizeImportedQuestions(raw) {
  let list = raw;
  if (!Array.isArray(list) && raw && Array.isArray(raw.questions)) list = raw.questions;
  if (!Array.isArray(list)) throw new Error('顶层应为数组或 { "questions": [...] }');

  return list.map((item, index) => {
    if (!item || typeof item !== 'object') throw new Error(`第 ${index + 1} 项不是题目对象`);
    const prompt = String(item.prompt ?? item.question ?? item.stem ?? '').trim();
    if (!prompt) throw new Error(`第 ${index + 1} 题缺少 prompt`);
    const options = parseQuestionOptions(item.options);
    if (options.length < 2) throw new Error(`第 ${index + 1} 题至少需要 2 个选项`);
    return {
      id: item.id ?? index + 1,
      section: item.section ?? item.sectionId ?? 1,
      prompt,
      options,
      answer: String(item.answer ?? '').toUpperCase().replace(/[^A-Z]/g, ''),
      anchorSent: String(item.anchorSent ?? item.anchor ?? ''),
      cue: String(item.cue ?? ''),
    };
  });
}

const Q_RANGE_RE = /^(\d{1,2})\s*[-–—~～至和]\s*(\d{1,2})\s*[.、)）:：]?\s*(.*)$/;
const Q_SINGLE_RE = /^(?:第\s*)?(\d{1,2})\s*(?:[.、)）:：]|题|question)\s*(.*)$/i;
const OPT_RE = /^([A-Za-z])\s*[.、)）:：]\s*(.*)$/;
const ANS_RE = /^(?:答案|answer|key)\s*[:：]?\s*([A-Za-z]{1,6})\s*$/i;

function sectionForQuestionNumber(number) {
  for (let i = 0; i < sections.length; i++) {
    const sec = sections[i];
    const nums = (String(sec.title || '') + ' ' + String(sec.cnTitle || '')).match(/\d+/g);
    if (!nums || !nums.length) continue;
    const values = nums.map(Number);
    const low = Math.min(...values);
    const high = Math.max(...values);
    if (number >= low && number <= high) return sec.id ?? i + 1;
  }
  return sections[0]?.id ?? 1;
}

function parseQuestionText(text) {
  const blocks = [];
  let current = null;
  const newBlock = (numbers, prompt) => {
    const block = { numbers, prompt: String(prompt || '').trim(), options: [], answer: '' };
    blocks.push(block);
    return block;
  };

  for (const rawLine of String(text || '').split(/\r?\n/)) {
    const line = rawLine.trim()
      .replace(/^[\(（]\s*(\d{1,2})\s*[\)）]/, '$1. ')
      .replace(/^Q\s*(\d{1,2})\s*[.、)）:：]?\s*/i, '$1. ');
    if (!line) continue;

    let match = line.match(Q_RANGE_RE);
    if (match) {
      current = newBlock([Number(match[1]), Number(match[2])], match[3]);
      continue;
    }
    match = line.match(Q_SINGLE_RE);
    if (match) {
      current = newBlock([Number(match[1])], match[2]);
      continue;
    }

    const option = line.match(OPT_RE);
    if (option) {
      if (!current) current = newBlock([blocks.length + 1], '');
      current.options.push({ key: option[1].toUpperCase(), text: option[2].trim() });
      continue;
    }

    const answer = line.match(ANS_RE);
    if (answer) {
      if (current) current.answer = answer[1].toUpperCase().replace(/[^A-Z]/g, '');
      continue;
    }

    if (!current) continue;
    if (!current.options.length) current.prompt = [current.prompt, line].filter(Boolean).join(' ');
    else current.options[current.options.length - 1].text += ' ' + line;
  }

  return blocks.filter((block) => block.prompt).map((block) => {
    const first = block.numbers[0];
    return {
      id: first,
      section: sectionForQuestionNumber(first),
      prompt: block.prompt.trim(),
      options: block.options,
      answer: block.answer,
      anchorSent: '',
      cue: block.numbers.length > 1
        ? `回答第${block.numbers[0]}至第${block.numbers[1]}小题`
        : `回答第${first}小题`,
    };
  });
}

async function importQuestionsFile(file, directText = '') {
  if (!file && !directText) return;
  try {
    const text = directText || await file.text();
    const trimmed = text.trim();
    let list;
    if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
      let raw;
      try {
        raw = JSON.parse(trimmed);
      } catch (_) {
        const match = trimmed.match(/window\.LESSON_DATA\s*=\s*([\s\S]*?);?\s*$/);
        if (!match) throw new Error('不是合法的 JSON 文本');
        raw = JSON.parse(match[1].replace(/;\s*$/, ''));
      }
      list = normalizeImportedQuestions(raw);
    } else {
      list = parseQuestionText(text);
    }
    if (!list.length) throw new Error('没有识别到题目');

    questions.length = 0;
    questions.push(...list);

    const validKeys = new Set(list.flatMap((q) => q.options.map((o) => o.key)));
    const answerKeys = new Set(list.flatMap((q) => q.answer.split('')));
    const invalid = [...answerKeys].filter((key) => key && !validKeys.has(key));

    const firstMatch = sections.findIndex((sec, idx) => questions.some((q) => matchesSection(q, sec, idx)));
    if (firstMatch >= 0 && !questions.some((q) => matchesSection(q, currentSec, curIdx))) curIdx = firstMatch;

    renderCurrent();
    showSnackbar(
      `已导入 ${list.length} 道题${invalid.length ? `（答案字母 ${invalid.join('')} 无对应选项）` : ''}`
    );
  } catch (error) {
    showSnackbar('题目导入失败：' + (error && error.message ? error.message : '格式错误'));
  }
}

/* ============================================================
   Event wiring
   ============================================================ */

function bindEvents() {
  el.sectionTabs.addEventListener('change', () => {
    const index = el.sectionTabs.activeTabIndex;
    // Material Web may dispatch a change event asynchronously after a
    // programmatic activeTabIndex write; ignore those echoed events.
    if (index === expectedTabIndex) return;
    goSection(index);
  });

  el.prevBtn.addEventListener('click', () => goSection(curIdx - 1));
  el.nextBtn.addEventListener('click', () => goSection(curIdx + 1));

  el.questionList.addEventListener('click', (event) => {
    const reveal = event.target.closest('[data-reveal]');
    if (reveal) { revealQuestion(Number(reveal.dataset.reveal)); return; }
    const locate = event.target.closest('[data-locate]');
    if (locate) { locateQuestion(Number(locate.dataset.locate)); return; }
    const option = event.target.closest('.q-option');
    if (option && event.detail <= 1) toggleOption(option);
  });

  el.transcriptBody.addEventListener('click', (event) => {
    cancelWordClick();
    const editBtn = event.target.closest('.sent-edit');
    if (editBtn) {
      event.stopPropagation();
      openEditDialog(Number(editBtn.dataset.edit));
      return;
    }
    const blank = event.target.closest('.blank');
    if (blank) {
      blank.classList.add('revealed');
      event.stopPropagation();
      return;
    }
    const selection = window.getSelection();
    if (selection && !selection.isCollapsed && String(selection).trim()) return;
    const sentence = event.target.closest('.sentence');
    if (!sentence) return;
    if (event.target.closest('.t-word')) {
      // Delay so a double-click on a word opens the dictionary instead of playing.
      wordClickTimer = setTimeout(() => {
        wordClickTimer = null;
        playSentence(sentence);
      }, 220);
      return;
    }
    playSentence(sentence);
  });

  el.transcriptBody.addEventListener('keydown', (event) => {
    const blank = event.target.closest('.blank');
    if (blank && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      blank.classList.add('revealed');
      return;
    }
    const sentence = event.target.closest('.sentence');
    if (sentence && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault();
      playSentence(sentence);
    }
  });

  el.transcriptBody.addEventListener('dblclick', (event) => {
    const sentence = event.target.closest('.sentence');
    if (sentence && sentence.classList.contains('imported')) {
      event.stopPropagation();
      cancelWordClick();
      openEditDialog(Number(sentence.dataset.sentId.split('-')[1]));
      return;
    }
    const word = event.target.closest('.t-word, .blank-word');
    if (!word) return;
    event.stopPropagation();
    cancelWordClick();
    showWordPopup(word.dataset.w || word.textContent, event);
  });

  document.addEventListener('mouseup', (event) => {
    if (event.target.closest && event.target.closest('.word-popup')) return;
    setTimeout(() => {
      const selection = window.getSelection();
      if (!selection || selection.isCollapsed || selection.rangeCount === 0) return;
      let node = selection.getRangeAt(0).commonAncestorContainer;
      if (node && node.nodeType === 3) node = node.parentElement;
      if (!node || !node.closest || !node.closest('#transcriptBody, #questionList')) return;
      if (node.closest('.sentence.imported')) return;
      const got = phraseFromSelection(selection);
      if (!got.text) return;
      const words = got.text.split(' ').filter(Boolean);
      if (!words.length || words.length > 10) return;
      if (words.length === 1) showWordPopup(words[0], event);
      else showPhrasePopup(got.display, event, got.hadBlank);
    }, 0);
  });

  document.addEventListener('click', (event) => {
    if (Date.now() < popupKeepUntil) return;
    const t = event.target;
    if (t.closest && (t.closest('.word-popup') || t.closest('.t-word') || t.closest('.blank'))) return;
    closePopups();
  });

  el.playBtn.addEventListener('click', togglePlay);
  el.player.addEventListener('play', updatePlayIcon);
  el.player.addEventListener('pause', updatePlayIcon);
  el.player.addEventListener('ended', updatePlayIcon);
  el.player.addEventListener('loadedmetadata', applySectionWindow);
  el.player.addEventListener('timeupdate', () => {
    const t = el.player.currentTime;
    const { start, end } = sectionWindow(currentSec);
    if (!seeking) el.seekSlider.value = clamp(t, start, end || t);
    el.curTime.textContent = formatTime(Math.max(0, t - start));

    if (end && t >= end - 0.04 && !el.player.paused) {
      el.player.pause();
      el.player.currentTime = end;
      if (autoNext && curIdx < sections.length - 1) {
        const startedAt = curIdx;
        goSection(startedAt + 1);
        seekThenPlay(sectionWindow(currentSec).start);
      }
    }

    let playingIdx = -1;
    $$('.sentence', el.transcriptBody).forEach((sentence, index) => {
      const start = parseFloat(sentence.dataset.start);
      const end = parseFloat(sentence.dataset.end);
      const on = t >= start && t < end;
      sentence.classList.toggle('playing', on);
      if (on) playingIdx = index;
    });
    if (playingIdx !== lastPlayingIdx) {
      lastPlayingIdx = playingIdx;
      if (playingIdx >= 0) onPlayingSentenceChanged(playingIdx);
    }
  });
  el.player.addEventListener('volumechange', updateMuteIcon);
  el.player.addEventListener('ended', () => {
    if (!autoNext || curIdx >= sections.length - 1) return;
    const startedAt = curIdx;
    setTimeout(() => {
      if (!autoNext || curIdx !== startedAt) return;
      goSection(startedAt + 1);
      seekThenPlay(sectionWindow(currentSec).start);
    }, 650);
  });

  el.seekSlider.addEventListener('input', () => {
    seeking = true;
    cancelWordClick();
    cancelPendingSeek();
    clearTimeout(stopTimer);
    stopTimer = null;
    const value = Number(el.seekSlider.value);
    if (Number.isFinite(value)) {
      el.player.currentTime = value;
      el.curTime.textContent = formatTime(value);
    }
  });
  el.seekSlider.addEventListener('change', () => { seeking = false; });

  el.speedSel.addEventListener('change', () => {
    const rate = parseFloat(el.speedSel.value);
    if (Number.isFinite(rate) && rate > 0) el.player.playbackRate = rate;
  });

  el.muteBtn.addEventListener('click', () => {
    el.player.muted = !el.player.muted;
    updateMuteIcon();
  });

  // Material filter chips redispatch the original click event, not `change`.
  el.transcriptToggle.addEventListener('click', () => {
    transcriptVisible = el.transcriptToggle.selected;
    applyTranscriptState();
  });

  el.onlyTranscriptBtn.addEventListener('click', () => {
    onlyTranscript = el.onlyTranscriptBtn.selected;
    if (onlyTranscript) transcriptVisible = true;
    applyTranscriptState();
  });

  el.blankBtn.addEventListener('click', () => {
    blankMode = el.blankBtn.selected;
    applyBlankMode();
    if (!$$('.blank', el.transcriptBody).length) showSnackbar('本段没有挖空内容');
  });

  el.followBtn.addEventListener('click', () => {
    followMode = el.followBtn.selected;
    followPausedUntil = 0;
    if (followMode && lastPlayingIdx >= 0) onPlayingSentenceChanged(lastPlayingIdx);
  });

  el.autoNextBtn.addEventListener('click', () => {
    autoNext = el.autoNextBtn.selected;
  });

  el.revealAllBtn.addEventListener('click', revealAll);
  el.resetBtn.addEventListener('click', resetSection);

  el.fontMinusBtn.addEventListener('click', () => setFontStep(fontStep - 1));
  el.fontPlusBtn.addEventListener('click', () => setFontStep(fontStep + 1));
  el.fontLevelBtn.addEventListener('click', () => setFontStep(FONT_DEFAULT));

  const openHelp = () => {
    if (typeof el.helpDialog.show === 'function') el.helpDialog.show().catch(() => {});
  };
  el.helpBtn.addEventListener('click', openHelp);
  el.helpCloseBtn.addEventListener('click', () => el.helpDialog.close());

  el.divider.addEventListener('pointerdown', startDrag);
  el.divider.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
    event.preventDefault();
    colRatio = clamp(colRatio + (event.key === 'ArrowRight' ? 0.04 : -0.04), 0.25, 0.75);
    applyColRatio();
    applyFontScale();
  });

  document.addEventListener('keydown', (event) => {
    const target = event.target;
    const interactive = target.closest && target.closest('input, textarea, select, button, md-text-button, md-icon-button, md-filter-chip, md-slider, md-outlined-select, md-tabs, md-primary-tab, [contenteditable]');

    if (event.key === 'Escape') {
      closePopups();
      if (el.helpDialog.open) el.helpDialog.close();
      if (el.questionTextDialog.open) el.questionTextDialog.close();
      return;
    }
    if (event.key === '?') { event.preventDefault(); openHelp(); return; }
    if (event.key === '-' || event.key === '_') { event.preventDefault(); setFontStep(fontStep - 1); return; }
    if (event.key === '=' || event.key === '+') { event.preventDefault(); setFontStep(fontStep + 1); return; }

    const typing = target.closest && target.closest('input, textarea, select, [contenteditable]');
    if (typing) return;
    const navKeys = [' ', 'Enter', 'ArrowLeft', 'ArrowRight', 'PageUp', 'PageDown'];
    if (interactive && navKeys.includes(event.key)) return;
    if (target.closest && target.closest('.sentence, .blank') && navKeys.includes(event.key)) return;

    if (event.key === ' ' || event.code === 'Space') {
      event.preventDefault();
      togglePlay();
      return;
    }
    if (event.key === 'PageDown' || event.key === 'ArrowRight') {
      event.preventDefault();
      goSection(curIdx + 1);
      return;
    }
    if (event.key === 'PageUp' || event.key === 'ArrowLeft') {
      event.preventDefault();
      goSection(curIdx - 1);
      return;
    }
    if (event.key === 'a' || event.key === 'A') { event.preventDefault(); revealAll(); return; }
    if (event.key === 'h' || event.key === 'H') { event.preventDefault(); resetSection(); return; }
  });

  // Question import (paste text or pick a JSON/TXT file)
  const openQuestionTextDialog = () => {
    if (typeof el.questionTextDialog.show === 'function') el.questionTextDialog.show().catch(() => {});
    requestAnimationFrame(() => el.questionTextarea.focus());
  };
  el.importQuestionsBtn.addEventListener('click', openQuestionTextDialog);
  el.questionTextFileBtn.addEventListener('click', () => el.questionsInput.click());
  el.questionTextCancelBtn.addEventListener('click', () => el.questionTextDialog.close());
  el.questionTextImportBtn.addEventListener('click', () => {
    const text = el.questionTextarea.value;
    if (!text.trim()) {
      showSnackbar('请先粘贴题目文本');
      return;
    }
    el.questionTextDialog.close();
    importQuestionsFile(null, text);
  });
  el.questionsInput.addEventListener('change', (event) => {
    const file = event.target.files && event.target.files[0];
    event.target.value = '';
    if (el.questionTextDialog.open) el.questionTextDialog.close();
    importQuestionsFile(file);
  });

  // Audio import & segmentation
  el.importBtn.addEventListener('click', () => el.audioInput.click());
  el.audioInput.addEventListener('change', (event) => {
    const file = event.target.files && event.target.files[0];
    event.target.value = '';
    openImport(file);
  });

  el.questionList.addEventListener('click', (event) => {
    const action = event.target.closest('[data-import-action]');
    if (!action) return;
    const name = action.dataset.importAction;
    if (name === 'import-audio') el.audioInput.click();
    if (name === 'import-questions') openQuestionTextDialog();
    if (name === 'resegment') openSegmentDialog();
    if (name === 'clear') removeImportedSection();
    if (name === 'asr-start') startAsr();
    if (name === 'asr-pause') controlAsr(asrUi.paused ? 'resume' : 'pause');
    if (name === 'asr-cancel') controlAsr('cancel');
    if (name === 'asr-apply') applyAsrResult();
  });

  // Theme switcher (Light / Dark)
  const applyTheme = (mode) => {
    const dark = mode === 'dark';
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    if (el.themeBtn) {
      el.themeBtn.innerHTML = `<svg class="icon"><use href="icons/sprite.svg#i-${dark ? 'sun' : 'moon'}"></use></svg>`;
      el.themeBtn.setAttribute('aria-label', dark ? '切换浅色模式' : '切换深色模式');
      el.themeBtn.title = dark ? '切换为浅色主题' : '切换为深色主题';
    }
  };
  const savedTheme = (() => {
    try { return localStorage.getItem('vocaline.theme'); } catch { return null; }
  })();
  const initialTheme = savedTheme || (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
  applyTheme(initialTheme);
  if (el.themeBtn) {
    el.themeBtn.addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      applyTheme(next);
      try { localStorage.setItem('vocaline.theme', next); } catch { /* ignore */ }
    });
  }

  // Drag & drop audio anywhere on the window
  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
  window.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth += 1;
    if (el.dropOverlay) el.dropOverlay.classList.add('show');
  });
  window.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
  });
  window.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0 && el.dropOverlay) el.dropOverlay.classList.remove('show');
  });
  window.addEventListener('drop', (e) => {
    dragDepth = 0;
    if (el.dropOverlay) el.dropOverlay.classList.remove('show');
    if (!hasFiles(e)) return;
    e.preventDefault();
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) openImport(file);
  });

  el.segmentBtn.addEventListener('click', openSegmentDialog);
  el.silenceSlider.addEventListener('input', () => {
    el.silenceValue.textContent = `${el.silenceSlider.value} ms`;
  });
  el.sensitivitySlider.addEventListener('input', () => {
    el.sensitivityValue.textContent = `${el.sensitivitySlider.value}%`;
  });
  el.segmentCancelBtn.addEventListener('click', () => el.segmentDialog.close());
  el.segmentApplyBtn.addEventListener('click', () => {
    importSettings = {
      minSilenceMs: Number(el.silenceSlider.value),
      sensitivity: Number(el.sensitivitySlider.value),
    };
    el.segmentDialog.close();
    resegmentCurrent();
  });

  el.editCancelBtn.addEventListener('click', () => {
    el.editDialog.close();
    editingSentIdx = -1;
  });
  el.editSaveBtn.addEventListener('click', saveEdit);

  window.addEventListener('resize', () => {
    closePopups();
  });
}

function updateMuteIcon() {
  el.muteBtn.innerHTML = `<svg class="icon"><use href="icons/sprite.svg#i-${el.player.muted ? 'mute' : 'volume'}"></use></svg>`;
  el.muteBtn.setAttribute('aria-label', el.player.muted ? '取消静音' : '静音');
}

let dragging = false;

function startDrag(event) {
  if (event.button != null && event.button !== 0) return;
  dragging = true;
  document.body.classList.add('col-dragging');
  event.preventDefault();
}

function onDragMove(event) {
  if (!dragging) return;
  const rect = el.workspace.getBoundingClientRect();
  const x = (event.touches ? event.touches[0].clientX : event.clientX) - rect.left;
  const usable = rect.width - 16;
  if (usable <= 0) return;
  colRatio = clamp((x - 8) / usable, 0.25, 0.75);
  applyColRatio();
  applyFontScale();
}

function stopDrag() {
  if (!dragging) return;
  dragging = false;
  document.body.classList.remove('col-dragging');
  applyFontScale();
}

/* ============================================================
   Init
   ============================================================ */

function init() {
  if (DATA && DATA.meta && DATA.meta.title) {
    document.title = `${DATA.meta.title} · 声线听力讲评`;
  }
  transcriptVisible = !DATA || !DATA.meta || DATA.meta.showTranscript !== false;
  el.transcriptToggle.selected = transcriptVisible;

  renderTabs();
  renderCurrent();
  setupFollowPause();
  bindEvents();
  window.addEventListener('pointermove', onDragMove);
  window.addEventListener('pointerup', stopDrag);
  window.addEventListener('pointercancel', stopDrag);

  setFontStep(FONT_DEFAULT);
  applyBlankMode();
  applyTranscriptState();
  updateMuteIcon();

  // Keep the tab indicator correct even if the custom element upgrades late.
  if (sections.length) {
    requestAnimationFrame(() => {
      el.sectionTabs.activeTabIndex = curIdx;
    });
  }
}

init();
