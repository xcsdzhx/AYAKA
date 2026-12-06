// 只选浏览器标记为本地服务的普通话音色。
const preferredLanguages = ['zh-cn', 'cmn-cn', 'zh-hans-cn', 'zh-hans', 'zh-sg', 'zh-tw', 'cmn', 'zh'];
let stopCurrent;

export function localChineseVoice() {
  if (typeof globalThis.SpeechSynthesisUtterance !== 'function') return null;
  const voices = globalThis.speechSynthesis?.getVoices() || [];
  for (const language of preferredLanguages) {
    const match = voices.find(voice => voice.localService === true &&
      voice.lang.toLowerCase().replaceAll('_', '-') === language);
    if (match) return match;
  }
  return null;
}

function waitForVoice(signal) {
  const voice = localChineseVoice();
  const synth = globalThis.speechSynthesis;
  if (voice || !synth || signal?.aborted || typeof globalThis.SpeechSynthesisUtterance !== 'function') return voice;
  return new Promise(resolve => {
    const finish = () => {
      clearTimeout(timer);
      synth.removeEventListener('voiceschanged', update);
      signal?.removeEventListener('abort', finish);
      resolve(localChineseVoice());
    };
    const update = () => { if (localChineseVoice()) finish(); };
    const timer = setTimeout(finish, 500);
    synth.addEventListener('voiceschanged', update);
    signal?.addEventListener('abort', finish, { once: true });
    update();
  });
}

export async function speakLocalChinese(text, rate, { signal, onStart } = {}) {
  const voice = await waitForVoice(signal);
  if (signal?.aborted) return 'cancelled';
  if (!voice) return 'unavailable';
  stopCurrent?.();
  const synth = globalThis.speechSynthesis;
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.voice = voice;
  utterance.lang = voice.lang;
  utterance.rate = Math.max(0.70, Math.min(1.30, Number(rate) || 1));
  return new Promise(resolve => {
    let finished = false;
    let timer;
    const finish = (result, cancel = false) => {
      if (finished) return;
      finished = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', stop);
      utterance.onstart = utterance.onend = utterance.onerror = null;
      if (stopCurrent === stop) {
        stopCurrent = undefined;
        if (cancel) synth.cancel();
      }
      resolve(result);
    };
    const stop = () => finish('cancelled', true);
    stopCurrent = stop;
    signal?.addEventListener('abort', stop, { once: true });
    utterance.onstart = () => {
      clearTimeout(timer);
      timer = setTimeout(() => finish('failed', true), Math.max(12000, text.length * 650));
      onStart?.();
    };
    utterance.onend = () => finish('played');
    utterance.onerror = () => finish('failed');
    timer = setTimeout(() => finish('failed', true), 5000);
    try { synth.speak(utterance); }
    catch { finish('failed'); }
  });
}
