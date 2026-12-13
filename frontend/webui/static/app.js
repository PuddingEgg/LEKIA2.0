const state = {
  sessionId: localStorage.getItem("lekia_session_id") || "",
  userId: localStorage.getItem("lekia_user_id") || "",
  modelConfig: null,
  live2d: null,
  stageHistory: [],
  lastResponseMs: null,
  chatBusy: false,
  speaking: false,
  voicePromptQueue: [],
  asrConfig: null,
  audioContext: null,
  microphoneWorkletLoaded: false,
  microphoneStream: null,
  microphoneSourceNode: null,
  microphoneProcessorNode: null,
  microphoneMuteNode: null,
  microphoneChunkResampler: null,
  manualRecordingChunks: [],
  manualRecording: false,
};

const STAGE_ORDER = ["assessment", "education", "intervention", "homework"];
const ASR_TARGET_SAMPLE_RATE = 16000;
const ASR_MIN_RECORDING_SECONDS = 0.45;
const ASR_SILENCE_WINDOW_MS = 30;
const ASR_SILENCE_PADDING_MS = 120;
const STAGE_META = {
  assessment: {
    short: "Assessment",
    title: "Assessment",
    note: "Receive the emotion and identify the entry point.",
  },
  education: {
    short: "Education",
    title: "Education",
    note: "Spot the pattern and offer understanding and guidance.",
  },
  intervention: {
    short: "Intervention",
    title: "Intervention",
    note: "Clarify the target and practice with a concrete scenario.",
  },
  homework: {
    short: "Homework",
    title: "Homework",
    note: "Route into homework or close the conversation naturally.",
  },
};

const elements = {
  chatForm: document.getElementById("chatForm"),
  messageInput: document.getElementById("messageInput"),
  messages: document.getElementById("messages"),
  composerActionButton: document.getElementById("composerActionButton"),
  resetButton: document.getElementById("resetButton"),
  statusText: document.getElementById("statusText"),
  stageBadge: document.getElementById("stageBadge"),
  modelTitle: document.getElementById("modelTitle"),
  ttsToggle: document.getElementById("ttsToggle"),
  asrIndicator: document.getElementById("asrIndicator"),
  asrIndicatorText: document.getElementById("asrIndicatorText"),
  zoomInButton: document.getElementById("zoomInButton"),
  zoomOutButton: document.getElementById("zoomOutButton"),
  zoomResetButton: document.getElementById("zoomResetButton"),
  journeyPanel: document.getElementById("journeyPanel"),
  journeyBody: document.getElementById("journeyBody"),
  journeyToggleButton: document.getElementById("journeyToggleButton"),
  stageRail: document.getElementById("stageRail"),
  journeySnapshot: document.getElementById("journeySnapshot"),
  journeyReason: document.getElementById("journeyReason"),
  journeyPulse: document.getElementById("journeyPulse"),
  stageBackgroundImage: document.getElementById("stageBackgroundImage"),
};

class Live2DStageController {
  constructor(canvas) {
    this.canvas = canvas;
    this.app = null;
    this.model = null;
    this.defaultScale = 1;
    this.currentScale = 1;
    this.dragging = false;
    this.dragPointerId = null;
    this.dragStart = null;
    this.modelStart = null;
    this.mouthValue = 0;
    this.audio = null;
    this.audioContext = null;
    this.analyser = null;
    this.mediaSource = null;
    this.audioFrame = null;
    this.expressionDefinitions = new Map();
    this.activeExpression = null;
  }

  async load(modelUrl, expressionAssets = {}) {
    if (!window.PIXI || !window.PIXI.live2d || !window.PIXI.live2d.Live2DModel) {
      throw new Error("Live2D runtime is not available.");
    }

    this.app = new PIXI.Application({
      view: this.canvas,
      autoStart: true,
      antialias: true,
      autoDensity: true,
      backgroundAlpha: 0,
      resizeTo: this.canvas.parentElement,
    });

    const { Live2DModel } = window.PIXI.live2d;
    this.model = await Live2DModel.from(modelUrl, {
      autoInteract: false,
      autoUpdate: true,
    });

    this.model.anchor.set(0.5, 0.5);
    this.canvas.style.touchAction = "none";
    this.canvas.style.cursor = "grab";
    this.app.stage.addChild(this.model);
    this._fitModel();
    this._bindStageEvents();
    await this._loadExpressions(expressionAssets);

    const internalModel = this.model.internalModel;
    if (internalModel && internalModel.on) {
      internalModel.on("afterMotionUpdate", () => {
        if (internalModel.coreModel && internalModel.coreModel.setParameterValueById) {
          internalModel.coreModel.setParameterValueById("ParamMouthOpenY", this.mouthValue);
        }
        this._applyActiveExpression();
      });
    }

    window.addEventListener("resize", () => this._fitModel());
  }

  _fitModel() {
    if (!this.model || !this.app) {
      return;
    }

    const viewWidth = this.app.renderer.width;
    const viewHeight = this.app.renderer.height;
    const scaleX = (viewWidth * 0.3) / this.model.width;
    const scaleY = (viewHeight * 0.66) / this.model.height;
    this.defaultScale = Math.max(0.08, Math.min(scaleX, scaleY));
    this.currentScale = this.defaultScale;
    this.model.scale.set(this.defaultScale);
    this.model.position.set(viewWidth * 0.5, viewHeight * 0.82);
    this._resetFocus();
  }

  _bindStageEvents() {
    this.canvas.addEventListener("pointerenter", (event) => {
      if (!this.dragging) {
        this._focus(event);
      }
    });
    this.canvas.addEventListener("pointermove", (event) => {
      if (this.dragging) {
        this._moveDrag(event);
        return;
      }
      this._focus(event);
    });
    this.canvas.addEventListener("pointerleave", () => {
      if (this.dragging) {
        this._endDrag();
      }
      this._resetFocus();
    });
    this.canvas.addEventListener("pointerdown", (event) => this._startDrag(event));
    this.canvas.addEventListener("pointerup", () => this._endDrag());
    this.canvas.addEventListener("pointercancel", () => this._endDrag());
    this.canvas.addEventListener(
      "wheel",
      (event) => {
        event.preventDefault();
        this.zoomBy(event.deltaY < 0 ? 0.08 : -0.08);
      },
      { passive: false }
    );
  }

  _focus(event) {
    if (!this.model) {
      return;
    }
    const rect = this.canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    this.model.focus(x, y);
  }

  _startDrag(event) {
    if (!this.model || event.button !== 0) {
      return;
    }
    this.dragging = true;
    this.dragPointerId = event.pointerId;
    this.dragStart = { x: event.clientX, y: event.clientY };
    this.modelStart = { x: this.model.position.x, y: this.model.position.y };
    this.canvas.setPointerCapture(event.pointerId);
    this.canvas.style.cursor = "grabbing";
  }

  _moveDrag(event) {
    if (!this.dragging || event.pointerId !== this.dragPointerId || !this.model) {
      return;
    }
    const dx = event.clientX - this.dragStart.x;
    const dy = event.clientY - this.dragStart.y;
    this.model.position.set(this.modelStart.x + dx, this.modelStart.y + dy);
  }

  _endDrag() {
    if (!this.dragging) {
      return;
    }
    this.dragging = false;
    this.dragPointerId = null;
    this.dragStart = null;
    this.modelStart = null;
    this.canvas.style.cursor = "grab";
  }

  _resetFocus() {
    if (!this.model) {
      return;
    }
    const focusController = this.model.internalModel && this.model.internalModel.focusController;
    if (!focusController) {
      return;
    }

    focusController.x = 0;
    focusController.y = 0;

    if ("targetX" in focusController) {
      focusController.targetX = 0;
    }
    if ("targetY" in focusController) {
      focusController.targetY = 0;
    }
    if ("vx" in focusController) {
      focusController.vx = 0;
    }
    if ("vy" in focusController) {
      focusController.vy = 0;
    }
  }

  zoomBy(amount) {
    if (!this.model) {
      return;
    }
    this.currentScale = Math.max(0.08, Math.min(3.2, this.currentScale + amount));
    this.model.scale.set(this.currentScale);
  }

  resetView() {
    this._fitModel();
  }

  async _loadExpressions(expressionAssets) {
    this.expressionDefinitions.clear();
    const entries = Object.entries(expressionAssets || {});
    for (const [key, asset] of entries) {
      if (!asset || !asset.url) {
        continue;
      }
      try {
        const response = await fetch(asset.url);
        if (!response.ok) {
          throw new Error(`Failed to load ${asset.url}`);
        }
        const payload = await response.json();
        this.expressionDefinitions.set(key, {
          key,
          label: asset.label || key,
          parameters: Array.isArray(payload.Parameters) ? payload.Parameters : [],
        });
      } catch (error) {
        console.warn(`Expression asset failed to load: ${key}`, error);
      }
    }
  }

  _applyActiveExpression() {
    if (!this.activeExpression || !this.model || !this.model.internalModel || !this.model.internalModel.coreModel) {
      return;
    }

    const elapsed = performance.now() - this.activeExpression.startedAt;
    const { fadeInMs, holdMs, fadeOutMs, definition, baseValues } = this.activeExpression;
    const totalMs = fadeInMs + holdMs + fadeOutMs;
    const coreModel = this.model.internalModel.coreModel;
    if (elapsed >= totalMs) {
      this._restoreExpressionBaseValues(coreModel, baseValues);
      this.activeExpression = null;
      return;
    }

    let weight = 1;
    if (elapsed < fadeInMs) {
      weight = elapsed / fadeInMs;
    } else if (elapsed > fadeInMs + holdMs) {
      weight = 1 - (elapsed - fadeInMs - holdMs) / fadeOutMs;
    }

    for (const parameter of definition.parameters) {
      const baseValue = baseValues.get(parameter.Id) ?? 0;
      const value = Number(parameter.Value) || 0;
      if (coreModel.setParameterValueById) {
        coreModel.setParameterValueById(parameter.Id, baseValue + value * weight);
      }
    }
  }

  _getParameterValue(coreModel, parameterId) {
    if (coreModel.getParameterValueById) {
      return coreModel.getParameterValueById(parameterId);
    }
    if (coreModel.getParameterIndex && coreModel.getParameterValueByIndex) {
      const index = coreModel.getParameterIndex(parameterId);
      if (index >= 0) {
        return coreModel.getParameterValueByIndex(index);
      }
    }
    return 0;
  }

  _restoreExpressionBaseValues(coreModel, baseValues) {
    if (!coreModel || !coreModel.setParameterValueById || !baseValues) {
      return;
    }
    for (const [parameterId, value] of baseValues.entries()) {
      coreModel.setParameterValueById(parameterId, value);
    }
  }

  triggerExpression(key) {
    if (!key) {
      this.activeExpression = null;
      return;
    }

    const definition = this.expressionDefinitions.get(key);
    if (!definition) {
      console.warn(`Unknown expression: ${key}`);
      return;
    }

    const coreModel = this.model && this.model.internalModel && this.model.internalModel.coreModel;
    const baseValues = new Map();
    if (coreModel) {
      for (const parameter of definition.parameters) {
        baseValues.set(parameter.Id, this._getParameterValue(coreModel, parameter.Id));
      }
    }

    this.activeExpression = {
      definition,
      baseValues,
      startedAt: performance.now(),
      fadeInMs: 220,
      holdMs: 6200,
      fadeOutMs: 580,
    };
  }

  clearExpression() {
    if (this.activeExpression && this.model && this.model.internalModel && this.model.internalModel.coreModel) {
      this._restoreExpressionBaseValues(
        this.model.internalModel.coreModel,
        this.activeExpression.baseValues,
      );
    }
    this.activeExpression = null;
  }

  stopAudio() {
    if (this.audio) {
      this.audio.pause();
      this.audio.src = "";
      this.audio.load();
      this.audio = null;
    }
    if (this.audioFrame) {
      cancelAnimationFrame(this.audioFrame);
      this.audioFrame = null;
    }
    if (this.mediaSource) {
      try {
        this.mediaSource.disconnect();
      } catch (error) {
        console.debug(error);
      }
      this.mediaSource = null;
    }
    this.mouthValue = 0;
  }

  _connectAudioAnalysis(audio) {
    this.audioContext = this.audioContext || new (window.AudioContext || window.webkitAudioContext)();
    this.analyser = this.audioContext.createAnalyser();
    this.analyser.fftSize = 1024;
    this.mediaSource = this.audioContext.createMediaElementSource(audio);
    this.mediaSource.connect(this.analyser);
    this.analyser.connect(this.audioContext.destination);
  }

  async playSpeech(url, handlers = {}) {
    this.stopAudio();

    const audio = new Audio();
    audio.src = url;
    audio.preload = "auto";
    audio.playsInline = true;
    this.audio = audio;

    let analysisEnabled = false;
    try {
      this.audioContext = this.audioContext || new (window.AudioContext || window.webkitAudioContext)();
      if (this.audioContext.state === "suspended") {
        await this.audioContext.resume();
      }
      this._connectAudioAnalysis(audio);
      analysisEnabled = true;
    } catch (error) {
      console.warn("Audio analysis disabled; falling back to plain playback.", error);
      this.analyser = null;
      this.mediaSource = null;
    }

    const waveform = analysisEnabled && this.analyser
      ? new Uint8Array(this.analyser.fftSize)
      : null;

    const updateMouth = () => {
      if (!this.audio || !this.analyser || !analysisEnabled || !waveform) {
        return;
      }

      this.analyser.getByteTimeDomainData(waveform);
      let total = 0;
      for (const sample of waveform) {
        const normalized = (sample - 128) / 128;
        total += normalized * normalized;
      }

      const rms = Math.sqrt(total / waveform.length);
      const amplified = Math.min(1, Math.max(0, rms * 5.5));
      this.mouthValue = this.mouthValue * 0.32 + amplified * 0.68;

      if (!audio.paused && !audio.ended) {
        this.audioFrame = requestAnimationFrame(updateMouth);
      } else {
        this.mouthValue = 0;
      }
    };

    let playbackStarted = false;
    const startPromise = new Promise((resolve, reject) => {
      const timeoutId = window.setTimeout(() => {
        cleanup();
        resolve(false);
      }, 2500);

      const cleanup = () => {
        window.clearTimeout(timeoutId);
        audio.removeEventListener("playing", handlePlaying);
        audio.removeEventListener("waiting", handleWaiting);
        audio.removeEventListener("error", handleError);
      };

      const handlePlaying = () => {
        playbackStarted = true;
        cleanup();
        handlers.onPlaying && handlers.onPlaying();
        if (analysisEnabled) {
          updateMouth();
        }
        resolve(true);
      };

      const handleWaiting = () => {
        handlers.onWaiting && handlers.onWaiting();
      };

      const handleError = () => {
        cleanup();
        const mediaError = audio.error;
        reject(new Error(mediaError ? `Media error ${mediaError.code}` : "Audio playback failed"));
      };

      audio.addEventListener("playing", handlePlaying);
      audio.addEventListener("waiting", handleWaiting);
      audio.addEventListener("error", handleError);
    });

    audio.addEventListener("ended", () => {
      this.mouthValue = 0;
      handlers.onEnded && handlers.onEnded();
    });

    const playAttempt = audio.play();
    if (playAttempt && typeof playAttempt.catch === "function") {
      playAttempt.catch((error) => {
        handlers.onError && handlers.onError(error);
      });
    }

    const started = await startPromise;
    if (!started && !playbackStarted) {
      handlers.onPending && handlers.onPending();
    }
    return started;
  }
}

function applyStageBackgroundFromConfig(config) {
  if (!elements.stageBackgroundImage) {
    return;
  }

  const backgrounds = Array.isArray(config && config.stage_backgrounds)
    ? config.stage_backgrounds
    : [];
  const defaultKey = String((config && config.default_stage_background) || "none");
  const selectedBackground = backgrounds.find((item) => item.key === defaultKey)
    || backgrounds.find((item) => item.url)
    || null;

  if (!selectedBackground || !selectedBackground.url) {
    elements.stageBackgroundImage.style.backgroundImage = "";
    elements.stageBackgroundImage.hidden = true;
    return;
  }

  elements.stageBackgroundImage.style.backgroundImage = `url("${selectedBackground.url}")`;
  elements.stageBackgroundImage.hidden = false;
}

function updateVoiceInputControls() {
  const recognitionReady = Boolean(state.asrConfig && state.asrConfig.available);
  const manualRecording = state.manualRecording;
  const hasDraftText = Boolean(elements.messageInput && elements.messageInput.value.trim());
  const actionIsSend = hasDraftText && !manualRecording;

  if (elements.composerActionButton) {
    elements.composerActionButton.disabled = manualRecording
      ? false
      : actionIsSend
        ? state.chatBusy
        : !recognitionReady || state.speaking || state.chatBusy;
    elements.composerActionButton.classList.toggle("is-send", actionIsSend);
    elements.composerActionButton.classList.toggle("is-mic", !actionIsSend);
    elements.composerActionButton.classList.toggle("is-recording", manualRecording);
    elements.composerActionButton.setAttribute("aria-pressed", manualRecording ? "true" : "false");
    elements.composerActionButton.setAttribute(
      "aria-label",
      manualRecording ? "Stop recording" : actionIsSend ? "Send message" : "Voice input",
    );
  }

  if (elements.asrIndicator) {
    const detail = buildAsrDetail();
    const indicatorState = state.manualRecording
      ? "recording"
      : !state.asrConfig
        ? "loading"
        : state.asrConfig.available
          ? "ready"
          : "error";
    elements.asrIndicator.dataset.state = indicatorState;
    elements.asrIndicator.classList.remove("is-loading", "is-ready", "is-error", "is-recording");
    elements.asrIndicator.classList.add(`is-${indicatorState}`);
    elements.asrIndicator.setAttribute("title", detail);
    elements.asrIndicator.setAttribute("aria-label", detail);
  }
  if (elements.asrIndicatorText) {
    elements.asrIndicatorText.textContent = buildAsrDetail();
  }
}

function buildAsrDetail() {
  if (state.manualRecording) {
    return "Recording... tap again to stop and send it for transcription.";
  }
  if (!state.asrConfig) {
    return "Connecting to backend speech recognition…";
  }
  return state.asrConfig.detail || "Tap the microphone button to use voice input.";
}

async function initializeSpeechRecognition() {
  await refreshAsrStatus();
  updateVoiceInputControls();
}

async function refreshAsrStatus() {
  try {
    const response = await fetch("/api/web/asr/status");
    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: "Failed to fetch speech recognition status." }));
      throw new Error(error.detail || "Failed to fetch speech recognition status.");
    }
    state.asrConfig = await response.json();
  } catch (error) {
    state.asrConfig = {
      available: false,
      detail: error.message || "Failed to fetch speech recognition status.",
    };
  }
}

function enqueueVoicePrompt(text, sourceLabel = "Voice") {
  const prompt = String(text || "").trim();
  if (!prompt) {
    return;
  }

  state.voicePromptQueue.push({ text: prompt, sourceLabel });
  void drainVoicePromptQueue();
}

async function drainVoicePromptQueue() {
  if (state.chatBusy || state.speaking || state.manualRecording || !state.voicePromptQueue.length) {
    return;
  }

  const nextPrompt = state.voicePromptQueue.shift();
  if (!nextPrompt) {
    return;
  }

  elements.messageInput.value = nextPrompt.text;
  elements.statusText.textContent = `${nextPrompt.sourceLabel} recognized, preparing to send…`;
  elements.chatForm.requestSubmit();
}

function handleComposerActionClick() {
  const hasDraftText = Boolean(elements.messageInput && elements.messageInput.value.trim());
  if (hasDraftText && !state.manualRecording) {
    if (!state.chatBusy) {
      elements.chatForm.requestSubmit();
    }
    return;
  }

  void handleRecordButtonClick();
}

async function handleRecordButtonClick() {
  if (state.manualRecording) {
    await stopManualRecognition();
    return;
  }
  await startManualRecognition();
}

async function startManualRecognition() {
  if (!state.asrConfig || !state.asrConfig.available) {
    await refreshAsrStatus();
    updateVoiceInputControls();
    elements.statusText.textContent = state.asrConfig?.detail || "Backend speech recognition is not ready yet.";
    return;
  }
  try {
    await ensureMicrophoneCaptureReady();
    state.manualRecordingChunks = [];
    state.manualRecording = true;
    updateVoiceInputControls();
    elements.statusText.textContent = "Recording…";
  } catch (error) {
    state.manualRecording = false;
    state.manualRecordingChunks = [];
    updateVoiceInputControls();
    elements.statusText.textContent = error.message || "Failed to start recording";
  }
}

async function stopManualRecognition() {
  if (!state.manualRecording) {
    return;
  }

  state.manualRecording = false;
  updateVoiceInputControls();
  const wavBlob = buildTrimmedWavBlob(state.manualRecordingChunks, ASR_TARGET_SAMPLE_RATE);
  state.manualRecordingChunks = [];
  stopMicrophoneCapture();

  try {
    if (!wavBlob) {
      elements.statusText.textContent = "No clear speech detected";
      return;
    }
    await transcribeAndQueueWavBlob(wavBlob);
  } catch (error) {
    const message = error.message || "Speech recognition failed";
    elements.statusText.textContent = message;
    addMessage("assistant", message, "System");
  }
}

async function ensureAudioContextReady() {
  if (!state.audioContext) {
    const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextCtor) {
      throw new Error("This browser does not support Web Audio.");
    }
    state.audioContext = new AudioContextCtor();
  }
  if (state.audioContext.state === "suspended") {
    await state.audioContext.resume();
  }
}

async function ensureMicrophoneCaptureReady() {
  if (state.microphoneStream && state.microphoneProcessorNode) {
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("This browser does not support microphone capture.");
  }

  await ensureAudioContextReady();
  if (!state.audioContext.audioWorklet || typeof AudioWorkletNode === "undefined") {
    throw new Error("This browser does not support AudioWorklet.");
  }
  if (!state.microphoneWorkletLoaded) {
    await state.audioContext.audioWorklet.addModule("/static/pcm-recorder-worklet.js");
    state.microphoneWorkletLoaded = true;
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });

  const sourceNode = state.audioContext.createMediaStreamSource(stream);
  const processorNode = new AudioWorkletNode(state.audioContext, "pcm-recorder-processor");
  const muteNode = state.audioContext.createGain();
  muteNode.gain.value = 0;

  processorNode.port.onmessage = handleMicrophoneChunk;
  sourceNode.connect(processorNode);
  processorNode.connect(muteNode);
  muteNode.connect(state.audioContext.destination);

  state.microphoneStream = stream;
  state.microphoneSourceNode = sourceNode;
  state.microphoneProcessorNode = processorNode;
  state.microphoneMuteNode = muteNode;
  state.microphoneChunkResampler = new PcmChunkResampler(
    state.audioContext.sampleRate,
    ASR_TARGET_SAMPLE_RATE,
  );
}

function stopMicrophoneCapture() {
  if (state.microphoneSourceNode) {
    try {
      state.microphoneSourceNode.disconnect();
    } catch (_error) {
      // Ignore disconnect errors on teardown.
    }
  }
  if (state.microphoneProcessorNode) {
    try {
      state.microphoneProcessorNode.port.onmessage = null;
      state.microphoneProcessorNode.disconnect();
    } catch (_error) {
      // Ignore disconnect errors on teardown.
    }
  }
  if (state.microphoneMuteNode) {
    try {
      state.microphoneMuteNode.disconnect();
    } catch (_error) {
      // Ignore disconnect errors on teardown.
    }
  }
  if (state.microphoneStream) {
    state.microphoneStream.getTracks().forEach((track) => track.stop());
  }

  state.microphoneStream = null;
  state.microphoneSourceNode = null;
  state.microphoneProcessorNode = null;
  state.microphoneMuteNode = null;
  state.microphoneChunkResampler = null;
}

function handleMicrophoneChunk(event) {
  const rawChunk = event && event.data ? event.data : null;
  if (!(rawChunk instanceof Float32Array) || !state.microphoneChunkResampler || !state.manualRecording) {
    return;
  }

  const pcmChunk = state.microphoneChunkResampler.push(rawChunk);
  if (!pcmChunk.length) {
    return;
  }

  state.manualRecordingChunks.push(pcmChunk);
}

async function transcribeAndQueueWavBlob(wavBlob) {
  elements.statusText.textContent = "Recognizing speech…";
  const response = await fetch("/api/web/asr", {
    method: "POST",
    headers: {
      "Content-Type": "audio/wav",
    },
    body: wavBlob,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: "Speech recognition failed." }));
    throw new Error(error.detail || "Speech recognition failed.");
  }

  const payload = await response.json();
  const text = String((payload && payload.text) || "").trim();
  if (!text) {
    elements.statusText.textContent = "No clear speech detected";
    return;
  }

  enqueueVoicePrompt(text, "Voice");
}

function buildTrimmedWavBlob(chunks, sampleRate) {
  const pcm = mergeInt16Chunks(chunks);
  if (!pcm || pcm.length / sampleRate < ASR_MIN_RECORDING_SECONDS) {
    return null;
  }

  const trimmed = trimSilence(pcm, sampleRate);
  if (!trimmed || trimmed.length / sampleRate < ASR_MIN_RECORDING_SECONDS) {
    return null;
  }

  return buildWavBlobFromPcm(trimmed, sampleRate);
}

function mergeInt16Chunks(chunks) {
  const validChunks = Array.isArray(chunks)
    ? chunks.filter((chunk) => chunk instanceof Int16Array && chunk.length > 0)
    : [];
  if (!validChunks.length) {
    return null;
  }

  const totalSamples = validChunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const merged = new Int16Array(totalSamples);
  let offset = 0;
  validChunks.forEach((chunk) => {
    merged.set(chunk, offset);
    offset += chunk.length;
  });
  return merged;
}

function trimSilence(pcm, sampleRate) {
  if (!(pcm instanceof Int16Array) || !pcm.length) {
    return null;
  }

  const windowSize = Math.max(1, Math.round(sampleRate * ASR_SILENCE_WINDOW_MS / 1000));
  const padding = Math.max(0, Math.round(sampleRate * ASR_SILENCE_PADDING_MS / 1000));
  const maxAmplitude = pcm.reduce((peak, sample) => Math.max(peak, Math.abs(sample)), 0);
  if (maxAmplitude < 320) {
    return null;
  }

  const threshold = Math.max(220, maxAmplitude * 0.05);
  let start = 0;
  let end = pcm.length;
  let foundStart = false;
  let foundEnd = false;

  for (let index = 0; index < pcm.length; index += windowSize) {
    if (windowRms(pcm, index, Math.min(index + windowSize, pcm.length)) >= threshold) {
      start = Math.max(0, index - padding);
      foundStart = true;
      break;
    }
  }

  for (let index = pcm.length; index > 0; index -= windowSize) {
    const windowStart = Math.max(0, index - windowSize);
    if (windowRms(pcm, windowStart, index) >= threshold) {
      end = Math.min(pcm.length, index + padding);
      foundEnd = true;
      break;
    }
  }

  if (!foundStart || !foundEnd || end <= start) {
    return null;
  }
  return pcm.slice(start, end);
}

function windowRms(pcm, start, end) {
  if (end <= start) {
    return 0;
  }

  let total = 0;
  for (let index = start; index < end; index += 1) {
    total += pcm[index] * pcm[index];
  }
  return Math.sqrt(total / (end - start));
}

function buildWavBlobFromPcm(pcm, sampleRate) {
  const totalSamples = pcm.length;
  const pcmBytes = totalSamples * 2;
  const buffer = new ArrayBuffer(44 + pcmBytes);
  const view = new DataView(buffer);
  const merged = new Int16Array(buffer, 44, totalSamples);
  merged.set(pcm);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + pcmBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, pcmBytes, true);

  return new Blob([buffer], { type: "audio/wav" });
}

function writeAscii(view, offset, text) {
  for (let index = 0; index < text.length; index += 1) {
    view.setUint8(offset + index, text.charCodeAt(index));
  }
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

class PcmChunkResampler {
  constructor(inputSampleRate, outputSampleRate) {
    this.inputSampleRate = Number(inputSampleRate) || outputSampleRate;
    this.outputSampleRate = Number(outputSampleRate) || 16000;
    this.pendingChunk = new Float32Array(0);
  }

  push(floatChunk) {
    if (!(floatChunk instanceof Float32Array) || !floatChunk.length) {
      return new Int16Array(0);
    }

    const mergedChunk = mergeFloat32Chunks(this.pendingChunk, floatChunk);
    if (!mergedChunk.length) {
      return new Int16Array(0);
    }

    if (this.inputSampleRate === this.outputSampleRate) {
      this.pendingChunk = new Float32Array(0);
      return floatChunkToInt16(mergedChunk);
    }

    const ratio = this.inputSampleRate / this.outputSampleRate;
    const outputLength = Math.floor(mergedChunk.length / ratio);
    if (outputLength <= 0) {
      this.pendingChunk = mergedChunk;
      return new Int16Array(0);
    }

    const resampled = new Float32Array(outputLength);
    for (let index = 0; index < outputLength; index += 1) {
      const sourceIndex = index * ratio;
      const leftIndex = Math.floor(sourceIndex);
      const rightIndex = Math.min(leftIndex + 1, mergedChunk.length - 1);
      const offset = sourceIndex - leftIndex;
      resampled[index] = mergedChunk[leftIndex] * (1 - offset) + mergedChunk[rightIndex] * offset;
    }

    const consumedSamples = Math.floor(outputLength * ratio);
    this.pendingChunk = consumedSamples < mergedChunk.length
      ? mergedChunk.slice(consumedSamples)
      : new Float32Array(0);
    return floatChunkToInt16(resampled);
  }
}

function mergeFloat32Chunks(leftChunk, rightChunk) {
  if (!leftChunk.length) {
    return rightChunk;
  }
  if (!rightChunk.length) {
    return leftChunk;
  }

  const output = new Float32Array(leftChunk.length + rightChunk.length);
  output.set(leftChunk, 0);
  output.set(rightChunk, leftChunk.length);
  return output;
}

function floatChunkToInt16(floatChunk) {
  const output = new Int16Array(floatChunk.length);
  for (let index = 0; index < floatChunk.length; index += 1) {
    output[index] = floatToInt16Sample(floatChunk[index]);
  }
  return output;
}

function floatToInt16Sample(value) {
  const sample = clamp(Number(value) || 0, -1, 1);
  if (sample < 0) {
    return Math.round(sample * 32768);
  }
  return Math.round(sample * 32767);
}

function setSpeaking(isSpeaking) {
  state.speaking = Boolean(isSpeaking);
  updateVoiceInputControls();
  if (!state.speaking) {
    void drainVoicePromptQueue();
  }
}

function setBusy(isBusy) {
  state.chatBusy = isBusy;
  elements.resetButton.disabled = isBusy;
  elements.messageInput.disabled = isBusy;
  if (isBusy) {
    elements.statusText.textContent = elements.ttsToggle.checked
      ? "Lekia is thinking and waiting for audio…"
      : "Lekia is thinking…";
  }
  updateVoiceInputControls();
  if (!isBusy) {
    void drainVoicePromptQueue();
  }
}

function scrollMessagesToBottom() {
  elements.messages.scrollTop = elements.messages.scrollHeight;
}

function toggleJourneyPanel(forceExpanded) {
  if (!elements.journeyPanel || !elements.journeyToggleButton) {
    return;
  }

  const shouldExpand = typeof forceExpanded === "boolean"
    ? forceExpanded
    : elements.journeyPanel.classList.contains("is-collapsed");

  elements.journeyPanel.classList.toggle("is-collapsed", !shouldExpand);
  elements.journeyToggleButton.setAttribute("aria-expanded", shouldExpand ? "true" : "false");
  elements.journeyToggleButton.textContent = shouldExpand ? "Collapse" : "Expand";
}

function addMessage(role, text, meta = "") {
  const message = document.createElement("article");
  message.className = `message ${role}`;

  if (meta) {
    const metaNode = document.createElement("div");
    metaNode.className = "message-meta";
    metaNode.textContent = meta;
    message.appendChild(metaNode);
  }

  const content = document.createElement("div");
  content.textContent = text;
  message.appendChild(content);
  elements.messages.appendChild(message);
  scrollMessagesToBottom();
  return message;
}

function addTypingPlaceholder() {
  const placeholder = addMessage("assistant", "Thinking…", "Lekia");
  placeholder.classList.add("typing");
  return placeholder;
}

function updateStageBadge(stage) {
  elements.stageBadge.textContent = formatStage(stage);
}

function formatStage(stage) {
  if (!stage || !STAGE_META[stage]) {
    return "Not started";
  }
  return STAGE_META[stage].title;
}

function formatDuration(ms) {
  if (!ms || Number.isNaN(ms)) {
    return "N/A";
  }
  return `${(ms / 1000).toFixed(ms >= 10000 ? 0 : 1)}s`;
}

function trackStage(stage) {
  if (!stage || !STAGE_ORDER.includes(stage)) {
    return;
  }
  const lastStage = state.stageHistory[state.stageHistory.length - 1];
  if (lastStage !== stage) {
    state.stageHistory.push(stage);
  }
}

function buildSnapshotRow(key, value) {
  const row = document.createElement("div");
  row.className = "journey-snapshot-item";

  const keyNode = document.createElement("span");
  keyNode.className = "journey-snapshot-key";
  keyNode.textContent = key;

  const valueNode = document.createElement("span");
  valueNode.className = "journey-snapshot-value";
  valueNode.textContent = value;

  row.appendChild(keyNode);
  row.appendChild(valueNode);
  return row;
}

function buildChip(text, tone = "") {
  const chip = document.createElement("span");
  chip.className = `journey-chip ${tone}`.trim();
  chip.textContent = text;
  return chip;
}

function renderJourney(payload = {}) {
  const currentStage = payload.stage || "";
  const currentIndex = STAGE_ORDER.indexOf(currentStage);
  const visited = new Set(state.stageHistory);

  elements.stageRail.innerHTML = "";
  for (const stage of STAGE_ORDER) {
    const node = document.createElement("article");
    const stageIndex = STAGE_ORDER.indexOf(stage);
    const stateClass = currentStage === stage
      ? "current"
      : visited.has(stage) || (currentIndex >= 0 && stageIndex < currentIndex)
        ? "past"
        : "future";
    node.className = `stage-node ${stateClass}`;

    const label = document.createElement("div");
    label.className = "stage-node-label";
    label.textContent = "Step 0" + (stageIndex + 1);

    const title = document.createElement("div");
    title.className = "stage-node-title";
    title.textContent = STAGE_META[stage].title;

    const note = document.createElement("div");
    note.className = "stage-node-note";
    if (payload.transition_offer_target && currentStage === stage) {
      note.textContent = `Offer to switch -> ${formatStage(payload.transition_offer_target)}`;
    } else if (payload.homework_route_choice && stage === "homework" && currentStage === "homework") {
      note.textContent = `Route: ${payload.homework_route_choice}`;
    } else {
      note.textContent = STAGE_META[stage].note;
    }

    node.appendChild(label);
    node.appendChild(title);
    node.appendChild(note);
    elements.stageRail.appendChild(node);
  }

  elements.journeyPulse.textContent = payload.transition_offer_target
    ? `Awaiting confirmation -> ${formatStage(payload.transition_offer_target)}`
    : currentStage
      ? `Current stage: ${formatStage(currentStage)}`
      : "Waiting for the first turn";

  elements.journeySnapshot.innerHTML = "";
  elements.journeySnapshot.appendChild(buildSnapshotRow("Current stage", formatStage(currentStage)));
  elements.journeySnapshot.appendChild(
    buildSnapshotRow("Rule hint", formatStage(payload.rule_stage_hint)),
  );
  elements.journeySnapshot.appendChild(
    buildSnapshotRow(
      "Next candidate",
      payload.transition_offer_target
        ? formatStage(payload.transition_offer_target)
        : payload.homework_route_choice || "N/A",
    ),
  );
  elements.journeySnapshot.appendChild(
    buildSnapshotRow("Turn duration", formatDuration(state.lastResponseMs)),
  );

  elements.journeyReason.innerHTML = "";

  const mainReason = document.createElement("p");
  mainReason.className = "journey-reason-main";
  mainReason.textContent = payload.stage_decision_reason || "There is not enough stage decision information yet.";
  elements.journeyReason.appendChild(mainReason);

  const chipRow = document.createElement("div");
  chipRow.className = "journey-chip-row";

  if (payload.use_tool) {
    chipRow.appendChild(buildChip("Homework tool used this turn", "success"));
  }
  if (Array.isArray(payload.tools_used) && payload.tools_used.length) {
    for (const toolName of payload.tools_used) {
      chipRow.appendChild(buildChip(`Tool: ${toolName}`, "success"));
    }
  }
  if (Array.isArray(payload.stage_decision_blockers) && payload.stage_decision_blockers.length) {
    for (const blocker of payload.stage_decision_blockers) {
      chipRow.appendChild(buildChip(`Blocker: ${blocker}`));
    }
  } else {
    chipRow.appendChild(buildChip("No explicit blocker", "success"));
  }

  elements.journeyReason.appendChild(chipRow);

  if (payload.homework_gate_reason) {
    const subtle = document.createElement("p");
    subtle.className = "journey-reason-subtle";
    subtle.textContent = `Homework gate: ${payload.homework_gate_reason}`;
    elements.journeyReason.appendChild(subtle);
  }
}

async function fetchModelConfig() {
  const response = await fetch("/api/model-config");
  if (!response.ok) {
    throw new Error("Failed to load model configuration.");
  }
  return response.json();
}

async function ensureSession() {
  ensureUserId();
  if (state.sessionId) {
    return state.sessionId;
  }

  const response = await fetch("/api/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: state.userId }),
  });
  const data = await response.json();
  state.sessionId = data.session_id;
  localStorage.setItem("lekia_session_id", state.sessionId);
  return state.sessionId;
}

function createUserId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  return `user_${Date.now()}_${Math.random().toString(16).slice(2)}`;
}

function ensureUserId() {
  if (state.userId) {
    return state.userId;
  }
  state.userId = createUserId();
  localStorage.setItem("lekia_user_id", state.userId);
  return state.userId;
}

async function sendMessage(message) {
  await ensureSession();

  const payload = {
    message,
    session_id: state.sessionId,
    user_id: state.userId,
    voice: null,
    enable_tts: elements.ttsToggle.checked,
  };

  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: "Request failed." }));
    throw new Error(error.detail || "Request failed.");
  }

  return response.json();
}

async function handleSubmit(event) {
  event.preventDefault();
  const rawMessage = elements.messageInput.value.trim();
  if (!rawMessage) {
    return;
  }

  addMessage("user", rawMessage, "You");
  elements.messageInput.value = "";
  updateVoiceInputControls();
  const typingPlaceholder = addTypingPlaceholder();
  setBusy(true);
  const requestStartedAt = performance.now();

  let data;
  try {
    data = await sendMessage(rawMessage);
  } catch (error) {
    typingPlaceholder.remove();
    addMessage("assistant", error.message || "A system error occurred. Please try again later.", "System");
    elements.statusText.textContent = "Request failed";
    setBusy(false);
    updateVoiceInputControls();
    elements.messageInput.focus();
    return;
  }

  state.lastResponseMs = performance.now() - requestStartedAt;
  state.sessionId = data.session_id;
  localStorage.setItem("lekia_session_id", state.sessionId);
  trackStage(data.stage);
  updateStageBadge(data.stage);
  renderJourney(data);

  typingPlaceholder.classList.remove("typing");
  typingPlaceholder.querySelector("div:last-child").textContent = data.reply || "No reply was generated.";
  typingPlaceholder.querySelector(".message-meta").textContent = "Lekia";

  if (data.affect && state.live2d?.model) {
    state.live2d.triggerExpression(data.affect);
  }

  if (data.tts && data.tts.url && state.live2d) {
    elements.statusText.textContent = "Reply received, preparing audio…";
    try {
      const started = await state.live2d.playSpeech(data.tts.url, {
        onWaiting: () => {
          elements.statusText.textContent = "Buffering audio…";
        },
        onPlaying: () => {
          setSpeaking(true);
          elements.statusText.textContent = "Playing audio…";
        },
        onEnded: () => {
          setSpeaking(false);
          if (!elements.statusText.textContent.startsWith("Audio playback failed")) {
            elements.statusText.textContent = "Ready";
          }
        },
        onPending: () => {
          setSpeaking(false);
          if (!elements.statusText.textContent.startsWith("Audio playback failed")) {
            elements.statusText.textContent = "Ready";
          }
        },
        onError: (error) => {
          setSpeaking(false);
          elements.statusText.textContent = `Audio playback failed: ${error.message || error}`;
        },
      });
      if (!started && !elements.statusText.textContent.startsWith("Audio playback failed")) {
        setSpeaking(false);
        elements.statusText.textContent = "Ready";
      }
    } catch (error) {
      setSpeaking(false);
      elements.statusText.textContent = `Audio playback failed: ${error.message || error}`;
    }
  }

  if (data.tts_error) {
    elements.statusText.textContent = `Speech synthesis failed: ${data.tts_error}`;
  } else if (!data.tts && !elements.statusText.textContent.startsWith("Audio playback failed")) {
    elements.statusText.textContent = "Ready";
  }

  setBusy(false);
  updateVoiceInputControls();
  elements.messageInput.focus();
}

async function handleReset() {
  setBusy(true);
  try {
    setSpeaking(false);
    if (state.live2d) {
      state.live2d.stopAudio();
      state.live2d.clearExpression();
    }

    const response = await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId || null,
        user_id: state.userId,
      }),
    });
    const data = await response.json();
    state.sessionId = data.session_id;
    localStorage.setItem("lekia_session_id", state.sessionId);
    state.stageHistory = [];
    state.lastResponseMs = null;
    elements.messages.innerHTML = "";
    updateStageBadge("Not started");
    elements.statusText.textContent = "New chat created";
    renderJourney({});
    addMessage("assistant", "A new chat is ready. You can start from your current state.", "Lekia");
  } finally {
    setBusy(false);
    updateVoiceInputControls();
  }
}

async function loadAvatar() {
  for (const url of [
    "/static/vendor/pixi.min.js",
    "/live2d-core/live2dcubismcore.min.js",
    "/static/vendor/cubism4.min.js",
  ]) {
    await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.onload = resolve;
      script.onerror = () => reject(new Error("Cannot load " + url));
      script.src = url;
      document.head.appendChild(script);
    });
  }
  document.body.classList.remove("text-mode");
  await state.live2d.load(state.modelConfig.model_url, state.modelConfig.expression_assets || {});
}

async function initialize() {
  ensureUserId();
  // The controller supports plain audio playback even without an avatar.
  state.live2d = new Live2DStageController(document.getElementById("live2dCanvas"));
  renderJourney({});
  addMessage("assistant", "Hi, I’m Lekia. What’s on your mind?", "Lekia");
  try {
    state.modelConfig = await fetchModelConfig();
    await initializeSpeechRecognition();
    applyStageBackgroundFromConfig(state.modelConfig);
    elements.modelTitle.textContent = state.modelConfig.model_name;
    if (state.modelConfig.model_url) {
      await loadAvatar();
    }
  } catch (error) {
    document.body.classList.add("text-mode");
    console.warn("Optional features unavailable. Continuing in text mode.", error);
  }
}

elements.chatForm.addEventListener("submit", handleSubmit);
elements.resetButton.addEventListener("click", handleReset);
elements.zoomInButton.addEventListener("click", () => state.live2d && state.live2d.zoomBy(0.08));
elements.zoomOutButton.addEventListener("click", () => state.live2d && state.live2d.zoomBy(-0.08));
elements.zoomResetButton.addEventListener("click", () => state.live2d && state.live2d.resetView());
elements.ttsToggle.addEventListener("change", () => {
  if (!elements.ttsToggle.checked && state.live2d) {
    state.live2d.stopAudio();
    setSpeaking(false);
  }
  updateVoiceInputControls();
});
if (elements.composerActionButton) {
  elements.composerActionButton.addEventListener("click", handleComposerActionClick);
}
if (elements.journeyToggleButton) {
  elements.journeyToggleButton.addEventListener("click", () => toggleJourneyPanel());
}
elements.messageInput.addEventListener("input", updateVoiceInputControls);
elements.messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    elements.chatForm.requestSubmit();
  }
});
window.addEventListener("beforeunload", stopMicrophoneCapture);

initialize();
