/* ── SynchronizedCaptureTest.jsx ── temporary dev panel for synchronized multimodal capture ── */

function SynchronizedCaptureTest(props) {
  const { useState, useRef, useEffect, useCallback, useMemo } = React;
  const PROMPTED_ASR_UI_VERSION = "frontend-ui-final-demo-20260429-01";

  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const videoChunksRef = useRef([]);
  const audioChunksRef = useRef([]);

  const audioContextRef = useRef(null);
  const sourceRef = useRef(null);
  const processorRef = useRef(null);
  const muteGainRef = useRef(null);

  const timerRef = useRef(null);
  const autoStopTimerRef = useRef(null);
  const transitionLockRef = useRef(false);
  const captureActiveRef = useRef(false);
  const startedAtMsRef = useRef(0);
  const stoppedAtMsRef = useRef(0);
  const lastSampleRateRef = useRef(16000);
  const evalAttemptCounterRef = useRef(1);
  const importEvaluationJsonInputRef = useRef(null);
  const captureAudioSettingsRef = useRef(null);
  const captureAudioConstraintsRef = useRef(null);

  const [isCapturing, setIsCapturing] = useState(false);
  const [isTransitioning, setIsTransitioning] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isRecordedVideoUploading, setIsRecordedVideoUploading] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  const [wavBlob, setWavBlob] = useState(null);
  const [webmBlob, setWebmBlob] = useState(null);
  const [recordedVideoFile, setRecordedVideoFile] = useState(null);
  const [localDiag, setLocalDiag] = useState(null);

  const [uploadResult, setUploadResult] = useState(null);
  const [uploadError, setUploadError] = useState(null);
  const [expectedPhrase, setExpectedPhrase] = useState(props.phrase || "");

  useEffect(() => {
    if (props.phrase !== undefined) {
      setExpectedPhrase(props.phrase);
    }
  }, [props.phrase]);
  const [enablePretrainedAsr, setEnablePretrainedAsr] = useState(false);
  const [lastEvaluation, setLastEvaluation] = useState(null);
  const [evaluationLog, setEvaluationLog] = useState([]);
  const [showAdvancedFusion, setShowAdvancedFusion] = useState(false);
  const [alpha, setAlpha] = useState("0.5");
  const [tauA, setTauA] = useState("1.0");
  const [tauV, setTauV] = useState("1.0");
  const [betaA, setBetaA] = useState("0.0");
  const [betaV, setBetaV] = useState("0.0");
  const [lastUsedFusionParams, setLastUsedFusionParams] = useState(null);
  const [isAlphaSweepRunning, setIsAlphaSweepRunning] = useState(false);
  const [alphaSweepProgressText, setAlphaSweepProgressText] = useState("");
  const [alphaSweepSummary, setAlphaSweepSummary] = useState(null);
  const [autoStopAtThreeSeconds, setAutoStopAtThreeSeconds] = useState(false);
  const [customAlphaListInput, setCustomAlphaListInput] = useState("0,0.05,0.1,0.15,0.2,0.25,0.3");
  const [alphaSweepInputWarning, setAlphaSweepInputWarning] = useState("");
  const [importStatus, setImportStatus] = useState(null);
  const [audioCaptureMode, setAudioCaptureMode] = useState("browser_default");

  const FUSION_PRESETS = {
    balanced: {
      key: "balanced",
      label: "Balanced/default",
      alpha: "0.5",
      tau_a: "1.0",
      tau_v: "1.0",
      beta_a: "0.0",
      beta_v: "0.0",
    },
    video_heavy: {
      key: "video_heavy",
      label: "Recommended / Video-heavy (alpha=0.2)",
      alpha: "0.2",
      tau_a: "1.0",
      tau_v: "1.0",
      beta_a: "0.0",
      beta_v: "0.0",
    },
    audio_heavy: {
      key: "audio_heavy",
      label: "Audio-heavy",
      alpha: "0.8",
      tau_a: "1.0",
      tau_v: "1.0",
      beta_a: "0.0",
      beta_v: "0.0",
    },
  };
  const DEFAULT_ALPHA_SWEEP_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5];
  const FINE_LOW_ALPHA_SWEEP_VALUES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35];
  const AUDIO_LOW_ENERGY_THRESHOLD = 0.001;
  const AUDIO_NEAR_CLIPPING_THRESHOLD = 0.98;
  const AUDIO_QUIET_RMS_THRESHOLD = 0.03;
  const AUDIO_LOW_PEAK_THRESHOLD = 0.1;
  const AUDIO_HIGH_LOW_ENERGY_PERCENT_THRESHOLD = 0.50;
  const AUDIO_NEAR_CLIPPING_PERCENT_THRESHOLD = 0.01;
  const AUDIO_ACTIVITY_BIN_COUNT = 10;
  const AUDIO_ACTIVITY_ACTIVE_BIN_RMS_THRESHOLD = 0.01;
  const AUDIO_ACTIVITY_BIN_HIGH_LOW_ENERGY_PERCENT_THRESHOLD = 0.70;
  const AUDIO_ACTIVITY_MOST_BINS_RATIO = 0.70;

  function clearTimer() {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }

  function clearAutoStopTimer() {
    if (autoStopTimerRef.current) {
      clearTimeout(autoStopTimerRef.current);
      autoStopTimerRef.current = null;
    }
  }

  function parseOrDefault(value, fallback) {
    var parsed = Number(value);
    if (!isFinite(parsed)) return fallback;
    return parsed;
  }

  function formatAlphaValueForDisplay(value) {
    if (typeof value !== "number" || !isFinite(value)) return String(value);
    var fixed = value.toFixed(4);
    return fixed.replace(/0+$/, "").replace(/\.$/, "");
  }

  function formatAlphaListForDisplay(values) {
    if (!Array.isArray(values) || values.length === 0) return "n/a";
    return values.map(formatAlphaValueForDisplay).join(", ");
  }

  function getAudioCaptureModeLabel(mode) {
    if (mode === "raw_mic_no_processing") return "Raw mic / no processing";
    return "Browser default";
  }

  function buildRequestedAudioConstraints(mode) {
    if (mode === "raw_mic_no_processing") {
      return {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1,
      };
    }
    return true;
  }

  function maskDeviceId(deviceIdValue) {
    if (deviceIdValue == null) return null;
    var text = String(deviceIdValue);
    if (!text) return null;
    if (text.length <= 6) return "***";
    return "***" + text.slice(-6);
  }

  function toNullableBoolean(value) {
    if (value === true || value === false) return value;
    return null;
  }

  function toNullableNumber(value) {
    if (typeof value === "number" && isFinite(value)) return value;
    return null;
  }

  function readAudioTrackDiagnostics(stream, requestedMode, effectiveMode, requestedAudioConstraints, fallbackReason) {
    var audioTrack = null;
    if (stream && typeof stream.getAudioTracks === "function") {
      var tracks = stream.getAudioTracks();
      if (tracks && tracks.length > 0) {
        audioTrack = tracks[0];
      }
    }

    var settings = null;
    if (audioTrack && typeof audioTrack.getSettings === "function") {
      try {
        settings = audioTrack.getSettings();
      } catch (_settingsErr) {
        settings = null;
      }
    }

    return {
      audio_capture_mode_requested: requestedMode,
      audio_capture_mode_effective: effectiveMode,
      audio_capture_fallback_reason: fallbackReason || null,
      audio_constraints_requested: requestedAudioConstraints,
      audio_track_echo_cancellation: settings ? toNullableBoolean(settings.echoCancellation) : null,
      audio_track_noise_suppression: settings ? toNullableBoolean(settings.noiseSuppression) : null,
      audio_track_auto_gain_control: settings ? toNullableBoolean(settings.autoGainControl) : null,
      audio_track_sample_rate: settings ? toNullableNumber(settings.sampleRate) : null,
      audio_track_channel_count: settings ? toNullableNumber(settings.channelCount) : null,
      audio_track_device_id_masked: settings ? maskDeviceId(settings.deviceId) : null,
    };
  }

  function classifyAudioQualityStatus(audioQuality) {
    if (!audioQuality || !audioQuality.num_samples) return "No audio";
    if (
      typeof audioQuality.near_clipping_percent === "number" &&
      audioQuality.near_clipping_percent > AUDIO_NEAR_CLIPPING_PERCENT_THRESHOLD
    ) {
      return "Clipping risk";
    }
    if (
      typeof audioQuality.low_energy_percent === "number" &&
      audioQuality.low_energy_percent > AUDIO_HIGH_LOW_ENERGY_PERCENT_THRESHOLD
    ) {
      return "Too much silence";
    }
    if (
      (typeof audioQuality.rms === "number" && audioQuality.rms < AUDIO_QUIET_RMS_THRESHOLD) ||
      (typeof audioQuality.peak_abs === "number" && audioQuality.peak_abs < AUDIO_LOW_PEAK_THRESHOLD)
    ) {
      return "Quiet";
    }
    return "Good";
  }

  function buildAudioQualityWarningMessages(audioQuality) {
    var warnings = [];
    if (!audioQuality || !audioQuality.num_samples) {
      warnings.push("No audio samples were captured for browser-audio quality diagnostics.");
      return warnings;
    }
    if (audioQuality.rms < AUDIO_QUIET_RMS_THRESHOLD) {
      warnings.push("Audio is very quiet compared with the TORGO baseline; move closer or increase mic gain.");
    }
    if (audioQuality.low_energy_percent > AUDIO_HIGH_LOW_ENERGY_PERCENT_THRESHOLD) {
      warnings.push("Audio contains too much silence/low-energy content; start speaking immediately and keep speech active through the 3s window.");
    }
    if (audioQuality.peak_abs < AUDIO_LOW_PEAK_THRESHOLD) {
      warnings.push("Audio peak is low; microphone input may be too quiet.");
    }
    if (audioQuality.near_clipping_percent > AUDIO_NEAR_CLIPPING_PERCENT_THRESHOLD) {
      warnings.push("Audio may be clipping; reduce mic gain or speak slightly softer.");
    }
    return warnings;
  }

  function computeAudioQualityDiagnostics(floatSamples, sampleRate) {
    var sampleCount = floatSamples && typeof floatSamples.length === "number"
      ? floatSamples.length
      : 0;
    var sampleRateHz = (typeof sampleRate === "number" && isFinite(sampleRate) && sampleRate > 0)
      ? sampleRate
      : null;

    if (!sampleCount) {
      var emptyQuality = {
        duration_seconds: 0,
        sample_rate_hz: sampleRateHz,
        num_samples: 0,
        min: null,
        max: null,
        mean: null,
        rms: null,
        peak_abs: null,
        low_energy_threshold: AUDIO_LOW_ENERGY_THRESHOLD,
        low_energy_percent: null,
        near_clipping_threshold: AUDIO_NEAR_CLIPPING_THRESHOLD,
        near_clipping_percent: null,
      };
      emptyQuality.status = classifyAudioQualityStatus(emptyQuality);
      emptyQuality.warning_messages = buildAudioQualityWarningMessages(emptyQuality);
      return emptyQuality;
    }

    var minValue = Infinity;
    var maxValue = -Infinity;
    var sum = 0.0;
    var sumSquares = 0.0;
    var peakAbs = 0.0;
    var lowEnergyCount = 0;
    var nearClippingCount = 0;

    for (var idx = 0; idx < sampleCount; idx++) {
      var raw = Number(floatSamples[idx]);
      if (!isFinite(raw)) raw = 0.0;
      var normalized = Math.max(-1, Math.min(1, raw));
      if (normalized < minValue) minValue = normalized;
      if (normalized > maxValue) maxValue = normalized;
      sum += normalized;
      sumSquares += normalized * normalized;

      var absValue = Math.abs(normalized);
      if (absValue > peakAbs) peakAbs = absValue;
      if (absValue <= AUDIO_LOW_ENERGY_THRESHOLD) lowEnergyCount += 1;
      if (absValue >= AUDIO_NEAR_CLIPPING_THRESHOLD) nearClippingCount += 1;
    }

    var mean = sum / sampleCount;
    var rms = Math.sqrt(sumSquares / sampleCount);
    var quality = {
      duration_seconds: sampleRateHz ? (sampleCount / sampleRateHz) : null,
      sample_rate_hz: sampleRateHz,
      num_samples: sampleCount,
      min: minValue,
      max: maxValue,
      mean: mean,
      rms: rms,
      peak_abs: peakAbs,
      low_energy_threshold: AUDIO_LOW_ENERGY_THRESHOLD,
      low_energy_percent: lowEnergyCount / sampleCount,
      near_clipping_threshold: AUDIO_NEAR_CLIPPING_THRESHOLD,
      near_clipping_percent: nearClippingCount / sampleCount,
    };
    quality.status = classifyAudioQualityStatus(quality);
    quality.warning_messages = buildAudioQualityWarningMessages(quality);
    return quality;
  }

  function computeAudioActivityTimeline(floatSamples, modeContext) {
    var sampleCount = floatSamples && typeof floatSamples.length === "number"
      ? floatSamples.length
      : 0;
    var bins = [];
    var activeIndices = [];
    var rmsValues = [];
    var highLowEnergyBinCount = 0;
    var startSample = 0;

    for (var binIdx = 0; binIdx < AUDIO_ACTIVITY_BIN_COUNT; binIdx++) {
      var plannedEnd = Math.round(((binIdx + 1) * sampleCount) / AUDIO_ACTIVITY_BIN_COUNT);
      var endSample = Math.max(startSample, Math.min(sampleCount, plannedEnd));
      if (binIdx === AUDIO_ACTIVITY_BIN_COUNT - 1) {
        endSample = sampleCount;
      }
      var binSampleCount = endSample - startSample;
      var sumSquares = 0.0;
      var peakAbs = 0.0;
      var lowEnergyCount = 0;
      var binRms = null;
      var binLowEnergyPercent = null;

      if (binSampleCount > 0) {
        for (var i = startSample; i < endSample; i++) {
          var raw = Number(floatSamples[i]);
          if (!isFinite(raw)) raw = 0.0;
          var normalized = Math.max(-1, Math.min(1, raw));
          var absValue = Math.abs(normalized);
          sumSquares += normalized * normalized;
          if (absValue > peakAbs) peakAbs = absValue;
          if (absValue <= AUDIO_LOW_ENERGY_THRESHOLD) lowEnergyCount += 1;
        }
        binRms = Math.sqrt(sumSquares / binSampleCount);
        binLowEnergyPercent = lowEnergyCount / binSampleCount;
      }

      var isActive = binRms != null && binRms >= AUDIO_ACTIVITY_ACTIVE_BIN_RMS_THRESHOLD;
      if (isActive) activeIndices.push(binIdx + 1);
      if (binRms != null) rmsValues.push(binRms);
      if (
        binLowEnergyPercent != null &&
        binLowEnergyPercent >= AUDIO_ACTIVITY_BIN_HIGH_LOW_ENERGY_PERCENT_THRESHOLD
      ) {
        highLowEnergyBinCount += 1;
      }

      bins.push({
        bin_index: binIdx + 1,
        start_sample: startSample,
        end_sample: endSample,
        num_samples: binSampleCount,
        rms: binRms,
        peak_abs: peakAbs,
        low_energy_percent: binLowEnergyPercent,
      });
      startSample = endSample;
    }

    var activeBinCount = activeIndices.length;
    var maxBinRms = rmsValues.length ? Math.max.apply(null, rmsValues) : null;
    var minBinRms = rmsValues.length ? Math.min.apply(null, rmsValues) : null;
    var firstActiveBin = activeIndices.length ? activeIndices[0] : null;
    var lastActiveBin = activeIndices.length ? activeIndices[activeIndices.length - 1] : null;
    var highLowEnergyMostThreshold = Math.max(
      1,
      Math.ceil(AUDIO_ACTIVITY_BIN_COUNT * AUDIO_ACTIVITY_MOST_BINS_RATIO)
    );
    var majorityHighLowEnergy = highLowEnergyBinCount >= highLowEnergyMostThreshold;

    var effectiveMode = modeContext && modeContext.audio_capture_mode_effective != null
      ? String(modeContext.audio_capture_mode_effective)
      : null;
    var requestedMode = modeContext && modeContext.audio_capture_mode_requested != null
      ? String(modeContext.audio_capture_mode_requested)
      : null;

    var warnings = [];
    if (sampleCount > 0 && activeBinCount === 0) {
      warnings.push("No activity bin reached the speech-energy threshold; microphone signal may be too weak, suppressed, or incorrectly captured.");
    }
    if (sampleCount > 0 && activeBinCount > 0 && activeBinCount <= 3) {
      warnings.push("Speech energy appears concentrated in only a small part of the capture window.");
    }
    if (sampleCount > 0 && majorityHighLowEnergy) {
      if (effectiveMode === "raw_mic_no_processing") {
        warnings.push("Raw mic mode did not guarantee stronger signal. Compare against Browser default for this device.");
      } else if (effectiveMode === "browser_default" || requestedMode === "browser_default") {
        warnings.push("Browser audio processing may be gating or suppressing speech; try Raw mic / no processing mode.");
      } else {
        warnings.push("Browser audio processing may be gating or suppressing speech; compare Browser default and Raw mic modes for this device.");
      }
    }

    return {
      bin_count: AUDIO_ACTIVITY_BIN_COUNT,
      low_energy_threshold: AUDIO_LOW_ENERGY_THRESHOLD,
      active_rms_threshold: AUDIO_ACTIVITY_ACTIVE_BIN_RMS_THRESHOLD,
      high_low_energy_bin_threshold: AUDIO_ACTIVITY_BIN_HIGH_LOW_ENERGY_PERCENT_THRESHOLD,
      bins: bins,
      active_bin_count: activeBinCount,
      max_bin_rms: maxBinRms,
      min_bin_rms: minBinRms,
      first_active_bin: firstActiveBin,
      last_active_bin: lastActiveBin,
      high_low_energy_bin_count: highLowEnergyBinCount,
      high_low_energy_bin_threshold_count: highLowEnergyMostThreshold,
      audio_capture_mode_effective: effectiveMode,
      audio_capture_mode_requested: requestedMode,
      warning_messages: warnings,
    };
  }

  function getAudioQualityBadgeClassName(status) {
    if (status === "Good") {
      return "bg-emerald-50 border border-emerald-200 text-emerald-700";
    }
    if (status === "Clipping risk") {
      return "bg-rose-50 border border-rose-200 text-rose-700";
    }
    if (status === "Too much silence") {
      return "bg-amber-50 border border-amber-200 text-amber-800";
    }
    if (status === "Quiet") {
      return "bg-sky-50 border border-sky-200 text-sky-700";
    }
    return "bg-slate-100 border border-slate-200 text-slate-600";
  }

  function buildAudioQualityGuidance(status) {
    if (status === "Good") return "Audio level looks usable for practice scoring.";
    if (status === "Quiet") return "Audio is quiet - move closer to the microphone.";
    if (status === "Too much silence") return "Too much silence detected - start speaking as soon as recording begins.";
    if (status === "Clipping risk") return "Clipping risk detected - reduce microphone gain or speak slightly softer.";
    return "Record an attempt to see audio quality guidance.";
  }

  function parseCustomAlphaListInput(inputText) {
    var raw = String(inputText || "").trim();
    var errors = [];
    var warnings = [];
    var values = [];
    var seen = {};

    if (!raw) {
      errors.push("Custom alpha list is empty.");
      return { values: values, errors: errors, warnings: warnings };
    }

    raw.split(",").forEach(function (piece, idx) {
      var token = String(piece || "").trim();
      if (!token) {
        warnings.push("Ignored empty token at position " + String(idx + 1) + ".");
        return;
      }

      var parsed = Number(token);
      if (!isFinite(parsed)) {
        errors.push("Value '" + token + "' is not numeric.");
        return;
      }

      if (parsed < 0 || parsed > 1) {
        errors.push("Value '" + token + "' must be between 0 and 1.");
        return;
      }

      var key = parsed.toFixed(6);
      if (seen[key]) {
        warnings.push("Removed duplicate alpha '" + formatAlphaValueForDisplay(parsed) + "'.");
        return;
      }

      seen[key] = true;
      values.push(parsed);
    });

    if (!values.length) {
      errors.push("No valid alpha values remain after parsing.");
    }

    return { values: values, errors: errors, warnings: warnings };
  }

  function buildFusionParams(alphaValue, tauAValue, tauVValue, betaAValue, betaVValue) {
    return {
      alpha: parseOrDefault(alphaValue, 0.5),
      tau_a: parseOrDefault(tauAValue, 1.0),
      tau_v: parseOrDefault(tauVValue, 1.0),
      beta_a: parseOrDefault(betaAValue, 0.0),
      beta_v: parseOrDefault(betaVValue, 0.0),
    };
  }

  function sanitizeFusionParams(rawParams, fallbackParams) {
    var fallback = fallbackParams || buildFusionParams(0.5, 1.0, 1.0, 0.0, 0.0);
    return buildFusionParams(
      rawParams && rawParams.alpha != null ? rawParams.alpha : fallback.alpha,
      rawParams && rawParams.tau_a != null ? rawParams.tau_a : fallback.tau_a,
      rawParams && rawParams.tau_v != null ? rawParams.tau_v : fallback.tau_v,
      rawParams && rawParams.beta_a != null ? rawParams.beta_a : fallback.beta_a,
      rawParams && rawParams.beta_v != null ? rawParams.beta_v : fallback.beta_v
    );
  }

  function buildFusionParamsForRequest() {
    return buildFusionParams(alpha, tauA, tauV, betaA, betaV);
  }

  function normalizeEvalText(text) {
    return String(text || "")
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function normalizePromptedScoreText(text) {
    return String(text || "")
      .toLowerCase()
      .replace(/\bk\s*9\b/g, "k nine")
      .replace(/[^a-z0-9\s]/g, " ")
      .replace(/\bk\s*9\b/g, "k nine")
      .replace(/\s+/g, " ")
      .trim();
  }

  function levenshteinDistance(sequenceA, sequenceB) {
    var aLen = sequenceA.length;
    var bLen = sequenceB.length;
    var dp = new Array(aLen + 1);
    for (var i = 0; i <= aLen; i++) {
      dp[i] = new Array(bLen + 1);
      dp[i][0] = i;
    }
    for (var j = 0; j <= bLen; j++) {
      dp[0][j] = j;
    }

    for (var a = 1; a <= aLen; a++) {
      for (var b = 1; b <= bLen; b++) {
        var cost = sequenceA[a - 1] === sequenceB[b - 1] ? 0 : 1;
        var deletion = dp[a - 1][b] + 1;
        var insertion = dp[a][b - 1] + 1;
        var substitution = dp[a - 1][b - 1] + cost;
        dp[a][b] = Math.min(deletion, insertion, substitution);
      }
    }
    return dp[aLen][bLen];
  }

  function computePromptedSpeechPracticeScoring(expectedRaw, uploadBody) {
    var normalizedExpected = normalizePromptedScoreText(expectedRaw);
    var expectedChars = normalizedExpected.split("");
    var expectedWords = normalizedExpected ? normalizedExpected.split(" ") : [];
    var expectedCharCount = expectedChars.length;
    var expectedWordCount = expectedWords.length;
    var hasExpectedPhrase = normalizedExpected.length > 0;

    function computePromptedBranch(source, label, predictedRaw) {
      var rawTranscript = String(predictedRaw || "");
      var hasTranscript = rawTranscript.trim().length > 0;
      var normalizedPredicted = normalizePromptedScoreText(rawTranscript);
      var predictedChars = normalizedPredicted.split("");
      var predictedWords = normalizedPredicted ? normalizedPredicted.split(" ") : [];
      var charDistance = hasExpectedPhrase && hasTranscript
        ? levenshteinDistance(expectedChars, predictedChars)
        : null;
      var wordDistance = hasExpectedPhrase && hasTranscript
        ? levenshteinDistance(expectedWords, predictedWords)
        : null;
      var cer = charDistance == null
        ? null
        : charDistance / Math.max(1, expectedCharCount);
      var wer = wordDistance == null
        ? null
        : wordDistance / Math.max(1, expectedWordCount);
      return {
        source: source,
        label: label,
        transcript_raw: rawTranscript,
        normalized_transcript: normalizedPredicted,
        char_distance: charDistance,
        word_distance: wordDistance,
        cer: cer,
        wer: wer,
        similarity: typeof cer === "number" && isFinite(cer)
          ? Math.max(0, 1 - cer)
          : null,
        available: hasTranscript,
      };
    }

    var ctcAudio = computePromptedBranch(
      "ctc_audio",
      "CTC audio",
      uploadBody && uploadBody.audio_transcript
    );
    var video = computePromptedBranch(
      "video",
      "Video CTC",
      uploadBody && uploadBody.video_transcript
    );
    var fused = computePromptedBranch(
      "fused",
      "Fused CTC",
      (uploadBody && uploadBody.fused_transcript) ||
      (uploadBody && uploadBody.transcript)
    );
    var pretrainedAsrBasic = computePromptedBranch(
      "pretrained_asr_basic",
      "Pretrained ASR, free decode",
      uploadBody && (
        uploadBody.pretrained_asr_basic_transcript ||
        (
          uploadBody.pretrained_asr_decode_mode === "basic_free"
            ? uploadBody.pretrained_asr_transcript
            : ""
        )
      )
    );
    var pretrainedAsrTarget = computePromptedBranch(
      "pretrained_asr_target",
      "Pretrained ASR, target-aware assisted",
      uploadBody && (
        uploadBody.pretrained_asr_target_transcript ||
        (
          uploadBody.pretrained_asr_decode_mode !== "basic_free"
            ? uploadBody.pretrained_asr_transcript
            : ""
        )
      )
    );

    var unbiasedCandidates = [ctcAudio, video, fused, pretrainedAsrBasic];
    var orderedCandidates = unbiasedCandidates.concat([pretrainedAsrTarget]);
    var bestUnbiased = null;
    if (hasExpectedPhrase) {
      unbiasedCandidates.forEach(function (candidate) {
        if (!candidate.available || typeof candidate.cer !== "number" || !isFinite(candidate.cer)) return;
        if (!bestUnbiased || candidate.cer < bestUnbiased.cer) {
          bestUnbiased = candidate;
        }
      });
    }

    return {
      expected_phrase_raw: String(expectedRaw || ""),
      normalized_expected_phrase: normalizedExpected,
      sources: {
        ctc_audio: ctcAudio,
        video: video,
        fused: fused,
        pretrained_asr_basic: pretrainedAsrBasic,
        pretrained_asr_target: pretrainedAsrTarget,
      },
      unbiased_sources: unbiasedCandidates,
      ordered_sources: orderedCandidates,
      best_unbiased: bestUnbiased,
      best: bestUnbiased,
      assisted_target_match_similarity: pretrainedAsrTarget.similarity,
      target_aware_overmatch_risk: !!(uploadBody && uploadBody.target_aware_overmatch_risk),
      target_aware_overmatch_warning: uploadBody && uploadBody.target_aware_overmatch_warning != null
        ? String(uploadBody.target_aware_overmatch_warning)
        : null,
      pretrained_asr_status: uploadBody && uploadBody.pretrained_asr_status != null
        ? String(uploadBody.pretrained_asr_status)
        : null,
      pretrained_asr_warning: uploadBody && uploadBody.pretrained_asr_warning != null
        ? String(uploadBody.pretrained_asr_warning)
        : null,
    };
  }

  function computeEvaluationMetrics(expectedRaw, uploadBody, usedFusionParams) {
    var normalizedExpected = normalizeEvalText(expectedRaw);
    var expectedChars = normalizedExpected.split("");
    var expectedWords = normalizedExpected ? normalizedExpected.split(" ") : [];
    var expectedCharCount = expectedChars.length;
    var expectedWordCount = expectedWords.length;

    function computeBranchMetrics(predictedRaw) {
      var normalizedPredicted = normalizeEvalText(predictedRaw);
      var predictedChars = normalizedPredicted.split("");
      var predictedWords = normalizedPredicted ? normalizedPredicted.split(" ") : [];
      var charDistance = levenshteinDistance(expectedChars, predictedChars);
      var wordDistance = levenshteinDistance(expectedWords, predictedWords);
      return {
        transcript_raw: String(predictedRaw || ""),
        normalized_transcript: normalizedPredicted,
        char_distance: charDistance,
        word_distance: wordDistance,
        cer: charDistance / Math.max(1, expectedCharCount),
        wer: wordDistance / Math.max(1, expectedWordCount),
      };
    }

    var audioMetrics = computeBranchMetrics(uploadBody && uploadBody.audio_transcript);
    var videoMetrics = computeBranchMetrics(uploadBody && uploadBody.video_transcript);
    var fusedMetrics = computeBranchMetrics(
      (uploadBody && uploadBody.fused_transcript) ||
      (uploadBody && uploadBody.transcript)
    );
    var promptedScoring = computePromptedSpeechPracticeScoring(expectedRaw, uploadBody);

    var videoMeta = uploadBody && uploadBody.video ? uploadBody.video : {};
    var decodedFrameCount = Number(videoMeta.decoded_frame_count || 0);
    var processedFrameCount = Number(videoMeta.processed_frame_count || 0);
    var detectionSuccessCount = Number(videoMeta.detection_success_count || 0);

    var usableLipFrameRatio = decodedFrameCount > 0
      ? processedFrameCount / decodedFrameCount
      : null;
    var detectionSuccessRatio = decodedFrameCount > 0
      ? detectionSuccessCount / decodedFrameCount
      : null;
    var visualEffort = {
      lip_tracking_quality_score: toFiniteNumber(
        (uploadBody && uploadBody.lip_tracking_quality_score != null)
          ? uploadBody.lip_tracking_quality_score
          : videoMeta.lip_tracking_quality_score
      ),
      lip_motion_score: toFiniteNumber(
        (uploadBody && uploadBody.lip_motion_score != null)
          ? uploadBody.lip_motion_score
          : videoMeta.lip_motion_score
      ),
      lip_active_frame_ratio: toFiniteNumber(
        (uploadBody && uploadBody.lip_active_frame_ratio != null)
          ? uploadBody.lip_active_frame_ratio
          : videoMeta.lip_active_frame_ratio
      ),
      visual_effort_score: toFiniteNumber(
        (uploadBody && uploadBody.visual_effort_score != null)
          ? uploadBody.visual_effort_score
          : videoMeta.visual_effort_score
      ),
      visual_effort_label: String(
        (uploadBody && uploadBody.visual_effort_label != null)
          ? uploadBody.visual_effort_label
          : (videoMeta.visual_effort_label || "")
      ),
      visual_effort_warning: String(
        (uploadBody && uploadBody.visual_effort_warning != null)
          ? uploadBody.visual_effort_warning
          : (videoMeta.visual_effort_warning || "")
      ),
    };

    var timing = uploadBody && uploadBody.timing ? uploadBody.timing : {};
    var totalS = typeof timing.total_s === "number" ? timing.total_s : null;
    var warnings = uploadBody && Array.isArray(uploadBody.warnings)
      ? uploadBody.warnings
      : [];

    return {
      expected_phrase_raw: String(expectedRaw || ""),
      predicted_transcript_raw: fusedMetrics.transcript_raw,
      normalized_expected_phrase: normalizedExpected,
      normalized_predicted_transcript: fusedMetrics.normalized_transcript,
      cer: fusedMetrics.cer,
      wer: fusedMetrics.wer,
      char_distance: fusedMetrics.char_distance,
      word_distance: fusedMetrics.word_distance,
      expected_char_count: expectedCharCount,
      expected_word_count: expectedWordCount,
      audio: audioMetrics,
      video: videoMetrics,
      fused: fusedMetrics,
      pretrained_asr: promptedScoring.sources.pretrained_asr_target,
      pretrained_asr_basic: promptedScoring.sources.pretrained_asr_basic,
      pretrained_asr_target: promptedScoring.sources.pretrained_asr_target,
      prompted_scoring: promptedScoring,
      usable_lip_frame_ratio: usableLipFrameRatio,
      detection_success_ratio: detectionSuccessRatio,
      visual_effort: visualEffort,
      total_s: totalS,
      warnings: warnings,
      used_fusion_params: usedFusionParams || null,
    };
  }

  function formatMetricNumber(value, decimals) {
    if (typeof value !== "number" || !isFinite(value)) return "n/a";
    return value.toFixed(decimals);
  }

  function formatPercent(value, decimals) {
    if (typeof value !== "number" || !isFinite(value)) return "n/a";
    return (value * 100).toFixed(decimals) + "%";
  }

  function toFiniteNumber(value) {
    if (value == null) return null;
    if (typeof value === "string" && value.trim() === "") return null;
    var numeric = Number(value);
    if (!isFinite(numeric)) return null;
    return numeric;
  }

  function buildEvaluationRowDedupeKey(row) {
    var timestamp = row && row.timestamp != null ? String(row.timestamp) : "";
    var alphaValue = toFiniteNumber(row && row.alpha);
    var alphaKey = alphaValue == null ? "n/a" : alphaValue.toFixed(6);
    var expectedPhrase = row && row.expected_phrase != null ? String(row.expected_phrase) : "";
    var fusedTranscriptRaw = row && row.fused_transcript != null
      ? row.fused_transcript
      : row && row.transcript != null
        ? row.transcript
        : "";
    var fusedTranscript = String(fusedTranscriptRaw || "");
    return [timestamp, alphaKey, expectedPhrase, fusedTranscript].join("||");
  }

  function looksLikeAggregateExportRows(rows) {
    if (!Array.isArray(rows) || rows.length === 0) return false;
    var hasAggregateShape = rows.some(function (row) {
      if (!row || typeof row !== "object" || Array.isArray(row)) return false;
      return (
        row.count != null &&
        (row.mean_fused_CER != null ||
          row.mean_fused_WER != null ||
          row.min_fused_CER != null ||
          row.max_fused_CER != null)
      );
    });
    var hasRowLevelShape = rows.some(function (row) {
      if (!row || typeof row !== "object" || Array.isArray(row)) return false;
      return (
        row.attempt_number != null ||
        row.status != null ||
        row.fused_transcript != null ||
        row.audio_transcript != null ||
        row.video_transcript != null
      );
    });
    return hasAggregateShape && !hasRowLevelShape;
  }

  function isImportableEvaluationRow(row) {
    if (!row || typeof row !== "object" || Array.isArray(row)) return false;
    var alphaValue = toFiniteNumber(row.alpha);
    if (alphaValue == null) return false;

    var hasStatus = row.status != null;
    var hasTranscriptOrMetrics = (
      row.fused_transcript != null ||
      row.transcript != null ||
      row.audio_transcript != null ||
      row.video_transcript != null ||
      toFiniteNumber(row.fused_cer) != null ||
      toFiniteNumber(row.fused_CER) != null ||
      toFiniteNumber(row.fused_wer) != null ||
      toFiniteNumber(row.fused_WER) != null ||
      toFiniteNumber(row.audio_cer) != null ||
      toFiniteNumber(row.audio_CER) != null ||
      toFiniteNumber(row.video_cer) != null ||
      toFiniteNumber(row.video_CER) != null
    );
    return hasStatus || hasTranscriptOrMetrics;
  }

  function appendEvaluationLogRow(row) {
    setEvaluationLog(function (prev) {
      return prev.concat([row]);
    });
  }

  function buildEvaluationLogRowBase(expectedRaw, fusionParams) {
    return {
      attempt_number: evalAttemptCounterRef.current++,
      timestamp: new Date().toISOString(),
      expected_phrase: String(expectedRaw || ""),
      alpha: fusionParams && fusionParams.alpha != null ? fusionParams.alpha : null,
      tau_a: fusionParams && fusionParams.tau_a != null ? fusionParams.tau_a : null,
      tau_v: fusionParams && fusionParams.tau_v != null ? fusionParams.tau_v : null,
      beta_a: fusionParams && fusionParams.beta_a != null ? fusionParams.beta_a : null,
      beta_v: fusionParams && fusionParams.beta_v != null ? fusionParams.beta_v : null,
    };
  }

  function extractVideoMetaForDiagnostics(uploadBody) {
    if (!uploadBody || typeof uploadBody !== "object") return null;
    if (uploadBody.video && typeof uploadBody.video === "object") {
      return uploadBody.video;
    }
    if (
      uploadBody.detail &&
      uploadBody.detail.details &&
      uploadBody.detail.details.video &&
      typeof uploadBody.detail.details.video === "object"
    ) {
      return uploadBody.detail.details.video;
    }
    return null;
  }

  function buildDiagnosticFieldsForLogRow(uploadBody) {
    var videoMeta = extractVideoMetaForDiagnostics(uploadBody) || {};
    var backendAudio = uploadBody && uploadBody.audio && typeof uploadBody.audio === "object"
      ? uploadBody.audio
      : {};
    var backendAudioQuality = backendAudio && backendAudio.audio_quality
      ? backendAudio.audio_quality
      : null;
    var audioQuality = localDiag && localDiag.audio_quality ? localDiag.audio_quality : backendAudioQuality;
    var audioTrack = localDiag && localDiag.audio_track_settings ? localDiag.audio_track_settings : null;
    var activityTimeline = localDiag && localDiag.audio_activity_timeline ? localDiag.audio_activity_timeline : null;
    var backendAudioDurationMs = backendAudio && backendAudio.duration_seconds != null
      ? Math.round(Number(backendAudio.duration_seconds) * 1000.0)
      : null;
    return {
      capture_duration_ms: localDiag && localDiag.duration_ms != null ? localDiag.duration_ms : null,
      audio_duration_ms: localDiag && localDiag.audio_duration_ms != null ? localDiag.audio_duration_ms : backendAudioDurationMs,
      wav_size_bytes: localDiag && localDiag.wav_size_bytes != null ? localDiag.wav_size_bytes : null,
      webm_size_bytes: localDiag && localDiag.webm_size_bytes != null ? localDiag.webm_size_bytes : (recordedVideoFile ? recordedVideoFile.size : null),
      audio_capture_mode_requested: localDiag && localDiag.audio_capture_mode_requested != null ? localDiag.audio_capture_mode_requested : null,
      audio_capture_mode_effective: localDiag && localDiag.audio_capture_mode_effective != null ? localDiag.audio_capture_mode_effective : (backendAudio.extraction_source || null),
      audio_capture_fallback_reason: localDiag && localDiag.audio_capture_fallback_reason != null ? localDiag.audio_capture_fallback_reason : null,
      audio_sample_rate_hz: localDiag && localDiag.audio_sample_rate_hz != null ? localDiag.audio_sample_rate_hz : (backendAudio.output_sample_rate || null),
      audio_num_samples: localDiag && localDiag.audio_num_samples != null ? localDiag.audio_num_samples : (backendAudio.num_samples || null),
      audio_track_echo_cancellation: audioTrack && audioTrack.audio_track_echo_cancellation != null ? audioTrack.audio_track_echo_cancellation : null,
      audio_track_noise_suppression: audioTrack && audioTrack.audio_track_noise_suppression != null ? audioTrack.audio_track_noise_suppression : null,
      audio_track_auto_gain_control: audioTrack && audioTrack.audio_track_auto_gain_control != null ? audioTrack.audio_track_auto_gain_control : null,
      audio_track_sample_rate: audioTrack && audioTrack.audio_track_sample_rate != null ? audioTrack.audio_track_sample_rate : null,
      audio_track_channel_count: audioTrack && audioTrack.audio_track_channel_count != null ? audioTrack.audio_track_channel_count : null,
      audio_track_device_id_masked: audioTrack && audioTrack.audio_track_device_id_masked != null ? audioTrack.audio_track_device_id_masked : null,
      audio_pcm_duration_s: audioQuality && audioQuality.duration_seconds != null ? audioQuality.duration_seconds : null,
      audio_pcm_min: audioQuality && audioQuality.min != null ? audioQuality.min : null,
      audio_pcm_max: audioQuality && audioQuality.max != null ? audioQuality.max : null,
      audio_pcm_mean: audioQuality && audioQuality.mean != null ? audioQuality.mean : null,
      audio_pcm_rms: audioQuality && audioQuality.rms != null ? audioQuality.rms : null,
      audio_pcm_peak_abs: audioQuality && audioQuality.peak_abs != null ? audioQuality.peak_abs : null,
      audio_pcm_low_energy_threshold: audioQuality && audioQuality.low_energy_threshold != null ? audioQuality.low_energy_threshold : null,
      audio_pcm_low_energy_percent: audioQuality && audioQuality.low_energy_percent != null ? audioQuality.low_energy_percent : null,
      audio_pcm_near_clipping_threshold: audioQuality && audioQuality.near_clipping_threshold != null ? audioQuality.near_clipping_threshold : null,
      audio_pcm_near_clipping_percent: audioQuality && audioQuality.near_clipping_percent != null ? audioQuality.near_clipping_percent : null,
      audio_quality_status: audioQuality && audioQuality.status != null ? audioQuality.status : null,
      audio_quality_warnings: audioQuality && Array.isArray(audioQuality.warning_messages)
        ? audioQuality.warning_messages.join(" | ")
        : null,
      active_bin_count: activityTimeline && activityTimeline.active_bin_count != null ? activityTimeline.active_bin_count : null,
      max_bin_rms: activityTimeline && activityTimeline.max_bin_rms != null ? activityTimeline.max_bin_rms : null,
      min_bin_rms: activityTimeline && activityTimeline.min_bin_rms != null ? activityTimeline.min_bin_rms : null,
      first_active_bin: activityTimeline && activityTimeline.first_active_bin != null ? activityTimeline.first_active_bin : null,
      last_active_bin: activityTimeline && activityTimeline.last_active_bin != null ? activityTimeline.last_active_bin : null,
      audio_activity_warnings: activityTimeline && Array.isArray(activityTimeline.warning_messages)
        ? activityTimeline.warning_messages.join(" | ")
        : null,
      decoded_frame_count: videoMeta.decoded_frame_count != null ? videoMeta.decoded_frame_count : null,
      fps: videoMeta.fps != null ? videoMeta.fps : null,
      duration_estimate_ms: videoMeta.duration_estimate_ms != null ? videoMeta.duration_estimate_ms : null,
      processed_frame_count: videoMeta.processed_frame_count != null ? videoMeta.processed_frame_count : null,
      detection_success_count: videoMeta.detection_success_count != null ? videoMeta.detection_success_count : null,
      fallback_count: videoMeta.fallback_count != null ? videoMeta.fallback_count : null,
      failed_detection_count: videoMeta.failed_detection_count != null ? videoMeta.failed_detection_count : null,
      timestamp_count: videoMeta.timestamp_count != null ? videoMeta.timestamp_count : null,
      lip_tracking_quality_score: videoMeta.lip_tracking_quality_score != null ? videoMeta.lip_tracking_quality_score : (uploadBody && uploadBody.lip_tracking_quality_score != null ? uploadBody.lip_tracking_quality_score : null),
      lip_motion_score: videoMeta.lip_motion_score != null ? videoMeta.lip_motion_score : (uploadBody && uploadBody.lip_motion_score != null ? uploadBody.lip_motion_score : null),
      lip_active_frame_ratio: videoMeta.lip_active_frame_ratio != null ? videoMeta.lip_active_frame_ratio : (uploadBody && uploadBody.lip_active_frame_ratio != null ? uploadBody.lip_active_frame_ratio : null),
      visual_effort_score: videoMeta.visual_effort_score != null ? videoMeta.visual_effort_score : (uploadBody && uploadBody.visual_effort_score != null ? uploadBody.visual_effort_score : null),
      visual_effort_label: videoMeta.visual_effort_label != null ? videoMeta.visual_effort_label : (uploadBody && uploadBody.visual_effort_label != null ? uploadBody.visual_effort_label : null),
      visual_effort_warning: videoMeta.visual_effort_warning != null ? videoMeta.visual_effort_warning : (uploadBody && uploadBody.visual_effort_warning != null ? uploadBody.visual_effort_warning : null),
    };
  }

  function appendEvaluationFailureRow(expectedRaw, fusionParams, statusText, uploadBody) {
    var base = buildEvaluationLogRowBase(expectedRaw, fusionParams);
    var diag = buildDiagnosticFieldsForLogRow(uploadBody);
    appendEvaluationLogRow({
      attempt_number: base.attempt_number,
      timestamp: base.timestamp,
      expected_phrase: base.expected_phrase,
      alpha: base.alpha,
      tau_a: base.tau_a,
      tau_v: base.tau_v,
      beta_a: base.beta_a,
      beta_v: base.beta_v,
      transcript: "",
      audio_transcript: "",
      video_transcript: "",
      fused_transcript: "",
      pretrained_asr_enabled: false,
      pretrained_asr_status: null,
      pretrained_asr_backend: null,
      pretrained_asr_model: null,
      pretrained_asr_decode_mode: null,
      pretrained_asr_decode_options_used: null,
      pretrained_asr_target_prompt_used: null,
      pretrained_asr_raw_transcript: "",
      pretrained_asr_transcript: "",
      pretrained_asr_basic_transcript: "",
      pretrained_asr_basic_raw_transcript: "",
      pretrained_asr_basic_decode_options_used: null,
      pretrained_asr_basic_timing_s: null,
      pretrained_asr_basic_CER: null,
      pretrained_asr_basic_WER: null,
      pretrained_asr_basic_similarity: null,
      pretrained_asr_target_transcript: "",
      pretrained_asr_target_raw_transcript: "",
      pretrained_asr_target_decode_options_used: null,
      pretrained_asr_target_timing_s: null,
      pretrained_asr_target_CER: null,
      pretrained_asr_target_WER: null,
      pretrained_asr_target_similarity: null,
      pretrained_asr_CER: null,
      pretrained_asr_WER: null,
      pretrained_asr_similarity: null,
      pretrained_asr_timing_s: null,
      pretrained_asr_warning: null,
      assisted_target_match_similarity: null,
      target_aware_overmatch_risk: false,
      target_aware_overmatch_warning: null,
      best_unbiased_source: null,
      best_unbiased_transcript: "",
      best_unbiased_CER: null,
      best_unbiased_WER: null,
      best_unbiased_similarity: null,
      best_prompted_source: null,
      best_prompted_transcript: "",
      best_prompted_CER: null,
      best_prompted_WER: null,
      best_prompted_similarity: null,
      audio_cer: null,
      audio_wer: null,
      video_cer: null,
      video_wer: null,
      fused_cer: null,
      fused_wer: null,
      cer: null,
      wer: null,
      audio_CER: null,
      audio_WER: null,
      video_CER: null,
      video_WER: null,
      fused_CER: null,
      fused_WER: null,
      usable_lip_frame_ratio: null,
      usable_frame_ratio: null,
      detection_success_ratio: null,
      lip_tracking_quality_score: diag.lip_tracking_quality_score,
      lip_motion_score: diag.lip_motion_score,
      lip_active_frame_ratio: diag.lip_active_frame_ratio,
      visual_effort_score: diag.visual_effort_score,
      visual_effort_label: diag.visual_effort_label,
      visual_effort_warning: diag.visual_effort_warning,
      total_s: null,
      "timing.total_s": null,
      capture_duration_ms: diag.capture_duration_ms,
      audio_duration_ms: diag.audio_duration_ms,
      wav_size_bytes: diag.wav_size_bytes,
      webm_size_bytes: diag.webm_size_bytes,
      audio_capture_mode_requested: diag.audio_capture_mode_requested,
      audio_capture_mode_effective: diag.audio_capture_mode_effective,
      audio_capture_fallback_reason: diag.audio_capture_fallback_reason,
      audio_sample_rate_hz: diag.audio_sample_rate_hz,
      audio_num_samples: diag.audio_num_samples,
      audio_track_echo_cancellation: diag.audio_track_echo_cancellation,
      audio_track_noise_suppression: diag.audio_track_noise_suppression,
      audio_track_auto_gain_control: diag.audio_track_auto_gain_control,
      audio_track_sample_rate: diag.audio_track_sample_rate,
      audio_track_channel_count: diag.audio_track_channel_count,
      audio_track_device_id_masked: diag.audio_track_device_id_masked,
      audio_pcm_duration_s: diag.audio_pcm_duration_s,
      audio_pcm_min: diag.audio_pcm_min,
      audio_pcm_max: diag.audio_pcm_max,
      audio_pcm_mean: diag.audio_pcm_mean,
      audio_pcm_rms: diag.audio_pcm_rms,
      audio_pcm_peak_abs: diag.audio_pcm_peak_abs,
      audio_pcm_low_energy_threshold: diag.audio_pcm_low_energy_threshold,
      audio_pcm_low_energy_percent: diag.audio_pcm_low_energy_percent,
      audio_pcm_near_clipping_threshold: diag.audio_pcm_near_clipping_threshold,
      audio_pcm_near_clipping_percent: diag.audio_pcm_near_clipping_percent,
      audio_quality_status: diag.audio_quality_status,
      audio_quality_warnings: diag.audio_quality_warnings,
      active_bin_count: diag.active_bin_count,
      max_bin_rms: diag.max_bin_rms,
      min_bin_rms: diag.min_bin_rms,
      first_active_bin: diag.first_active_bin,
      last_active_bin: diag.last_active_bin,
      audio_activity_warnings: diag.audio_activity_warnings,
      decoded_frame_count: diag.decoded_frame_count,
      fps: diag.fps,
      duration_estimate_ms: diag.duration_estimate_ms,
      processed_frame_count: diag.processed_frame_count,
      detection_success_count: diag.detection_success_count,
      fallback_count: diag.fallback_count,
      failed_detection_count: diag.failed_detection_count,
      timestamp_count: diag.timestamp_count,
      status: String(statusText || "upload_failed"),
    });
  }

  function appendEvaluationSuccessRow(expectedRaw, fusionParams, metrics, statusText, uploadBody) {
    var base = buildEvaluationLogRowBase(expectedRaw, fusionParams);
    var diag = buildDiagnosticFieldsForLogRow(uploadBody);
    var prompted = metrics && metrics.prompted_scoring ? metrics.prompted_scoring : null;
    var promptedSources = prompted && prompted.sources ? prompted.sources : {};
    var pretrainedAsrBasic = promptedSources.pretrained_asr_basic || null;
    var pretrainedAsrTarget = promptedSources.pretrained_asr_target || null;
    var bestUnbiased = prompted && prompted.best_unbiased ? prompted.best_unbiased : null;
    appendEvaluationLogRow({
      attempt_number: base.attempt_number,
      timestamp: base.timestamp,
      expected_phrase: base.expected_phrase,
      alpha: base.alpha,
      tau_a: base.tau_a,
      tau_v: base.tau_v,
      beta_a: base.beta_a,
      beta_v: base.beta_v,
      transcript: metrics.fused.transcript_raw,
      audio_transcript: metrics.audio.transcript_raw,
      video_transcript: metrics.video.transcript_raw,
      fused_transcript: metrics.fused.transcript_raw,
      pretrained_asr_enabled: !!(uploadBody && uploadBody.pretrained_asr_enabled),
      pretrained_asr_status: uploadBody && uploadBody.pretrained_asr_status != null ? uploadBody.pretrained_asr_status : null,
      pretrained_asr_backend: uploadBody && uploadBody.pretrained_asr_backend != null ? uploadBody.pretrained_asr_backend : null,
      pretrained_asr_model: uploadBody && uploadBody.pretrained_asr_model != null ? uploadBody.pretrained_asr_model : null,
      pretrained_asr_decode_mode: uploadBody && uploadBody.pretrained_asr_decode_mode != null ? uploadBody.pretrained_asr_decode_mode : null,
      pretrained_asr_decode_options_used: uploadBody && uploadBody.pretrained_asr_decode_options_used != null ? uploadBody.pretrained_asr_decode_options_used : null,
      pretrained_asr_target_prompt_used: uploadBody && uploadBody.pretrained_asr_target_prompt_used != null ? uploadBody.pretrained_asr_target_prompt_used : null,
      pretrained_asr_raw_transcript: uploadBody && uploadBody.pretrained_asr_raw_transcript != null ? uploadBody.pretrained_asr_raw_transcript : "",
      pretrained_asr_transcript: pretrainedAsrTarget ? pretrainedAsrTarget.transcript_raw : "",
      pretrained_asr_basic_transcript: pretrainedAsrBasic ? pretrainedAsrBasic.transcript_raw : "",
      pretrained_asr_basic_raw_transcript: uploadBody && uploadBody.pretrained_asr_basic_raw_transcript != null ? uploadBody.pretrained_asr_basic_raw_transcript : "",
      pretrained_asr_basic_decode_options_used: uploadBody && uploadBody.pretrained_asr_basic_decode_options_used != null ? uploadBody.pretrained_asr_basic_decode_options_used : null,
      pretrained_asr_basic_timing_s: uploadBody && uploadBody.pretrained_asr_basic_timing_s != null ? uploadBody.pretrained_asr_basic_timing_s : null,
      pretrained_asr_basic_CER: pretrainedAsrBasic ? pretrainedAsrBasic.cer : null,
      pretrained_asr_basic_WER: pretrainedAsrBasic ? pretrainedAsrBasic.wer : null,
      pretrained_asr_basic_similarity: pretrainedAsrBasic ? pretrainedAsrBasic.similarity : null,
      pretrained_asr_target_transcript: pretrainedAsrTarget ? pretrainedAsrTarget.transcript_raw : "",
      pretrained_asr_target_raw_transcript: uploadBody && uploadBody.pretrained_asr_target_raw_transcript != null ? uploadBody.pretrained_asr_target_raw_transcript : "",
      pretrained_asr_target_decode_options_used: uploadBody && uploadBody.pretrained_asr_target_decode_options_used != null ? uploadBody.pretrained_asr_target_decode_options_used : null,
      pretrained_asr_target_timing_s: uploadBody && uploadBody.pretrained_asr_target_timing_s != null ? uploadBody.pretrained_asr_target_timing_s : null,
      pretrained_asr_target_CER: pretrainedAsrTarget ? pretrainedAsrTarget.cer : null,
      pretrained_asr_target_WER: pretrainedAsrTarget ? pretrainedAsrTarget.wer : null,
      pretrained_asr_target_similarity: pretrainedAsrTarget ? pretrainedAsrTarget.similarity : null,
      pretrained_asr_CER: pretrainedAsrTarget ? pretrainedAsrTarget.cer : null,
      pretrained_asr_WER: pretrainedAsrTarget ? pretrainedAsrTarget.wer : null,
      pretrained_asr_similarity: pretrainedAsrTarget ? pretrainedAsrTarget.similarity : null,
      pretrained_asr_timing_s: uploadBody && uploadBody.pretrained_asr_timing_s != null ? uploadBody.pretrained_asr_timing_s : null,
      pretrained_asr_warning: uploadBody && uploadBody.pretrained_asr_warning != null ? uploadBody.pretrained_asr_warning : null,
      assisted_target_match_similarity: prompted ? prompted.assisted_target_match_similarity : null,
      target_aware_overmatch_risk: !!(uploadBody && uploadBody.target_aware_overmatch_risk),
      target_aware_overmatch_warning: uploadBody && uploadBody.target_aware_overmatch_warning != null ? uploadBody.target_aware_overmatch_warning : null,
      best_unbiased_source: bestUnbiased ? bestUnbiased.source : null,
      best_unbiased_transcript: bestUnbiased ? bestUnbiased.transcript_raw : "",
      best_unbiased_CER: bestUnbiased ? bestUnbiased.cer : null,
      best_unbiased_WER: bestUnbiased ? bestUnbiased.wer : null,
      best_unbiased_similarity: bestUnbiased ? bestUnbiased.similarity : null,
      best_prompted_source: bestUnbiased ? bestUnbiased.source : null,
      best_prompted_transcript: bestUnbiased ? bestUnbiased.transcript_raw : "",
      best_prompted_CER: bestUnbiased ? bestUnbiased.cer : null,
      best_prompted_WER: bestUnbiased ? bestUnbiased.wer : null,
      best_prompted_similarity: bestUnbiased ? bestUnbiased.similarity : null,
      audio_cer: metrics.audio.cer,
      audio_wer: metrics.audio.wer,
      video_cer: metrics.video.cer,
      video_wer: metrics.video.wer,
      fused_cer: metrics.fused.cer,
      fused_wer: metrics.fused.wer,
      cer: metrics.fused.cer,
      wer: metrics.fused.wer,
      audio_CER: metrics.audio.cer,
      audio_WER: metrics.audio.wer,
      video_CER: metrics.video.cer,
      video_WER: metrics.video.wer,
      fused_CER: metrics.fused.cer,
      fused_WER: metrics.fused.wer,
      usable_lip_frame_ratio: metrics.usable_lip_frame_ratio,
      usable_frame_ratio: metrics.usable_lip_frame_ratio,
      detection_success_ratio: metrics.detection_success_ratio,
      lip_tracking_quality_score: metrics.visual_effort ? metrics.visual_effort.lip_tracking_quality_score : diag.lip_tracking_quality_score,
      lip_motion_score: metrics.visual_effort ? metrics.visual_effort.lip_motion_score : diag.lip_motion_score,
      lip_active_frame_ratio: metrics.visual_effort ? metrics.visual_effort.lip_active_frame_ratio : diag.lip_active_frame_ratio,
      visual_effort_score: metrics.visual_effort ? metrics.visual_effort.visual_effort_score : diag.visual_effort_score,
      visual_effort_label: metrics.visual_effort ? metrics.visual_effort.visual_effort_label : diag.visual_effort_label,
      visual_effort_warning: metrics.visual_effort ? metrics.visual_effort.visual_effort_warning : diag.visual_effort_warning,
      total_s: metrics.total_s,
      "timing.total_s": metrics.total_s,
      capture_duration_ms: diag.capture_duration_ms,
      audio_duration_ms: diag.audio_duration_ms,
      wav_size_bytes: diag.wav_size_bytes,
      webm_size_bytes: diag.webm_size_bytes,
      audio_capture_mode_requested: diag.audio_capture_mode_requested,
      audio_capture_mode_effective: diag.audio_capture_mode_effective,
      audio_capture_fallback_reason: diag.audio_capture_fallback_reason,
      audio_sample_rate_hz: diag.audio_sample_rate_hz,
      audio_num_samples: diag.audio_num_samples,
      audio_track_echo_cancellation: diag.audio_track_echo_cancellation,
      audio_track_noise_suppression: diag.audio_track_noise_suppression,
      audio_track_auto_gain_control: diag.audio_track_auto_gain_control,
      audio_track_sample_rate: diag.audio_track_sample_rate,
      audio_track_channel_count: diag.audio_track_channel_count,
      audio_track_device_id_masked: diag.audio_track_device_id_masked,
      audio_pcm_duration_s: diag.audio_pcm_duration_s,
      audio_pcm_min: diag.audio_pcm_min,
      audio_pcm_max: diag.audio_pcm_max,
      audio_pcm_mean: diag.audio_pcm_mean,
      audio_pcm_rms: diag.audio_pcm_rms,
      audio_pcm_peak_abs: diag.audio_pcm_peak_abs,
      audio_pcm_low_energy_threshold: diag.audio_pcm_low_energy_threshold,
      audio_pcm_low_energy_percent: diag.audio_pcm_low_energy_percent,
      audio_pcm_near_clipping_threshold: diag.audio_pcm_near_clipping_threshold,
      audio_pcm_near_clipping_percent: diag.audio_pcm_near_clipping_percent,
      audio_quality_status: diag.audio_quality_status,
      audio_quality_warnings: diag.audio_quality_warnings,
      active_bin_count: diag.active_bin_count,
      max_bin_rms: diag.max_bin_rms,
      min_bin_rms: diag.min_bin_rms,
      first_active_bin: diag.first_active_bin,
      last_active_bin: diag.last_active_bin,
      audio_activity_warnings: diag.audio_activity_warnings,
      decoded_frame_count: diag.decoded_frame_count,
      fps: diag.fps,
      duration_estimate_ms: diag.duration_estimate_ms,
      processed_frame_count: diag.processed_frame_count,
      detection_success_count: diag.detection_success_count,
      fallback_count: diag.fallback_count,
      failed_detection_count: diag.failed_detection_count,
      timestamp_count: diag.timestamp_count,
      status: String(statusText || "ok"),
    });
  }

  function csvCell(value) {
    if (value == null) return "";
    var text = String(value);
    if (/["\n,]/.test(text)) {
      return "\"" + text.replace(/"/g, "\"\"") + "\"";
    }
    return text;
  }

  function triggerBlobDownload(filename, contentType, contentText) {
    var blob = new Blob([contentText], { type: contentType });
    triggerExistingBlobDownload(blob, filename);
  }

  function triggerExistingBlobDownload(blob, filename) {
    if (!blob) return;
    var objectUrl = URL.createObjectURL(blob);
    var link = document.createElement("a");
    link.href = objectUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function () {
      URL.revokeObjectURL(objectUrl);
    }, 1000);
  }

  const downloadLatestWavBlob = useCallback(function () {
    if (!wavBlob) return;
    triggerExistingBlobDownload(wavBlob, "sync_capture_latest.wav");
  }, [wavBlob]);

  const downloadLatestWebmBlob = useCallback(function () {
    if (!webmBlob) return;
    triggerExistingBlobDownload(webmBlob, "sync_capture_latest.webm");
  }, [webmBlob]);

  const clearEvaluationLog = useCallback(function () {
    setEvaluationLog([]);
    evalAttemptCounterRef.current = 1;
    setAlphaSweepSummary(null);
  }, []);

  const applyFusionPreset = useCallback(function (presetKey) {
    var preset = FUSION_PRESETS[presetKey];
    if (!preset) return;
    setAlpha(String(preset.alpha));
    setTauA(String(preset.tau_a));
    setTauV(String(preset.tau_v));
    setBetaA(String(preset.beta_a));
    setBetaV(String(preset.beta_v));
  }, []);

  function mergeFloat32Chunks(chunks) {
    var total = chunks.reduce(function (sum, chunk) { return sum + chunk.length; }, 0);
    var merged = new Float32Array(total);
    var offset = 0;
    chunks.forEach(function (chunk) {
      merged.set(chunk, offset);
      offset += chunk.length;
    });
    return merged;
  }

  function encodeMonoPcm16Wav(floatSamples, sampleRate) {
    var bytesPerSample = 2;
    var numChannels = 1;
    var blockAlign = numChannels * bytesPerSample;
    var byteRate = sampleRate * blockAlign;
    var dataSize = floatSamples.length * bytesPerSample;
    var buffer = new ArrayBuffer(44 + dataSize);
    var view = new DataView(buffer);

    function writeAscii(offset, text) {
      for (var i = 0; i < text.length; i++) {
        view.setUint8(offset + i, text.charCodeAt(i));
      }
    }

    writeAscii(0, "RIFF");
    view.setUint32(4, 36 + dataSize, true);
    writeAscii(8, "WAVE");
    writeAscii(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, byteRate, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, 16, true);
    writeAscii(36, "data");
    view.setUint32(40, dataSize, true);

    var offset = 44;
    for (var j = 0; j < floatSamples.length; j++) {
      var s = Math.max(-1, Math.min(1, floatSamples[j]));
      var int16 = s < 0 ? s * 0x8000 : s * 0x7FFF;
      view.setInt16(offset, int16 | 0, true);
      offset += 2;
    }

    return new Blob([view], { type: "audio/wav" });
  }

  function cleanupAudioGraph() {
    try {
      if (processorRef.current) processorRef.current.disconnect();
      if (sourceRef.current) sourceRef.current.disconnect();
      if (muteGainRef.current) muteGainRef.current.disconnect();
    } catch (err) {
      console.warn("Synchronized capture audio cleanup warning:", err);
    }

    processorRef.current = null;
    sourceRef.current = null;
    muteGainRef.current = null;
  }

  async function stopTracksAndContext() {
    cleanupAudioGraph();

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(function (track) { track.stop(); });
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraReady(false);

    if (audioContextRef.current) {
      try {
        await audioContextRef.current.close();
      } catch (err) {
        console.warn("Synchronized capture AudioContext close warning:", err);
      }
      audioContextRef.current = null;
    }
  }

  function resetCaptureOutputs() {
    setUploadResult(null);
    setUploadError(null);
    setLastEvaluation(null);
    setLocalDiag(null);
    setWavBlob(null);
    setWebmBlob(null);
    audioChunksRef.current = [];
    videoChunksRef.current = [];
    captureAudioSettingsRef.current = null;
    captureAudioConstraintsRef.current = null;
  }

  function buildVideoStopPromise(recorder) {
    return new Promise(function (resolve, reject) {
      var settled = false;

      function finishOk() {
        if (settled) return;
        settled = true;
        var mimeType = recorder.mimeType || "video/webm";
        resolve(new Blob(videoChunksRef.current, { type: mimeType }));
      }

      function finishErr(message) {
        if (settled) return;
        settled = true;
        reject(new Error(message));
      }

      recorder.addEventListener("stop", finishOk, { once: true });
      recorder.addEventListener("error", function () {
        finishErr("MediaRecorder emitted an error during stop.");
      }, { once: true });
    });
  }

  const startSynchronizedCapture = useCallback(async function () {
    if (isCapturing || isTransitioning || isUploading || isAlphaSweepRunning || transitionLockRef.current) return;

    transitionLockRef.current = true;
    setIsTransitioning(true);
    clearTimer();
    clearAutoStopTimer();
    setElapsedSeconds(0);
    resetCaptureOutputs();

    startedAtMsRef.current = 0;
    stoppedAtMsRef.current = 0;
    captureActiveRef.current = false;

    try {
      await stopTracksAndContext();

      var requestedMode = audioCaptureMode;
      var requestedAudioConstraints = buildRequestedAudioConstraints(requestedMode);
      var effectiveMode = requestedMode;
      var fallbackReason = null;
      var stream = null;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: requestedAudioConstraints,
          video: { width: 640, height: 480, facingMode: "user" },
        });
      } catch (primaryCaptureErr) {
        if (requestedMode !== "raw_mic_no_processing") {
          throw primaryCaptureErr;
        }
        fallbackReason = (
          "Raw mic constraint request failed; fell back to browser default audio constraints. " +
          String(primaryCaptureErr && primaryCaptureErr.message ? primaryCaptureErr.message : primaryCaptureErr)
        );
        effectiveMode = "browser_default";
        stream = await navigator.mediaDevices.getUserMedia({
          audio: true,
          video: { width: 640, height: 480, facingMode: "user" },
        });
      }
      if (!stream) {
        throw new Error("Failed to initialize synchronized capture stream.");
      }
      streamRef.current = stream;
      captureAudioConstraintsRef.current = {
        audio_capture_mode_requested: requestedMode,
        audio_capture_mode_effective: effectiveMode,
        audio_capture_fallback_reason: fallbackReason,
        audio_constraints_requested: requestedAudioConstraints,
      };
      captureAudioSettingsRef.current = readAudioTrackDiagnostics(
        stream,
        requestedMode,
        effectiveMode,
        requestedAudioConstraints,
        fallbackReason
      );

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCameraReady(true);

      var AudioContextCtor = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextCtor) {
        throw new Error("Web Audio API is not supported in this browser.");
      }

      var audioContext = new AudioContextCtor();
      audioContextRef.current = audioContext;
      lastSampleRateRef.current = audioContext.sampleRate || 16000;

      var source = audioContext.createMediaStreamSource(stream);
      sourceRef.current = source;

      var processor = audioContext.createScriptProcessor(4096, source.channelCount || 1, 1);
      processorRef.current = processor;

      var muteGain = audioContext.createGain();
      muteGain.gain.value = 0;
      muteGainRef.current = muteGain;

      processor.onaudioprocess = function (event) {
        if (!captureActiveRef.current) return;

        var input = event.inputBuffer;
        var channels = input.numberOfChannels || 1;
        var frames = input.length;
        var mono = new Float32Array(frames);

        if (channels === 1) {
          mono.set(input.getChannelData(0));
        } else {
          for (var i = 0; i < frames; i++) {
            var sum = 0;
            for (var c = 0; c < channels; c++) {
              sum += input.getChannelData(c)[i];
            }
            mono[i] = sum / channels;
          }
        }

        audioChunksRef.current.push(mono);
      };

      source.connect(processor);
      processor.connect(muteGain);
      muteGain.connect(audioContext.destination);

      var preferredMime = MediaRecorder.isTypeSupported("video/webm; codecs=vp9,opus")
        ? "video/webm; codecs=vp9,opus"
        : "video/webm";
      var recorder = new MediaRecorder(stream, { mimeType: preferredMime });
      mediaRecorderRef.current = recorder;
      videoChunksRef.current = [];

      recorder.ondataavailable = function (event) {
        if (event.data && event.data.size > 0) {
          videoChunksRef.current.push(event.data);
        }
      };

      recorder.start();
      captureActiveRef.current = true;
      startedAtMsRef.current = Date.now();
      setIsCapturing(true);

      timerRef.current = setInterval(function () {
        setElapsedSeconds((Date.now() - startedAtMsRef.current) / 1000);
      }, 100);
    } catch (err) {
      setUploadError({
        code: "synchronized_capture_start_failure",
        message: String(err && err.message ? err.message : err),
        details: {},
      });
      await stopTracksAndContext();
      captureActiveRef.current = false;
      setIsCapturing(false);
      clearTimer();
      clearAutoStopTimer();
    } finally {
      transitionLockRef.current = false;
      setIsTransitioning(false);
    }
  }, [isCapturing, isTransitioning, isUploading, isAlphaSweepRunning, audioCaptureMode]);

  const stopSynchronizedCapture = useCallback(async function () {
    if (!isCapturing || isTransitioning || transitionLockRef.current) return;

    transitionLockRef.current = true;
    setIsTransitioning(true);
    setIsCapturing(false);
    clearTimer();
    clearAutoStopTimer();

    captureActiveRef.current = false;
    stoppedAtMsRef.current = Date.now();

    var recorder = mediaRecorderRef.current;
    mediaRecorderRef.current = null;

    try {
      var videoBlobPromise = null;
      if (recorder && recorder.state !== "inactive") {
        videoBlobPromise = buildVideoStopPromise(recorder);
        recorder.stop();
      }

      var recordedVideoBlob = null;
      if (videoBlobPromise) {
        recordedVideoBlob = await videoBlobPromise;
      } else if (videoChunksRef.current.length > 0) {
        recordedVideoBlob = new Blob(videoChunksRef.current, { type: "video/webm" });
      }

      await stopTracksAndContext();

      var mergedSamples = mergeFloat32Chunks(audioChunksRef.current);
      var capturedSampleRate = lastSampleRateRef.current || 16000;
      var captureTrackSettings = captureAudioSettingsRef.current || {};

      if (recordedVideoBlob && recordedVideoBlob.size > 0) {
        setWebmBlob(recordedVideoBlob);
      }

      if (mergedSamples.length > 0) {
        var generatedWavBlob = encodeMonoPcm16Wav(mergedSamples, capturedSampleRate);
        setWavBlob(generatedWavBlob);
        var audioQuality = computeAudioQualityDiagnostics(mergedSamples, capturedSampleRate);
        var audioActivityTimeline = computeAudioActivityTimeline(mergedSamples, {
          audio_capture_mode_requested: captureTrackSettings.audio_capture_mode_requested || audioCaptureMode,
          audio_capture_mode_effective: captureTrackSettings.audio_capture_mode_effective || audioCaptureMode,
        });

        var wallDurationMs = Math.max(0, stoppedAtMsRef.current - startedAtMsRef.current);
        var audioDurationMs = (mergedSamples.length / capturedSampleRate) * 1000.0;
        var deltaMs = Math.round(Math.abs(wallDurationMs - audioDurationMs));

        setLocalDiag({
          started_at_ms: startedAtMsRef.current,
          stopped_at_ms: stoppedAtMsRef.current,
          duration_ms: wallDurationMs,
          audio_duration_ms: Math.round(audioDurationMs),
          wav_size_bytes: generatedWavBlob.size,
          webm_size_bytes: recordedVideoBlob ? recordedVideoBlob.size : 0,
          audio_capture_mode_requested: captureTrackSettings.audio_capture_mode_requested || audioCaptureMode,
          audio_capture_mode_effective: captureTrackSettings.audio_capture_mode_effective || audioCaptureMode,
          audio_capture_fallback_reason: captureTrackSettings.audio_capture_fallback_reason || null,
          audio_constraints_requested: captureTrackSettings.audio_constraints_requested || null,
          audio_sample_rate_hz: capturedSampleRate,
          audio_num_samples: mergedSamples.length,
          audio_track_settings: {
            audio_track_echo_cancellation: captureTrackSettings.audio_track_echo_cancellation,
            audio_track_noise_suppression: captureTrackSettings.audio_track_noise_suppression,
            audio_track_auto_gain_control: captureTrackSettings.audio_track_auto_gain_control,
            audio_track_sample_rate: captureTrackSettings.audio_track_sample_rate,
            audio_track_channel_count: captureTrackSettings.audio_track_channel_count,
            audio_track_device_id_masked: captureTrackSettings.audio_track_device_id_masked,
          },
          audio_quality: audioQuality,
          audio_activity_timeline: audioActivityTimeline,
          synchronization_note:
            "Audio PCM and video WebM were captured from the same getUserMedia stream with aligned start/stop controls. Duration delta (wall vs audio) ~" +
            String(deltaMs) + " ms.",
        });
      } else {
        var emptyAudioQuality = computeAudioQualityDiagnostics([], capturedSampleRate);
        var emptyActivityTimeline = computeAudioActivityTimeline([], {
          audio_capture_mode_requested: captureTrackSettings.audio_capture_mode_requested || audioCaptureMode,
          audio_capture_mode_effective: captureTrackSettings.audio_capture_mode_effective || audioCaptureMode,
        });
        setLocalDiag({
          started_at_ms: startedAtMsRef.current,
          stopped_at_ms: stoppedAtMsRef.current,
          duration_ms: Math.max(0, stoppedAtMsRef.current - startedAtMsRef.current),
          audio_duration_ms: 0,
          wav_size_bytes: 0,
          webm_size_bytes: recordedVideoBlob ? recordedVideoBlob.size : 0,
          audio_capture_mode_requested: captureTrackSettings.audio_capture_mode_requested || audioCaptureMode,
          audio_capture_mode_effective: captureTrackSettings.audio_capture_mode_effective || audioCaptureMode,
          audio_capture_fallback_reason: captureTrackSettings.audio_capture_fallback_reason || null,
          audio_constraints_requested: captureTrackSettings.audio_constraints_requested || null,
          audio_sample_rate_hz: null,
          audio_num_samples: 0,
          audio_track_settings: {
            audio_track_echo_cancellation: captureTrackSettings.audio_track_echo_cancellation,
            audio_track_noise_suppression: captureTrackSettings.audio_track_noise_suppression,
            audio_track_auto_gain_control: captureTrackSettings.audio_track_auto_gain_control,
            audio_track_sample_rate: captureTrackSettings.audio_track_sample_rate,
            audio_track_channel_count: captureTrackSettings.audio_track_channel_count,
            audio_track_device_id_masked: captureTrackSettings.audio_track_device_id_masked,
          },
          audio_quality: emptyAudioQuality,
          audio_activity_timeline: emptyActivityTimeline,
          synchronization_note:
            "Video capture completed, but no audio samples were captured for WAV generation.",
        });

        setUploadError({
          code: "empty_audio_capture",
          message: "No audio samples were captured during synchronized recording.",
          details: {},
        });
      }
    } catch (err) {
      setUploadError({
        code: "synchronized_capture_stop_failure",
        message: String(err && err.message ? err.message : err),
        details: {},
      });
      await stopTracksAndContext();
    } finally {
      audioChunksRef.current = [];
      videoChunksRef.current = [];
      captureAudioSettingsRef.current = null;
      captureAudioConstraintsRef.current = null;
      transitionLockRef.current = false;
      setIsTransitioning(false);
    }
  }, [isCapturing, isTransitioning, audioCaptureMode]);

  useEffect(function () {
    clearAutoStopTimer();
    if (!isCapturing || !autoStopAtThreeSeconds) return;

    autoStopTimerRef.current = setTimeout(function () {
      if (!captureActiveRef.current || transitionLockRef.current) return;
      stopSynchronizedCapture();
    }, 3000);

    return function cleanupAutoStopTimer() {
      clearAutoStopTimer();
    };
  }, [isCapturing, autoStopAtThreeSeconds, stopSynchronizedCapture]);

  function buildAlphaSweepSummary(successfulResults, totalCount) {
    if (!successfulResults.length) {
      return {
        total_runs: totalCount,
        successful_runs: 0,
        best_fused_cer: null,
        best_fused_wer: null,
        best_alphas_by_fused_cer: [],
        best_alphas_by_fused_wer: [],
        best_transcript_candidates_by_fused_cer: [],
        best_transcript_candidates_by_fused_wer: [],
      };
    }

    var EPS = 1e-9;
    var bestCer = null;
    var bestWer = null;

    successfulResults.forEach(function (item) {
      var metrics = item.metrics || null;
      if (!metrics) return;

      var cer = metrics && metrics.fused ? metrics.fused.cer : null;
      var wer = metrics && metrics.fused ? metrics.fused.wer : null;

      if (typeof cer === "number" && isFinite(cer)) {
        if (bestCer == null || cer < bestCer) {
          bestCer = cer;
        }
      }
      if (typeof wer === "number" && isFinite(wer)) {
        if (bestWer == null || wer < bestWer) {
          bestWer = wer;
        }
      }
    });

    function isTied(value, bestValue) {
      if (bestValue == null) return false;
      if (typeof value !== "number" || !isFinite(value)) return false;
      return Math.abs(value - bestValue) <= EPS;
    }

    var bestCerWinners = successfulResults.filter(function (item) {
      var cer = item && item.metrics && item.metrics.fused ? item.metrics.fused.cer : null;
      return isTied(cer, bestCer);
    });
    var bestWerWinners = successfulResults.filter(function (item) {
      var wer = item && item.metrics && item.metrics.fused ? item.metrics.fused.wer : null;
      return isTied(wer, bestWer);
    });

    function summarizeWinnerList(winners) {
      return winners.map(function (item) {
        return {
          alpha: item && item.used_fusion_params ? item.used_fusion_params.alpha : null,
          fused_transcript: item && item.metrics && item.metrics.fused
            ? String(item.metrics.fused.transcript_raw || "")
            : "",
          fused_cer: item && item.metrics && item.metrics.fused
            ? item.metrics.fused.cer
            : null,
          fused_wer: item && item.metrics && item.metrics.fused
            ? item.metrics.fused.wer
            : null,
        };
      });
    }

    return {
      total_runs: totalCount,
      successful_runs: successfulResults.length,
      best_fused_cer: bestCer,
      best_fused_wer: bestWer,
      best_alphas_by_fused_cer: bestCerWinners.map(function (item) {
        return item && item.used_fusion_params ? item.used_fusion_params.alpha : null;
      }).filter(function (value) {
        return value != null;
      }),
      best_alphas_by_fused_wer: bestWerWinners.map(function (item) {
        return item && item.used_fusion_params ? item.used_fusion_params.alpha : null;
      }).filter(function (value) {
        return value != null;
      }),
      best_transcript_candidates_by_fused_cer: summarizeWinnerList(bestCerWinners),
      best_transcript_candidates_by_fused_wer: summarizeWinnerList(bestWerWinners),
    };
  }

  const runUploadAttemptForFusionParams = useCallback(async function (requestedFusionParams, options) {
    var opts = options || {};
    var expectedPhraseRaw = typeof opts.expectedPhrase === "string" ? opts.expectedPhrase : expectedPhrase;
    var updateUploadPanel = opts.updateUploadPanel !== false;
    var updateEvaluationState = opts.updateEvaluationState !== false;
    var updateErrorState = opts.updateErrorState !== false;
    var shouldEnablePretrainedAsr = opts.enablePretrainedAsr === true;
    var safeRequestedFusionParams = sanitizeFusionParams(requestedFusionParams, buildFusionParams(0.5, 1.0, 1.0, 0.0, 0.0));

    setLastUsedFusionParams(safeRequestedFusionParams);

    try {
      var formData = new FormData();
      formData.append("audio_file", wavBlob, "sync_capture.wav");
      formData.append("video_file", webmBlob, "sync_capture.webm");
      formData.append("alpha", String(safeRequestedFusionParams.alpha));
      formData.append("tau_a", String(safeRequestedFusionParams.tau_a));
      formData.append("tau_v", String(safeRequestedFusionParams.tau_v));
      formData.append("beta_a", String(safeRequestedFusionParams.beta_a));
      formData.append("beta_v", String(safeRequestedFusionParams.beta_v));
      if (shouldEnablePretrainedAsr) {
        formData.append("enable_pretrained_asr", "true");
        formData.append("expected_phrase", String(expectedPhraseRaw || ""));
      }

      var resp = await fetch("/api/inference/multimodal/upload", {
        method: "POST",
        body: formData,
      });

      var body = null;
      try {
        body = await resp.json();
      } catch (_parseErr) {
        body = {
          detail: {
            code: "invalid_json",
            message: "Backend did not return JSON.",
          },
        };
      }

      if (!resp.ok) {
        var detail = body.detail || {
          code: "upload_failed",
          message: "Synchronized multimodal upload request failed.",
          details: {},
        };
        if (updateErrorState) {
          setUploadError(detail);
        }
        appendEvaluationFailureRow(
          expectedPhraseRaw,
          safeRequestedFusionParams,
          String(detail.code || "upload_failed"),
          body
        );
        return {
          ok: false,
          status: String(detail.code || "upload_failed"),
          detail: detail,
          used_fusion_params: safeRequestedFusionParams,
          metrics: null,
          body: body,
        };
      }

      var safeUsedFusionParams = sanitizeFusionParams(
        body && body.accepted_fusion_params ? body.accepted_fusion_params : safeRequestedFusionParams,
        safeRequestedFusionParams
      );
      var metrics = computeEvaluationMetrics(expectedPhraseRaw, body, safeUsedFusionParams);

      if (updateUploadPanel) {
        setUploadResult(body);
      }
      if (updateEvaluationState) {
        setLastEvaluation(metrics);
      }
      if (updateErrorState) {
        setUploadError(null);
      }
      setLastUsedFusionParams(safeUsedFusionParams);
      appendEvaluationSuccessRow(
        expectedPhraseRaw,
        safeUsedFusionParams,
        metrics,
        String(body && body.status ? body.status : "ok"),
        body
      );

      return {
        ok: true,
        status: String(body && body.status ? body.status : "ok"),
        detail: null,
        used_fusion_params: safeUsedFusionParams,
        metrics: metrics,
        body: body,
      };
    } catch (err) {
      var exceptionDetail = {
        code: "upload_exception",
        message: String(err && err.message ? err.message : err),
        details: {},
      };
      if (updateErrorState) {
        setUploadError(exceptionDetail);
      }
      setLastUsedFusionParams(safeRequestedFusionParams);
      appendEvaluationFailureRow(expectedPhraseRaw, safeRequestedFusionParams, "upload_exception", null);
      return {
        ok: false,
        status: "upload_exception",
        detail: exceptionDetail,
        used_fusion_params: safeRequestedFusionParams,
        metrics: null,
        body: null,
      };
    }
  }, [wavBlob, webmBlob, expectedPhrase]);

  const runSynchronizedMultimodalUpload = useCallback(async function () {
    if (isUploading || isAlphaSweepRunning) return;

    setUploadResult(null);
    setUploadError(null);
    setLastEvaluation(null);
    setAlphaSweepSummary(null);
    setAlphaSweepProgressText("");

    var requestedFusionParams = buildFusionParamsForRequest();

    if (!wavBlob || !webmBlob) {
      setUploadError({
        code: "missing_blob_states",
        message: "Synchronized capture must produce both WAV and WebM blobs before upload.",
        details: {
          has_wav_blob: !!wavBlob,
          has_video_blob: !!webmBlob,
          wav_blob_size_bytes: wavBlob ? wavBlob.size : 0,
          video_blob_size_bytes: webmBlob ? webmBlob.size : 0,
        },
      });
      return;
    }

    setIsUploading(true);
    try {
      await runUploadAttemptForFusionParams(requestedFusionParams, {
        expectedPhrase: expectedPhrase,
        updateUploadPanel: true,
        updateEvaluationState: true,
        updateErrorState: true,
        enablePretrainedAsr: enablePretrainedAsr,
      });
    } finally {
      setIsUploading(false);
    }
  }, [
    isUploading,
    isAlphaSweepRunning,
    wavBlob,
    webmBlob,
    expectedPhrase,
    alpha,
    tauA,
    tauV,
    betaA,
    betaV,
    enablePretrainedAsr,
    runUploadAttemptForFusionParams,
  ]);

  function onRecordedVideoFileChange(event) {
    var file = event && event.target && event.target.files && event.target.files.length
      ? event.target.files[0]
      : null;
    setRecordedVideoFile(file || null);
  }

  const runRecordedVideoUpload = useCallback(async function () {
    if (isUploading || isRecordedVideoUploading || isAlphaSweepRunning || isCapturing || isTransitioning) return;

    setUploadResult(null);
    setUploadError(null);
    setLastEvaluation(null);
    setAlphaSweepSummary(null);
    setAlphaSweepProgressText("");
    setLocalDiag(null);

    if (!recordedVideoFile) {
      setUploadError({
        code: "missing_recorded_video_file",
        message: "Select a recorded WebM/MP4/MOV attempt video before upload.",
        details: {},
      });
      return;
    }

    var requestedFusionParams = buildFusionParamsForRequest();
    var safeRequestedFusionParams = sanitizeFusionParams(
      requestedFusionParams,
      buildFusionParams(0.5, 1.0, 1.0, 0.0, 0.0)
    );
    setLastUsedFusionParams(safeRequestedFusionParams);
    setIsRecordedVideoUploading(true);

    try {
      var formData = new FormData();
      formData.append("video_file", recordedVideoFile, recordedVideoFile.name || "recorded_attempt.webm");
      formData.append("alpha", String(safeRequestedFusionParams.alpha));
      formData.append("tau_a", String(safeRequestedFusionParams.tau_a));
      formData.append("tau_v", String(safeRequestedFusionParams.tau_v));
      formData.append("beta_a", String(safeRequestedFusionParams.beta_a));
      formData.append("beta_v", String(safeRequestedFusionParams.beta_v));
      if (enablePretrainedAsr) {
        formData.append("enable_pretrained_asr", "true");
        formData.append("expected_phrase", String(expectedPhrase || ""));
      }

      var resp = await fetch("/api/inference/multimodal/upload", {
        method: "POST",
        body: formData,
      });

      var body = null;
      try {
        body = await resp.json();
      } catch (_parseErr) {
        body = {
          detail: {
            code: "invalid_json",
            message: "Backend did not return JSON.",
          },
        };
      }

      if (!resp.ok) {
        var detail = body.detail || {
          code: "recorded_video_upload_failed",
          message: "Recorded video upload request failed.",
          details: {},
        };
        setUploadError(detail);
        appendEvaluationFailureRow(
          expectedPhrase,
          safeRequestedFusionParams,
          String(detail.code || "recorded_video_upload_failed"),
          body
        );
        return;
      }

      var safeUsedFusionParams = sanitizeFusionParams(
        body && body.accepted_fusion_params ? body.accepted_fusion_params : safeRequestedFusionParams,
        safeRequestedFusionParams
      );
      var metrics = computeEvaluationMetrics(expectedPhrase, body, safeUsedFusionParams);
      setUploadResult(body);
      setLastEvaluation(metrics);
      setUploadError(null);
      setLastUsedFusionParams(safeUsedFusionParams);
      appendEvaluationSuccessRow(
        expectedPhrase,
        safeUsedFusionParams,
        metrics,
        String(body && body.status ? body.status : "ok"),
        body
      );
    } catch (err) {
      var exceptionDetail = {
        code: "recorded_video_upload_exception",
        message: String(err && err.message ? err.message : err),
        details: {},
      };
      setUploadError(exceptionDetail);
      appendEvaluationFailureRow(expectedPhrase, safeRequestedFusionParams, "recorded_video_upload_exception", null);
    } finally {
      setIsRecordedVideoUploading(false);
    }
  }, [
    isUploading,
    isRecordedVideoUploading,
    isAlphaSweepRunning,
    isCapturing,
    isTransitioning,
    recordedVideoFile,
    expectedPhrase,
    alpha,
    tauA,
    tauV,
    betaA,
    betaV,
    enablePretrainedAsr,
  ]);

  const runAlphaSweepWithValues = useCallback(async function (alphaValues, sweepLabel) {
    if (isUploading || isCapturing || isTransitioning || isAlphaSweepRunning) return;

    var alphas = Array.isArray(alphaValues) ? alphaValues.slice() : [];
    if (!alphas.length) {
      setUploadError({
        code: "invalid_alpha_sweep_values",
        message: "No alpha values were provided for sweep.",
        details: {},
      });
      return;
    }
    var invalidAlphaValues = alphas.filter(function (value) {
      var numeric = Number(value);
      return !isFinite(numeric) || numeric < 0 || numeric > 1;
    });
    if (invalidAlphaValues.length > 0) {
      setUploadError({
        code: "invalid_alpha_sweep_values",
        message: "Alpha sweep values must be numeric and within [0, 1].",
        details: { invalid_values: invalidAlphaValues },
      });
      return;
    }

    setUploadResult(null);
    setUploadError(null);
    setLastEvaluation(null);
    setAlphaSweepSummary(null);

    if (!wavBlob || !webmBlob) {
      setUploadError({
        code: "missing_blob_states",
        message: "Record a synchronized capture first.",
        details: {
          has_wav_blob: !!wavBlob,
          has_video_blob: !!webmBlob,
          wav_blob_size_bytes: wavBlob ? wavBlob.size : 0,
          video_blob_size_bytes: webmBlob ? webmBlob.size : 0,
        },
      });
      return;
    }

    var successfulResults = [];
    var label = String(sweepLabel || "alpha sweep");

    setIsUploading(true);
    setIsAlphaSweepRunning(true);
    setAlphaSweepProgressText("");

    try {
      for (var i = 0; i < alphas.length; i++) {
        var alphaValue = Number(alphas[i]);
        setAlphaSweepProgressText(
          "Running " +
          label +
          " " +
          String(i + 1) +
          "/" +
          String(alphas.length) +
          ", alpha=" +
          formatAlphaValueForDisplay(alphaValue)
        );

        var requestedFusionParams = buildFusionParams(alphaValue, 1.0, 1.0, 0.0, 0.0);
        var attemptResult = await runUploadAttemptForFusionParams(requestedFusionParams, {
          expectedPhrase: expectedPhrase,
          updateUploadPanel: true,
          updateEvaluationState: true,
          updateErrorState: true,
          enablePretrainedAsr: false,
        });

        if (attemptResult.ok && attemptResult.metrics) {
          successfulResults.push(attemptResult);
        }
      }

      var sweepSummary = buildAlphaSweepSummary(successfulResults, alphas.length);
      setAlphaSweepSummary(sweepSummary);
      setAlphaSweepProgressText(
        label +
        " complete: " +
        String(sweepSummary.successful_runs) +
        "/" +
        String(sweepSummary.total_runs) +
        " successful."
      );
    } finally {
      setIsAlphaSweepRunning(false);
      setIsUploading(false);
    }
  }, [
    isUploading,
    isCapturing,
    isTransitioning,
    isAlphaSweepRunning,
    wavBlob,
    webmBlob,
    expectedPhrase,
    runUploadAttemptForFusionParams,
  ]);

  const runAlphaSweepOnSameBlobs = useCallback(async function () {
    setAlphaSweepInputWarning("");
    await runAlphaSweepWithValues(DEFAULT_ALPHA_SWEEP_VALUES, "alpha sweep");
  }, [runAlphaSweepWithValues]);

  const runFineLowAlphaSweepOnSameBlobs = useCallback(async function () {
    setAlphaSweepInputWarning("");
    await runAlphaSweepWithValues(FINE_LOW_ALPHA_SWEEP_VALUES, "fine low-alpha sweep");
  }, [runAlphaSweepWithValues]);

  const runCustomAlphaSweepOnSameBlobs = useCallback(async function () {
    var parsed = parseCustomAlphaListInput(customAlphaListInput);
    if (parsed.errors.length > 0) {
      setAlphaSweepInputWarning(parsed.warnings.join(" "));
      setUploadError({
        code: "invalid_custom_alpha_list",
        message: "Custom alpha list is invalid.",
        details: {
          input: customAlphaListInput,
          errors: parsed.errors,
          warnings: parsed.warnings,
        },
      });
      return;
    }

    setAlphaSweepInputWarning(parsed.warnings.join(" "));
    await runAlphaSweepWithValues(parsed.values, "custom alpha sweep");
  }, [customAlphaListInput, runAlphaSweepWithValues]);

  const exportEvaluationLogAsCsv = useCallback(function () {
    var csvColumns = [
      "attempt_number",
      "timestamp",
      "expected_phrase",
      "alpha",
      "tau_a",
      "tau_v",
      "beta_a",
      "beta_v",
      "audio_transcript",
      "video_transcript",
      "fused_transcript",
      "pretrained_asr_enabled",
      "pretrained_asr_status",
      "pretrained_asr_backend",
      "pretrained_asr_model",
      "pretrained_asr_decode_mode",
      "pretrained_asr_decode_options_used",
      "pretrained_asr_target_prompt_used",
      "pretrained_asr_raw_transcript",
      "pretrained_asr_transcript",
      "pretrained_asr_basic_transcript",
      "pretrained_asr_basic_raw_transcript",
      "pretrained_asr_basic_decode_options_used",
      "pretrained_asr_basic_timing_s",
      "pretrained_asr_basic_CER",
      "pretrained_asr_basic_WER",
      "pretrained_asr_basic_similarity",
      "pretrained_asr_target_transcript",
      "pretrained_asr_target_raw_transcript",
      "pretrained_asr_target_decode_options_used",
      "pretrained_asr_target_timing_s",
      "pretrained_asr_target_CER",
      "pretrained_asr_target_WER",
      "pretrained_asr_target_similarity",
      "pretrained_asr_CER",
      "pretrained_asr_WER",
      "pretrained_asr_similarity",
      "pretrained_asr_timing_s",
      "pretrained_asr_warning",
      "assisted_target_match_similarity",
      "target_aware_overmatch_risk",
      "target_aware_overmatch_warning",
      "best_unbiased_source",
      "best_unbiased_transcript",
      "best_unbiased_CER",
      "best_unbiased_WER",
      "best_unbiased_similarity",
      "best_prompted_source",
      "best_prompted_transcript",
      "best_prompted_CER",
      "best_prompted_WER",
      "best_prompted_similarity",
      "audio_CER",
      "audio_WER",
      "video_CER",
      "video_WER",
      "fused_CER",
      "fused_WER",
      "usable_lip_frame_ratio",
      "detection_success_ratio",
      "lip_tracking_quality_score",
      "lip_motion_score",
      "lip_active_frame_ratio",
      "visual_effort_score",
      "visual_effort_label",
      "visual_effort_warning",
      "timing.total_s",
      "capture_duration_ms",
      "audio_duration_ms",
      "wav_size_bytes",
      "webm_size_bytes",
      "audio_capture_mode_requested",
      "audio_capture_mode_effective",
      "audio_capture_fallback_reason",
      "audio_sample_rate_hz",
      "audio_num_samples",
      "audio_track_echo_cancellation",
      "audio_track_noise_suppression",
      "audio_track_auto_gain_control",
      "audio_track_sample_rate",
      "audio_track_channel_count",
      "audio_track_device_id_masked",
      "audio_pcm_duration_s",
      "audio_pcm_min",
      "audio_pcm_max",
      "audio_pcm_mean",
      "audio_pcm_rms",
      "audio_pcm_peak_abs",
      "audio_pcm_low_energy_threshold",
      "audio_pcm_low_energy_percent",
      "audio_pcm_near_clipping_threshold",
      "audio_pcm_near_clipping_percent",
      "audio_quality_status",
      "audio_quality_warnings",
      "active_bin_count",
      "max_bin_rms",
      "min_bin_rms",
      "first_active_bin",
      "last_active_bin",
      "audio_activity_warnings",
      "decoded_frame_count",
      "fps",
      "duration_estimate_ms",
      "processed_frame_count",
      "detection_success_count",
      "fallback_count",
      "failed_detection_count",
      "timestamp_count",
      "status",
    ];

    var lines = [csvColumns.join(",")];
    evaluationLog.forEach(function (row) {
      var lineValues = [
        row.attempt_number,
        row.timestamp,
        row.expected_phrase,
        row.alpha,
        row.tau_a,
        row.tau_v,
        row.beta_a,
        row.beta_v,
        row.audio_transcript,
        row.video_transcript,
        row.fused_transcript || row.transcript,
        row.pretrained_asr_enabled,
        row.pretrained_asr_status,
        row.pretrained_asr_backend,
        row.pretrained_asr_model,
        row.pretrained_asr_decode_mode,
        row.pretrained_asr_decode_options_used == null ? "" : JSON.stringify(row.pretrained_asr_decode_options_used),
        row.pretrained_asr_target_prompt_used,
        row.pretrained_asr_raw_transcript,
        row.pretrained_asr_transcript,
        row.pretrained_asr_basic_transcript,
        row.pretrained_asr_basic_raw_transcript,
        row.pretrained_asr_basic_decode_options_used == null ? "" : JSON.stringify(row.pretrained_asr_basic_decode_options_used),
        row.pretrained_asr_basic_timing_s,
        row.pretrained_asr_basic_CER,
        row.pretrained_asr_basic_WER,
        row.pretrained_asr_basic_similarity,
        row.pretrained_asr_target_transcript,
        row.pretrained_asr_target_raw_transcript,
        row.pretrained_asr_target_decode_options_used == null ? "" : JSON.stringify(row.pretrained_asr_target_decode_options_used),
        row.pretrained_asr_target_timing_s,
        row.pretrained_asr_target_CER,
        row.pretrained_asr_target_WER,
        row.pretrained_asr_target_similarity,
        row.pretrained_asr_CER,
        row.pretrained_asr_WER,
        row.pretrained_asr_similarity,
        row.pretrained_asr_timing_s,
        row.pretrained_asr_warning,
        row.assisted_target_match_similarity,
        row.target_aware_overmatch_risk,
        row.target_aware_overmatch_warning,
        row.best_unbiased_source,
        row.best_unbiased_transcript,
        row.best_unbiased_CER,
        row.best_unbiased_WER,
        row.best_unbiased_similarity,
        row.best_prompted_source,
        row.best_prompted_transcript,
        row.best_prompted_CER,
        row.best_prompted_WER,
        row.best_prompted_similarity,
        row.audio_CER != null ? row.audio_CER : row.audio_cer,
        row.audio_WER != null ? row.audio_WER : row.audio_wer,
        row.video_CER != null ? row.video_CER : row.video_cer,
        row.video_WER != null ? row.video_WER : row.video_wer,
        row.fused_CER != null ? row.fused_CER : row.fused_cer,
        row.fused_WER != null ? row.fused_WER : row.fused_wer,
        row.usable_lip_frame_ratio != null ? row.usable_lip_frame_ratio : row.usable_frame_ratio,
        row.detection_success_ratio,
        row.lip_tracking_quality_score,
        row.lip_motion_score,
        row.lip_active_frame_ratio,
        row.visual_effort_score,
        row.visual_effort_label,
        row.visual_effort_warning,
        row["timing.total_s"] != null ? row["timing.total_s"] : row.total_s,
        row.capture_duration_ms,
        row.audio_duration_ms,
        row.wav_size_bytes,
        row.webm_size_bytes,
        row.audio_capture_mode_requested,
        row.audio_capture_mode_effective,
        row.audio_capture_fallback_reason,
        row.audio_sample_rate_hz,
        row.audio_num_samples,
        row.audio_track_echo_cancellation,
        row.audio_track_noise_suppression,
        row.audio_track_auto_gain_control,
        row.audio_track_sample_rate,
        row.audio_track_channel_count,
        row.audio_track_device_id_masked,
        row.audio_pcm_duration_s,
        row.audio_pcm_min,
        row.audio_pcm_max,
        row.audio_pcm_mean,
        row.audio_pcm_rms,
        row.audio_pcm_peak_abs,
        row.audio_pcm_low_energy_threshold,
        row.audio_pcm_low_energy_percent,
        row.audio_pcm_near_clipping_threshold,
        row.audio_pcm_near_clipping_percent,
        row.audio_quality_status,
        row.audio_quality_warnings,
        row.active_bin_count,
        row.max_bin_rms,
        row.min_bin_rms,
        row.first_active_bin,
        row.last_active_bin,
        row.audio_activity_warnings,
        row.decoded_frame_count,
        row.fps,
        row.duration_estimate_ms,
        row.processed_frame_count,
        row.detection_success_count,
        row.fallback_count,
        row.failed_detection_count,
        row.timestamp_count,
        row.status,
      ];
      lines.push(lineValues.map(csvCell).join(","));
    });

    var timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    triggerBlobDownload(
      "synchronized_eval_log_" + timestamp + ".csv",
      "text/csv;charset=utf-8",
      lines.join("\n")
    );
  }, [evaluationLog]);

  const exportEvaluationLogAsJson = useCallback(function () {
    var timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    triggerBlobDownload(
      "synchronized_eval_log_" + timestamp + ".json",
      "application/json;charset=utf-8",
      JSON.stringify(evaluationLog, null, 2)
    );
  }, [evaluationLog]);

  const aggregateAlphaSummary = useMemo(function () {
    var EPS = 1e-9;
    var groupsByKey = {};

    function getRowMetric(row, lowerKey, upperKey) {
      if (!row || typeof row !== "object") return null;
      if (row[lowerKey] != null) return toFiniteNumber(row[lowerKey]);
      if (row[upperKey] != null) return toFiniteNumber(row[upperKey]);
      return null;
    }

    function computeMean(values) {
      if (!values.length) return null;
      var sum = values.reduce(function (acc, value) { return acc + value; }, 0);
      return sum / values.length;
    }

    function computeMin(values) {
      if (!values.length) return null;
      return Math.min.apply(null, values);
    }

    function computeMax(values) {
      if (!values.length) return null;
      return Math.max.apply(null, values);
    }

    evaluationLog.forEach(function (row) {
      var statusText = String(row && row.status != null ? row.status : "").toLowerCase();
      if (statusText !== "ok") return;

      var alphaValue = toFiniteNumber(row && row.alpha);
      if (alphaValue == null) return;

      var alphaKey = alphaValue.toFixed(6);
      if (!groupsByKey[alphaKey]) {
        groupsByKey[alphaKey] = {
          alpha: alphaValue,
          alpha_key: alphaKey,
          count: 0,
          fused_cer_values: [],
          fused_wer_values: [],
          audio_cer_values: [],
          video_cer_values: [],
          total_s_values: [],
        };
      }

      var group = groupsByKey[alphaKey];
      group.count += 1;

      var fusedCer = getRowMetric(row, "fused_cer", "fused_CER");
      if (fusedCer != null) group.fused_cer_values.push(fusedCer);

      var fusedWer = getRowMetric(row, "fused_wer", "fused_WER");
      if (fusedWer != null) group.fused_wer_values.push(fusedWer);

      var audioCer = getRowMetric(row, "audio_cer", "audio_CER");
      if (audioCer != null) group.audio_cer_values.push(audioCer);

      var videoCer = getRowMetric(row, "video_cer", "video_CER");
      if (videoCer != null) group.video_cer_values.push(videoCer);

      var totalS = row && row["timing.total_s"] != null
        ? toFiniteNumber(row["timing.total_s"])
        : toFiniteNumber(row && row.total_s);
      if (totalS != null) group.total_s_values.push(totalS);
    });

    var rows = Object.keys(groupsByKey)
      .map(function (key) {
        var group = groupsByKey[key];
        return {
          alpha: group.alpha,
          alpha_key: group.alpha_key,
          count: group.count,
          mean_fused_CER: computeMean(group.fused_cer_values),
          mean_fused_WER: computeMean(group.fused_wer_values),
          min_fused_CER: computeMin(group.fused_cer_values),
          max_fused_CER: computeMax(group.fused_cer_values),
          mean_audio_CER: computeMean(group.audio_cer_values),
          mean_video_CER: computeMean(group.video_cer_values),
          mean_total_s: computeMean(group.total_s_values),
        };
      })
      .sort(function (a, b) {
        return a.alpha - b.alpha;
      });

    var rowsWithMeanCer = rows.filter(function (row) {
      return typeof row.mean_fused_CER === "number" && isFinite(row.mean_fused_CER);
    });
    var rowsWithMeanWer = rows.filter(function (row) {
      return typeof row.mean_fused_WER === "number" && isFinite(row.mean_fused_WER);
    });

    var bestMeanFusedCer = null;
    rowsWithMeanCer.forEach(function (row) {
      if (bestMeanFusedCer == null || row.mean_fused_CER < bestMeanFusedCer) {
        bestMeanFusedCer = row.mean_fused_CER;
      }
    });

    var bestMeanFusedWer = null;
    rowsWithMeanWer.forEach(function (row) {
      if (bestMeanFusedWer == null || row.mean_fused_WER < bestMeanFusedWer) {
        bestMeanFusedWer = row.mean_fused_WER;
      }
    });

    var bestRowsByMeanFusedCer = rowsWithMeanCer.filter(function (row) {
      return bestMeanFusedCer != null && Math.abs(row.mean_fused_CER - bestMeanFusedCer) <= EPS;
    });
    var bestRowsByMeanFusedWer = rowsWithMeanWer.filter(function (row) {
      return bestMeanFusedWer != null && Math.abs(row.mean_fused_WER - bestMeanFusedWer) <= EPS;
    });

    var successfulRowCount = rows.reduce(function (acc, row) {
      return acc + row.count;
    }, 0);

    return {
      rows: rows,
      successful_row_count: successfulRowCount,
      grouped_alpha_count: rows.length,
      best_mean_fused_CER: bestMeanFusedCer,
      best_mean_fused_WER: bestMeanFusedWer,
      best_alphas_by_mean_fused_CER: bestRowsByMeanFusedCer.map(function (row) { return row.alpha; }),
      best_alphas_by_mean_fused_WER: bestRowsByMeanFusedWer.map(function (row) { return row.alpha; }),
    };
  }, [evaluationLog]);

  const exportAggregateSummaryAsCsv = useCallback(function () {
    var aggregateRows = aggregateAlphaSummary && Array.isArray(aggregateAlphaSummary.rows)
      ? aggregateAlphaSummary.rows
      : [];
    if (!aggregateRows.length) return;

    var csvColumns = [
      "alpha",
      "count",
      "mean_fused_CER",
      "mean_fused_WER",
      "min_fused_CER",
      "max_fused_CER",
      "mean_audio_CER",
      "mean_video_CER",
      "mean_total_s",
    ];
    var lines = [csvColumns.join(",")];
    aggregateRows.forEach(function (row) {
      var lineValues = [
        row.alpha,
        row.count,
        row.mean_fused_CER,
        row.mean_fused_WER,
        row.min_fused_CER,
        row.max_fused_CER,
        row.mean_audio_CER,
        row.mean_video_CER,
        row.mean_total_s,
      ];
      lines.push(lineValues.map(csvCell).join(","));
    });

    var timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    triggerBlobDownload(
      "synchronized_eval_aggregate_alpha_" + timestamp + ".csv",
      "text/csv;charset=utf-8",
      lines.join("\n")
    );
  }, [aggregateAlphaSummary]);

  const exportAggregateSummaryAsJson = useCallback(function () {
    var aggregateRows = aggregateAlphaSummary && Array.isArray(aggregateAlphaSummary.rows)
      ? aggregateAlphaSummary.rows
      : [];
    if (!aggregateRows.length) return;

    var exportRows = aggregateRows.map(function (row) {
      return {
        alpha: row.alpha,
        count: row.count,
        mean_fused_CER: row.mean_fused_CER,
        mean_fused_WER: row.mean_fused_WER,
        min_fused_CER: row.min_fused_CER,
        max_fused_CER: row.max_fused_CER,
        mean_audio_CER: row.mean_audio_CER,
        mean_video_CER: row.mean_video_CER,
        mean_total_s: row.mean_total_s,
      };
    });

    var timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    triggerBlobDownload(
      "synchronized_eval_aggregate_alpha_" + timestamp + ".json",
      "application/json;charset=utf-8",
      JSON.stringify(exportRows, null, 2)
    );
  }, [aggregateAlphaSummary]);

  const triggerImportEvaluationJsonDialog = useCallback(function () {
    if (!importEvaluationJsonInputRef.current) return;
    importEvaluationJsonInputRef.current.value = "";
    importEvaluationJsonInputRef.current.click();
  }, []);

  const importEvaluationJsonFiles = useCallback(async function (event) {
    var files = event && event.target && event.target.files
      ? Array.prototype.slice.call(event.target.files)
      : [];
    if (!files.length) return;

    var aggregateRejectMessage = "This looks like an aggregate export, please import row-level evaluation JSON.";
    var existingDedupeKeys = {};
    evaluationLog.forEach(function (row) {
      existingDedupeKeys[buildEvaluationRowDedupeKey(row)] = true;
    });

    var filesImported = 0;
    var rowsAdded = 0;
    var rowsSkippedDuplicates = 0;
    var rowsSkippedInvalid = 0;
    var errorMessages = [];
    var fileSummaries = [];
    var rowsToMerge = [];

    for (var fileIdx = 0; fileIdx < files.length; fileIdx++) {
      var file = files[fileIdx];
      var fileName = file && file.name ? file.name : "unnamed.json";
      var parsed = null;
      var jsonText = "";
      var fileAdded = 0;
      var fileDuplicates = 0;
      var fileInvalid = 0;

      try {
        jsonText = await file.text();
      } catch (readErr) {
        errorMessages.push(fileName + ": could not read file.");
        continue;
      }

      try {
        parsed = JSON.parse(jsonText);
      } catch (parseErr) {
        errorMessages.push(fileName + ": invalid JSON.");
        continue;
      }

      if (!Array.isArray(parsed)) {
        errorMessages.push(fileName + ": JSON root must be an array of row objects.");
        continue;
      }

      if (looksLikeAggregateExportRows(parsed)) {
        errorMessages.push(fileName + ": " + aggregateRejectMessage);
        continue;
      }

      for (var rowIdx = 0; rowIdx < parsed.length; rowIdx++) {
        var candidateRow = parsed[rowIdx];
        if (!isImportableEvaluationRow(candidateRow)) {
          fileInvalid += 1;
          rowsSkippedInvalid += 1;
          continue;
        }

        var importedRow = Object.assign({}, candidateRow, {
          imported: true,
          source: "imported",
        });
        if (importedRow.status == null) {
          var hasFusedCer = toFiniteNumber(importedRow.fused_cer) != null || toFiniteNumber(importedRow.fused_CER) != null;
          var hasFusedWer = toFiniteNumber(importedRow.fused_wer) != null || toFiniteNumber(importedRow.fused_WER) != null;
          importedRow.status = (hasFusedCer || hasFusedWer) ? "ok" : "imported";
        }

        var dedupeKey = buildEvaluationRowDedupeKey(importedRow);
        if (existingDedupeKeys[dedupeKey]) {
          fileDuplicates += 1;
          rowsSkippedDuplicates += 1;
          continue;
        }

        existingDedupeKeys[dedupeKey] = true;
        rowsToMerge.push(importedRow);
        fileAdded += 1;
        rowsAdded += 1;
      }

      if (fileAdded > 0 || fileDuplicates > 0) {
        filesImported += 1;
        fileSummaries.push(
          fileName +
            ": added " +
            String(fileAdded) +
            ", duplicates " +
            String(fileDuplicates) +
            ", invalid " +
            String(fileInvalid) +
            "."
        );
      } else {
        errorMessages.push(fileName + ": no importable row-level evaluation rows found.");
      }
    }

    if (rowsToMerge.length > 0) {
      var nowIso = new Date().toISOString();
      var rowsPreparedForLog = rowsToMerge.map(function (row) {
        var mergedRow = Object.assign({}, row);
        mergedRow.attempt_number = evalAttemptCounterRef.current++;
        if (mergedRow.timestamp == null) {
          mergedRow.timestamp = nowIso;
        }
        return mergedRow;
      });
      setEvaluationLog(function (prev) {
        return prev.concat(rowsPreparedForLog);
      });
    }

    var statusLevel = "success";
    if (rowsAdded === 0) {
      statusLevel = "error";
    } else if (errorMessages.length > 0 || rowsSkippedDuplicates > 0 || rowsSkippedInvalid > 0) {
      statusLevel = "warning";
    }

    var statusMessage = (
      "Imported " +
      String(filesImported) +
      "/" +
      String(files.length) +
      " file(s); added " +
      String(rowsAdded) +
      " row(s); skipped " +
      String(rowsSkippedDuplicates) +
      " duplicate(s), " +
      String(rowsSkippedInvalid) +
      " invalid row(s)."
    );

    setImportStatus({
      level: statusLevel,
      message: statusMessage,
      files_selected: files.length,
      files_imported: filesImported,
      rows_added: rowsAdded,
      rows_skipped_duplicates: rowsSkippedDuplicates,
      rows_skipped_invalid: rowsSkippedInvalid,
      file_summaries: fileSummaries,
      errors: errorMessages,
    });

    if (event && event.target) {
      event.target.value = "";
    }
  }, [evaluationLog]);

  useEffect(function () {
    return function cleanupOnUnmount() {
      captureActiveRef.current = false;
      transitionLockRef.current = false;
      clearTimer();
      clearAutoStopTimer();

      try {
        if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
          mediaRecorderRef.current.stop();
        }
      } catch (err) {
        console.warn("Synchronized capture MediaRecorder cleanup warning:", err);
      }
      mediaRecorderRef.current = null;

      cleanupAudioGraph();
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(function (track) { track.stop(); });
        streamRef.current = null;
      }
      if (audioContextRef.current) {
        audioContextRef.current.close().catch(function () {});
        audioContextRef.current = null;
      }
    };
  }, []);

  var uploadWarnings = uploadResult && Array.isArray(uploadResult.warnings)
    ? uploadResult.warnings
    : [];
  var backendAudioDiag = uploadResult && uploadResult.audio ? uploadResult.audio : null;
  var backendAudioQuality = backendAudioDiag && backendAudioDiag.audio_quality
    ? backendAudioDiag.audio_quality
    : null;
  var videoDiag = uploadResult && uploadResult.video ? uploadResult.video : null;
  var activeFusionParams = uploadResult && uploadResult.accepted_fusion_params
    ? uploadResult.accepted_fusion_params
    : lastUsedFusionParams;
  var localAudioQuality = localDiag && localDiag.audio_quality ? localDiag.audio_quality : null;
  var localAudioTrackSettings = localDiag && localDiag.audio_track_settings ? localDiag.audio_track_settings : null;
  var localAudioActivityTimeline = localDiag && localDiag.audio_activity_timeline ? localDiag.audio_activity_timeline : null;
  var localAudioActivityBins = localAudioActivityTimeline && Array.isArray(localAudioActivityTimeline.bins)
    ? localAudioActivityTimeline.bins
    : [];
  var requestedTrackChannelCount = (
    localDiag &&
    localDiag.audio_constraints_requested &&
    typeof localDiag.audio_constraints_requested === "object"
  )
    ? toFiniteNumber(localDiag.audio_constraints_requested.channelCount)
    : null;
  var actualTrackChannelCount = localAudioTrackSettings && localAudioTrackSettings.audio_track_channel_count != null
    ? toFiniteNumber(localAudioTrackSettings.audio_track_channel_count)
    : null;
  var hasTrackChannelCountMismatch = (
    requestedTrackChannelCount != null &&
    actualTrackChannelCount != null &&
    requestedTrackChannelCount !== actualTrackChannelCount
  );
  var localAudioQualityStatus = localAudioQuality && localAudioQuality.status
    ? localAudioQuality.status
    : "n/a";
  var backendAudioQualityStatus = backendAudioQuality
    ? classifyAudioQualityStatus(backendAudioQuality)
    : "n/a";
  var demoAudioQualityStatus = localAudioQuality && localAudioQuality.status
    ? localAudioQuality.status
    : backendAudioQualityStatus;
  var demoVisualEffort = lastEvaluation && lastEvaluation.visual_effort
    ? lastEvaluation.visual_effort
    : null;
  var demoLipTrackingScore = demoVisualEffort
    ? demoVisualEffort.lip_tracking_quality_score
    : null;
  var demoVisualEffortScore = demoVisualEffort
    ? demoVisualEffort.visual_effort_score
    : null;
  var demoVisualEffortLabel = demoVisualEffort && demoVisualEffort.visual_effort_label
    ? demoVisualEffort.visual_effort_label
    : "n/a";
  var demoFreeAsr = (
    lastEvaluation &&
    lastEvaluation.prompted_scoring &&
    lastEvaluation.prompted_scoring.sources
  )
    ? lastEvaluation.prompted_scoring.sources.pretrained_asr_basic
    : null;
  var demoTargetAsr = (
    lastEvaluation &&
    lastEvaluation.prompted_scoring &&
    lastEvaluation.prompted_scoring.sources
  )
    ? lastEvaluation.prompted_scoring.sources.pretrained_asr_target
    : null;
  var demoBestUnbiased = (
    lastEvaluation &&
    lastEvaluation.prompted_scoring &&
    lastEvaluation.prompted_scoring.best_unbiased
  )
    ? lastEvaluation.prompted_scoring.best_unbiased
    : null;
  var demoBestUnbiasedSimilarity = demoBestUnbiased
    ? demoBestUnbiased.similarity
    : null;
  var hasVisualComponentForPracticeScore = (
    demoBestUnbiasedSimilarity != null &&
    demoVisualEffortScore != null &&
    demoLipTrackingScore != null &&
    demoLipTrackingScore >= 0.5
  );
  var practiceFeedbackScore = hasVisualComponentForPracticeScore
    ? (0.70 * demoBestUnbiasedSimilarity + 0.30 * demoVisualEffortScore)
    : demoBestUnbiasedSimilarity;
  var practiceFeedbackScoreWarning = hasVisualComponentForPracticeScore
    ? null
    : "Visual effort was missing or lip tracking quality was low, so Practice Feedback Score falls back to audio recognition only.";
  var localAudioQualityWarnings = localAudioQuality && Array.isArray(localAudioQuality.warning_messages)
    ? localAudioQuality.warning_messages
    : [];
  var localAudioActivityWarnings = localAudioActivityTimeline && Array.isArray(localAudioActivityTimeline.warning_messages)
    ? localAudioActivityTimeline.warning_messages
    : [];
  var aggregateRows = aggregateAlphaSummary && Array.isArray(aggregateAlphaSummary.rows)
    ? aggregateAlphaSummary.rows
    : [];
  var aggregateBestCerKeySet = {};
  var aggregateBestWerKeySet = {};
  (aggregateAlphaSummary.best_alphas_by_mean_fused_CER || []).forEach(function (alphaValue) {
    var numericAlpha = toFiniteNumber(alphaValue);
    if (numericAlpha == null) return;
    aggregateBestCerKeySet[numericAlpha.toFixed(6)] = true;
  });
  (aggregateAlphaSummary.best_alphas_by_mean_fused_WER || []).forEach(function (alphaValue) {
    var numericAlpha = toFiniteNumber(alphaValue);
    if (numericAlpha == null) return;
    aggregateBestWerKeySet[numericAlpha.toFixed(6)] = true;
  });
  var promptedCandidateRows = (
    lastEvaluation &&
    lastEvaluation.prompted_scoring &&
    Array.isArray(lastEvaluation.prompted_scoring.ordered_sources)
  )
    ? lastEvaluation.prompted_scoring.ordered_sources
    : [];
  var bestSourceKey = demoBestUnbiased ? demoBestUnbiased.source : null;
  var practiceScoreWidth = typeof practiceFeedbackScore === "number" && isFinite(practiceFeedbackScore)
    ? String(Math.max(0, Math.min(100, practiceFeedbackScore * 100))) + "%"
    : "0%";
  var bestTranscriptText = demoBestUnbiased
    ? String(demoBestUnbiased.transcript_raw || "")
    : "";
  var bestSourceLabel = demoBestUnbiased
    ? String(demoBestUnbiased.label || demoBestUnbiased.source || "n/a")
    : "n/a";
  var bestCerText = demoBestUnbiased ? formatMetricNumber(demoBestUnbiased.cer, 4) : "n/a";
  var bestWerText = demoBestUnbiased ? formatMetricNumber(demoBestUnbiased.wer, 4) : "n/a";
  var lipUsableRatio = lastEvaluation ? lastEvaluation.usable_lip_frame_ratio : null;
  var lipDetectionRatio = lastEvaluation ? lastEvaluation.detection_success_ratio : null;
  var audioGuidance = buildAudioQualityGuidance(demoAudioQualityStatus);
  var successfulEvaluationRows = evaluationLog.filter(function (row) {
    return row && String(row.status || "").toLowerCase() === "ok";
  });
  var progressRows = successfulEvaluationRows.length ? successfulEvaluationRows : evaluationLog;
  function readRowNumber(row, keys) {
    for (var idx = 0; idx < keys.length; idx++) {
      var value = toFiniteNumber(row && row[keys[idx]]);
      if (value != null) return value;
    }
    return null;
  }
  function averageRowNumber(rows, keys) {
    var total = 0;
    var count = 0;
    rows.forEach(function (row) {
      var value = readRowNumber(row, keys);
      if (value == null) return;
      total += value;
      count += 1;
    });
    return count ? total / count : null;
  }
  var progressAttemptsCompleted = evaluationLog.length;
  var progressBestScore = null;
  var progressBestSourceCounts = {};
  progressRows.forEach(function (row) {
    var similarityValue = readRowNumber(row, ["best_unbiased_similarity", "best_prompted_similarity", "pretrained_asr_basic_similarity"]);
    if (similarityValue != null && (progressBestScore == null || similarityValue > progressBestScore)) {
      progressBestScore = similarityValue;
    }
    var sourceKey = row && (row.best_unbiased_source || row.best_prompted_source);
    if (sourceKey) {
      var sourceText = String(sourceKey);
      progressBestSourceCounts[sourceText] = (progressBestSourceCounts[sourceText] || 0) + 1;
    }
  });
  var progressAverageSimilarity = averageRowNumber(progressRows, ["best_unbiased_similarity", "best_prompted_similarity", "pretrained_asr_basic_similarity"]);
  var progressAverageCer = averageRowNumber(progressRows, ["best_unbiased_CER", "best_prompted_CER", "fused_cer", "cer"]);
  var progressAverageWer = averageRowNumber(progressRows, ["best_unbiased_WER", "best_prompted_WER", "fused_wer", "wer"]);
  var latestProgressRow = evaluationLog.length ? evaluationLog[evaluationLog.length - 1] : null;
  var latestProgressScore = latestProgressRow
    ? readRowNumber(latestProgressRow, ["best_unbiased_similarity", "best_prompted_similarity", "pretrained_asr_basic_similarity"])
    : null;
  var bestSourcePerformed = "n/a";
  Object.keys(progressBestSourceCounts).forEach(function (sourceKey) {
    if (
      bestSourcePerformed === "n/a" ||
      progressBestSourceCounts[sourceKey] > progressBestSourceCounts[bestSourcePerformed]
    ) {
      bestSourcePerformed = sourceKey;
    }
  });
  function formatBestSourceForDisplay(sourceKey) {
    if (!sourceKey || sourceKey === "n/a") return "n/a";
    if (sourceKey === "video") return "video";
    if (sourceKey === "fused") return "fused";
    if (sourceKey === "pretrained_asr_basic" || sourceKey === "pretrained_asr_target" || sourceKey === "pretrained_asr") {
      return "pretrained ASR";
    }
    if (sourceKey === "ctc_audio") return "audio";
    return String(sourceKey).replace(/_/g, " ");
  }
  var phraseHistoryRows = evaluationLog.slice(Math.max(0, evaluationLog.length - 8)).reverse();

  return (
    <div className="revoice-light w-full">
      <section className="rv-page-card rv-hero rounded-3xl p-6 md:p-8 w-full">
        <div className="flex flex-col gap-5 md:flex-row md:items-start md:justify-between">
          <div>
            <div className="text-[11px] uppercase tracking-[0.18em] text-sky-700 font-bold">Prompted speech practice</div>
            <h2 className="mt-2 text-4xl font-extrabold text-slate-950">Revoice</h2>
            <p className="mt-2 text-base text-slate-600 max-w-2xl">
              Multimodal speech-practice scoring using audio and lip movement
            </p>
          </div>
          <div className="flex flex-wrap gap-2 md:justify-end">
            <span className="rv-chip">Prompted Practice</span>
            <span className="rv-chip">Audio + Video</span>
            <span className="rv-chip">Local ASR</span>
            <span className="rv-chip">Not clinical diagnosis</span>
          </div>
        </div>
      </section>

      <section className="mt-5 grid grid-cols-1 lg:grid-cols-[1.15fr_0.85fr] gap-5">
        <div className="rv-card rounded-3xl p-5">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h3 className="text-xl font-bold text-slate-950">Practice</h3>
              <p className="mt-1 text-sm text-slate-600">Read the phrase aloud when recording starts.</p>
            </div>
            {isCapturing && (
              <span className="rounded-full bg-red-50 border border-red-200 px-3 py-1 text-xs font-bold text-red-700">
                REC {elapsedSeconds.toFixed(1)}s
              </span>
            )}
          </div>

          <label className="mt-5 block text-xs font-bold text-slate-600 uppercase tracking-[0.12em]">
            Expected phrase
          </label>
          <input
            type="text"
            value={expectedPhrase}
            onChange={function (event) { setExpectedPhrase(event.target.value); }}
            placeholder="Enter the phrase to practice"
            className="mt-2 w-full rounded-2xl border px-4 py-3 text-base"
          />

          <div className="mt-5 rounded-2xl border border-sky-100 bg-sky-50/60 p-4">
            <div className="text-sm font-semibold text-slate-800">Recorded attempt video</div>
            <p className="mt-1 text-sm text-slate-600">
              Select a short video with both voice and visible lips, then run the same multimodal analysis route.
            </p>
            <div className="mt-3 flex flex-wrap gap-3 items-center">
              <input
                type="file"
                accept="video/webm,video/mp4,video/quicktime,.webm,.mp4,.mov,.mkv"
                onChange={onRecordedVideoFileChange}
                disabled={isCapturing || isTransitioning || isUploading || isRecordedVideoUploading || isAlphaSweepRunning}
                className="text-sm text-slate-600 file:mr-3 file:px-4 file:py-2 file:rounded-xl file:border-0 file:bg-white file:text-slate-700 hover:file:bg-slate-50"
              />
              <button
                onClick={runRecordedVideoUpload}
                disabled={!recordedVideoFile || isCapturing || isTransitioning || isUploading || isRecordedVideoUploading || isAlphaSweepRunning}
                className={
                  "px-5 py-2.5 rounded-2xl font-bold text-sm transition-colors " +
                  (!recordedVideoFile || isCapturing || isTransitioning || isUploading || isRecordedVideoUploading || isAlphaSweepRunning
                    ? "rv-disabled"
                    : "rv-primary-btn")
                }
              >
                {isRecordedVideoUploading ? "Running analysis..." : "Run Practice Analysis"}
              </button>
            </div>
            <div className="mt-2 text-xs text-slate-500">
              Selected video: {recordedVideoFile ? (recordedVideoFile.name + " | " + String(recordedVideoFile.size) + " bytes") : "none"}
            </div>
            <div className="mt-1 text-[11px] text-slate-500">Debug label: Run Recorded Video Upload</div>
          </div>

          <div className="mt-5 rounded-2xl border border-slate-200 bg-white p-4">
            <div className="text-sm font-semibold text-slate-800">Live synchronized capture</div>
            <div className="mt-3 relative overflow-hidden rounded-2xl rv-video-frame aspect-video border border-slate-200">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="w-full h-full object-cover"
              />
              {!cameraReady && (
                <div className="absolute inset-0 flex items-center justify-center text-slate-500 text-sm bg-slate-100">
                  Camera standby
                </div>
              )}
              {isCapturing && (
                <div className="absolute top-3 right-3 flex items-center gap-2 bg-red-600 rounded-full px-3 py-1 text-xs font-bold text-white">
                  <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
                  REC {elapsedSeconds.toFixed(1)}s
                </div>
              )}
            </div>

            <div className="mt-4 flex flex-wrap gap-3 items-center">
              <button
                onClick={startSynchronizedCapture}
                disabled={isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
                className={
                  "px-4 py-2 rounded-xl font-bold text-sm transition-colors " +
                  (isCapturing || isTransitioning || isUploading || isAlphaSweepRunning
                    ? "rv-disabled"
                    : "rv-primary-btn")
                }
              >
                Start Capture
              </button>
              <button
                onClick={stopSynchronizedCapture}
                disabled={!isCapturing || isTransitioning}
                className={
                  "px-4 py-2 rounded-xl font-bold text-sm transition-colors " +
                  (!isCapturing || isTransitioning
                    ? "rv-disabled"
                    : "rv-danger-btn")
                }
              >
                Stop Capture
              </button>
              <button
                onClick={runSynchronizedMultimodalUpload}
                disabled={!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
                className={
                  "px-4 py-2 rounded-xl font-bold text-sm transition-colors " +
                  (!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning
                    ? "rv-disabled"
                    : "rv-primary-btn")
                }
              >
                {isUploading ? "Uploading..." : "Run Practice Analysis"}
              </button>
            </div>

            <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-3">
              <label className="inline-flex items-center gap-2 text-sm text-slate-700">
                <input
                  type="checkbox"
                  checked={autoStopAtThreeSeconds}
                  onChange={function (event) { setAutoStopAtThreeSeconds(!!event.target.checked); }}
                  disabled={isCapturing || isTransitioning}
                />
                Auto-stop at 3.0 seconds
              </label>
              <label className="text-sm text-slate-700">
                <span className="block text-xs font-bold uppercase tracking-[0.1em] text-slate-500">Audio capture mode</span>
                <select
                  value={audioCaptureMode}
                  onChange={function (event) { setAudioCaptureMode(String(event.target.value || "browser_default")); }}
                  disabled={isCapturing || isTransitioning}
                  className="mt-1 w-full rounded-xl border px-3 py-2 text-sm"
                >
                  <option value="browser_default">Browser default</option>
                  <option value="raw_mic_no_processing">Raw mic / no processing</option>
                </select>
              </label>
            </div>

            <label className="mt-4 flex items-start gap-2 text-sm text-slate-700">
              <input
                type="checkbox"
                checked={enablePretrainedAsr}
                onChange={function (event) { setEnablePretrainedAsr(!!event.target.checked); }}
                disabled={isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
                className="mt-1"
              />
              <span>
                <span className="font-bold">Run prompted pretrained ASR scoring</span>
                <span className="ml-2 rounded-full bg-sky-50 border border-sky-200 px-2 py-0.5 text-[11px] font-bold text-sky-700">recommended</span>
                <span className="block mt-1 text-slate-500">Adds a local faster-whisper scoring branch without replacing CTC fusion.</span>
              </span>
            </label>
            <div className="mt-2 text-[11px] text-slate-500">Debug labels preserved: Start Synchronized Capture, Stop Synchronized Capture, Run Synchronized Multimodal Upload.</div>
          </div>
        </div>

        <div className="flex flex-col gap-5">
          <div className="rv-card rounded-3xl p-5">
            <h3 className="text-lg font-bold text-slate-950">Capture Status</h3>
            <div className="mt-4 grid grid-cols-2 gap-3 text-sm">
              <div className="rv-soft-card rounded-2xl p-3">
                <div className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">Camera / mic</div>
                <div className="mt-1 font-semibold">{cameraReady ? "Ready" : "Standby"}</div>
              </div>
              <div className="rv-soft-card rounded-2xl p-3">
                <div className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">Mode</div>
                <div className="mt-1 font-semibold">{getAudioCaptureModeLabel(audioCaptureMode)}</div>
              </div>
              <div className="rv-soft-card rounded-2xl p-3">
                <div className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">WAV</div>
                <div className="mt-1 font-semibold">{wavBlob ? (wavBlob.size + " bytes") : "missing"}</div>
              </div>
              <div className="rv-soft-card rounded-2xl p-3">
                <div className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">WebM</div>
                <div className="mt-1 font-semibold">{webmBlob ? (webmBlob.size + " bytes") : "missing"}</div>
              </div>
            </div>
            <div className="mt-4 flex flex-wrap gap-2 items-center">
              <span className={"text-xs font-bold px-3 py-1.5 rounded-full " + getAudioQualityBadgeClassName(demoAudioQualityStatus)}>
                {String(demoAudioQualityStatus)}
              </span>
              <span className="text-sm rv-guidance">{audioGuidance}</span>
            </div>
            <div className="mt-4 flex flex-wrap gap-2">
              <button
                onClick={downloadLatestWavBlob}
                disabled={!wavBlob}
                className={"px-3 py-2 rounded-xl font-bold text-xs " + (!wavBlob ? "rv-disabled" : "rv-secondary-btn")}
              >
                Download latest WAV
              </button>
              <button
                onClick={downloadLatestWebmBlob}
                disabled={!webmBlob}
                className={"px-3 py-2 rounded-xl font-bold text-xs " + (!webmBlob ? "rv-disabled" : "rv-secondary-btn")}
              >
                Download latest WebM
              </button>
            </div>
          </div>

          <div className="rv-card rounded-3xl p-5">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-lg font-bold text-slate-950">Practice Score</h3>
                <p className="mt-1 text-sm text-slate-600">Practice score is an engineering similarity metric, not a clinical assessment.</p>
              </div>
              <div className="text-3xl font-extrabold text-sky-700">{formatPercent(practiceFeedbackScore, 0)}</div>
            </div>
            <div className="mt-4 rv-score-track">
              <div className="rv-score-fill" style={{ width: practiceScoreWidth }} />
            </div>
            {lastEvaluation ? (
              <div className="mt-4 space-y-2 text-sm">
                <div><span className="font-bold">Expected phrase:</span> {String(lastEvaluation.expected_phrase_raw)}</div>
                <div><span className="font-bold">Best prompted transcript:</span> {bestTranscriptText || "n/a"}</div>
                <div><span className="font-bold">Best source:</span> {bestSourceLabel}</div>
                <div><span className="font-bold">Similarity:</span> {formatPercent(demoBestUnbiasedSimilarity, 1)} | <span className="font-bold">CER:</span> {bestCerText} | <span className="font-bold">WER:</span> {bestWerText}</div>
                {practiceFeedbackScoreWarning && (
                  <div className="rounded-xl bg-amber-50 border border-amber-200 p-3 text-amber-800">{practiceFeedbackScoreWarning}</div>
                )}
              </div>
            ) : (
              <div className="mt-4 rounded-2xl bg-slate-50 border border-slate-200 p-4 text-sm text-slate-600">
                Record and run analysis to see your practice score.
              </div>
            )}
          </div>
        </div>
      </section>

      {uploadResult && uploadResult.status === "ok" && lastEvaluation && (
        <details className="mt-4 rounded-xl bg-emerald-500/10 border border-emerald-400/30 p-3 text-xs text-emerald-100">
          <summary className="cursor-pointer font-semibold">Advanced Diagnostics: Local Evaluation Metrics</summary>
          <div className="mt-3">
          <div className="font-semibold mb-2">Local Evaluation Metrics</div>
          <div>expected_phrase: {String(lastEvaluation.expected_phrase_raw)}</div>
          <div>audio_transcript: {String(lastEvaluation.audio.transcript_raw)}</div>
          <div>video_transcript: {String(lastEvaluation.video.transcript_raw)}</div>
          <div>fused_transcript: {String(lastEvaluation.fused.transcript_raw)}</div>
          <div>predicted_transcript: {String(lastEvaluation.predicted_transcript_raw)}</div>
          <div>normalized_expected_phrase: {String(lastEvaluation.normalized_expected_phrase)}</div>
          <div>normalized_audio_transcript: {String(lastEvaluation.audio.normalized_transcript)}</div>
          <div>normalized_video_transcript: {String(lastEvaluation.video.normalized_transcript)}</div>
          <div>normalized_fused_transcript: {String(lastEvaluation.fused.normalized_transcript)}</div>
          <div>audio_CER: {formatMetricNumber(lastEvaluation.audio.cer, 4)}</div>
          <div>audio_WER: {formatMetricNumber(lastEvaluation.audio.wer, 4)}</div>
          <div>video_CER: {formatMetricNumber(lastEvaluation.video.cer, 4)}</div>
          <div>video_WER: {formatMetricNumber(lastEvaluation.video.wer, 4)}</div>
          <div>fused_CER: {formatMetricNumber(lastEvaluation.fused.cer, 4)}</div>
          <div>fused_WER: {formatMetricNumber(lastEvaluation.fused.wer, 4)}</div>
          <div>CER (fused): {formatMetricNumber(lastEvaluation.cer, 4)}</div>
          <div>WER (fused): {formatMetricNumber(lastEvaluation.wer, 4)}</div>
          <div>fusion_params: {lastEvaluation.used_fusion_params ? JSON.stringify(lastEvaluation.used_fusion_params) : "none"}</div>
          <div>usable_lip_frame_ratio: {formatMetricNumber(lastEvaluation.usable_lip_frame_ratio, 4)}</div>
          <div>detection_success_ratio: {formatMetricNumber(lastEvaluation.detection_success_ratio, 4)}</div>
          <div>lip_tracking_quality_score: {formatMetricNumber(lastEvaluation.visual_effort && lastEvaluation.visual_effort.lip_tracking_quality_score, 4)}</div>
          <div>lip_motion_score: {formatMetricNumber(lastEvaluation.visual_effort && lastEvaluation.visual_effort.lip_motion_score, 4)}</div>
          <div>lip_active_frame_ratio: {formatMetricNumber(lastEvaluation.visual_effort && lastEvaluation.visual_effort.lip_active_frame_ratio, 4)}</div>
          <div>visual_effort_score: {formatMetricNumber(lastEvaluation.visual_effort && lastEvaluation.visual_effort.visual_effort_score, 4)}</div>
          <div>visual_effort_label: {String((lastEvaluation.visual_effort && lastEvaluation.visual_effort.visual_effort_label) || "")}</div>
          <div>timing.total_s: {formatMetricNumber(lastEvaluation.total_s, 4)}</div>
          <div>warnings: {lastEvaluation.warnings.length ? JSON.stringify(lastEvaluation.warnings) : "[]"}</div>
          </div>
        </details>
      )}

      <section className="mt-5 grid grid-cols-1 lg:grid-cols-[1.1fr_0.9fr] gap-5">
        <div className="rv-card rounded-3xl p-5">
          <h3 className="text-lg font-bold text-slate-950">Candidate Transcripts</h3>
          <p className="mt-1 text-sm text-slate-600">Raw transcript candidates remain visible so audio, lip/video, fused CTC, and prompted ASR can be compared.</p>
          {promptedCandidateRows.length > 0 ? (
            <div className="mt-4 overflow-x-auto">
              <table className="min-w-full text-left text-sm border-collapse">
                <thead>
                  <tr>
                    <th className="pr-4 pb-2">Source</th>
                    <th className="pr-4 pb-2">Transcript</th>
                    <th className="pr-4 pb-2">Similarity</th>
                    <th className="pr-4 pb-2">CER</th>
                    <th className="pr-4 pb-2">WER</th>
                  </tr>
                </thead>
                <tbody>
                  {promptedCandidateRows.map(function (candidate) {
                    var isBestCandidate = candidate.source === bestSourceKey;
                    return (
                      <tr key={"candidate_card_" + candidate.source} className={"border-t " + (isBestCandidate ? "bg-sky-50" : "")}>
                        <td className="pr-4 py-3 font-semibold whitespace-nowrap">
                          {candidate.label}
                          {isBestCandidate && <span className="ml-2 rounded-full bg-sky-100 px-2 py-0.5 text-[10px] font-bold text-sky-700">best</span>}
                        </td>
                        <td className="pr-4 py-3">{String(candidate.transcript_raw || "") || "n/a"}</td>
                        <td className="pr-4 py-3">{formatPercent(candidate.similarity, 1)}</td>
                        <td className="pr-4 py-3">{formatMetricNumber(candidate.cer, 4)}</td>
                        <td className="pr-4 py-3">{formatMetricNumber(candidate.wer, 4)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="mt-4 rounded-2xl bg-slate-50 border border-slate-200 p-4 text-sm text-slate-600">
              Candidate transcripts will appear after analysis.
            </div>
          )}
        </div>

        <div className="rv-card rounded-3xl p-5">
          <h3 className="text-lg font-bold text-slate-950">Lip / Video Signal</h3>
          <p className="mt-1 text-sm text-slate-600">
            Lip movement is part of the multimodal analysis. These values show whether the face/lip stream was usable.
          </p>
          <div className="mt-4 grid grid-cols-2 gap-3">
            <div className="rv-soft-card rounded-2xl p-4">
              <div className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">Usable lip frames</div>
              <div className="mt-2 text-2xl font-extrabold text-sky-700">{formatPercent(lipUsableRatio, 1)}</div>
            </div>
            <div className="rv-soft-card rounded-2xl p-4">
              <div className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">Detection success</div>
              <div className="mt-2 text-2xl font-extrabold text-sky-700">{formatPercent(lipDetectionRatio, 1)}</div>
            </div>
            <div className="rv-soft-card rounded-2xl p-4">
              <div className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">Visual effort</div>
              <div className="mt-2 text-2xl font-extrabold text-sky-700">{formatPercent(demoVisualEffortScore, 1)}</div>
            </div>
            <div className="rv-soft-card rounded-2xl p-4">
              <div className="text-xs font-bold uppercase tracking-[0.1em] text-slate-500">Label</div>
              <div className="mt-2 text-2xl font-extrabold text-slate-800">{String(demoVisualEffortLabel)}</div>
            </div>
          </div>
          {demoVisualEffort && demoVisualEffort.visual_effort_warning && (
            <div className="mt-4 rounded-xl bg-amber-50 border border-amber-200 p-3 text-sm text-amber-800">
              {String(demoVisualEffort.visual_effort_warning)}
            </div>
          )}
        </div>
      </section>

      <section className="mt-5 rv-card rounded-3xl p-5 w-full">
        <div className="flex flex-col gap-1 md:flex-row md:items-end md:justify-between">
          <div>
            <h3 className="text-lg font-bold text-slate-950">Progress / Statistics</h3>
            <p className="mt-1 text-sm text-slate-600">Session-level practice summary from completed local evaluation rows.</p>
          </div>
          <div className="text-sm font-bold text-sky-700">
            Best source: {formatBestSourceForDisplay(bestSourcePerformed)}
          </div>
        </div>

        <div className="mt-4 grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-3">
          <div className="rv-soft-card rounded-2xl p-3">
            <div className="text-[11px] font-bold uppercase tracking-[0.1em] text-slate-500">Attempts</div>
            <div className="rv-stat-value mt-2">{String(progressAttemptsCompleted)}</div>
          </div>
          <div className="rv-soft-card rounded-2xl p-3">
            <div className="text-[11px] font-bold uppercase tracking-[0.1em] text-slate-500">Best score</div>
            <div className="rv-stat-value mt-2">{formatPercent(progressBestScore, 0)}</div>
          </div>
          <div className="rv-soft-card rounded-2xl p-3">
            <div className="text-[11px] font-bold uppercase tracking-[0.1em] text-slate-500">Avg similarity</div>
            <div className="rv-stat-value mt-2">{formatPercent(progressAverageSimilarity, 0)}</div>
          </div>
          <div className="rv-soft-card rounded-2xl p-3">
            <div className="text-[11px] font-bold uppercase tracking-[0.1em] text-slate-500">Avg CER</div>
            <div className="rv-stat-value mt-2">{formatMetricNumber(progressAverageCer, 3)}</div>
          </div>
          <div className="rv-soft-card rounded-2xl p-3">
            <div className="text-[11px] font-bold uppercase tracking-[0.1em] text-slate-500">Avg WER</div>
            <div className="rv-stat-value mt-2">{formatMetricNumber(progressAverageWer, 3)}</div>
          </div>
          <div className="rv-soft-card rounded-2xl p-3">
            <div className="text-[11px] font-bold uppercase tracking-[0.1em] text-slate-500">Latest score</div>
            <div className="rv-stat-value mt-2">{formatPercent(latestProgressScore, 0)}</div>
          </div>
          <div className="rv-soft-card rounded-2xl p-3">
            <div className="text-[11px] font-bold uppercase tracking-[0.1em] text-slate-500">Best source</div>
            <div className="mt-2 text-base font-extrabold text-slate-900">{formatBestSourceForDisplay(bestSourcePerformed)}</div>
          </div>
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="min-w-full text-left text-sm border-collapse">
            <thead>
              <tr>
                <th className="pr-4 pb-2">Attempt</th>
                <th className="pr-4 pb-2">Phrase</th>
                <th className="pr-4 pb-2">Latest/best source</th>
                <th className="pr-4 pb-2">Similarity</th>
                <th className="pr-4 pb-2">CER</th>
                <th className="pr-4 pb-2">WER</th>
                <th className="pr-4 pb-2">Status</th>
              </tr>
            </thead>
            <tbody>
              {phraseHistoryRows.length > 0 ? (
                phraseHistoryRows.map(function (row) {
                  var rowSimilarity = readRowNumber(row, ["best_unbiased_similarity", "best_prompted_similarity", "pretrained_asr_basic_similarity"]);
                  var rowCer = readRowNumber(row, ["best_unbiased_CER", "best_prompted_CER", "fused_cer", "cer"]);
                  var rowWer = readRowNumber(row, ["best_unbiased_WER", "best_prompted_WER", "fused_wer", "wer"]);
                  var rowSource = row.best_unbiased_source || row.best_prompted_source || "";
                  return (
                    <tr key={"progress_history_" + String(row.attempt_number)} className="border-t">
                      <td className="pr-4 py-3 font-semibold">{String(row.attempt_number || "")}</td>
                      <td className="pr-4 py-3">{String(row.expected_phrase || "")}</td>
                      <td className="pr-4 py-3">{formatBestSourceForDisplay(rowSource)}</td>
                      <td className="pr-4 py-3">{formatPercent(rowSimilarity, 1)}</td>
                      <td className="pr-4 py-3">{formatMetricNumber(rowCer, 4)}</td>
                      <td className="pr-4 py-3">{formatMetricNumber(rowWer, 4)}</td>
                      <td className="pr-4 py-3">{String(row.status || "")}</td>
                    </tr>
                  );
                })
              ) : (
                <tr className="border-t">
                  <td className="pr-4 py-4 text-slate-500" colSpan="7">
                    No phrase history yet. Run a practice analysis to add the first attempt.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {uploadResult && uploadResult.status === "ok" && lastEvaluation && lastEvaluation.prompted_scoring && (
        <details className="mt-5 rounded-2xl p-4 text-xs">
          <summary className="cursor-pointer font-semibold">Technical scoring detail</summary>
          <div className="mt-3 rounded-xl bg-sky-500/10 border border-sky-400/30 p-3 text-xs text-sky-100">
          <div className="font-semibold mb-2">Main Practice Feedback</div>
          <div>expected_phrase: {String(lastEvaluation.prompted_scoring.expected_phrase_raw)}</div>
          <div>normalized_expected_phrase: {String(lastEvaluation.prompted_scoring.normalized_expected_phrase)}</div>
          <div className="mt-3 grid grid-cols-1 sm:grid-cols-4 gap-2">
            <div className="rounded-lg bg-slate-950/50 border border-sky-700/40 p-2">
              <div className="text-slate-300 text-[11px] uppercase tracking-[0.08em]">Practice Feedback Score</div>
              <div className="text-xl font-semibold mt-1">{formatPercent(practiceFeedbackScore, 1)}</div>
            </div>
            <div className="rounded-lg bg-slate-950/50 border border-sky-700/40 p-2">
              <div className="text-slate-300 text-[11px] uppercase tracking-[0.08em]">Audio Recognition</div>
              <div className="text-xl font-semibold mt-1">{formatPercent(demoFreeAsr ? demoFreeAsr.similarity : null, 1)}</div>
            </div>
            <div className="rounded-lg bg-slate-950/50 border border-sky-700/40 p-2">
              <div className="text-slate-300 text-[11px] uppercase tracking-[0.08em]">Lip Movement</div>
              <div className="text-xl font-semibold mt-1">{formatPercent(demoVisualEffortScore, 1)}</div>
            </div>
            <div className="rounded-lg bg-slate-950/50 border border-amber-500/40 p-2">
              <div className="text-slate-300 text-[11px] uppercase tracking-[0.08em]">Assisted Target-aware Match</div>
              <div className="text-xl font-semibold mt-1">{formatPercent(demoTargetAsr ? demoTargetAsr.similarity : null, 1)}</div>
            </div>
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            <span className="px-2 py-1 rounded-full text-[11px] bg-slate-800 text-slate-200">Audio quality: {String(demoAudioQualityStatus)}</span>
            <span className="px-2 py-1 rounded-full text-[11px] bg-slate-800 text-slate-200">Lip tracking: {formatPercent(demoLipTrackingScore, 1)}</span>
            <span className={"px-2 py-1 rounded-full text-[11px] " + (uploadResult.target_aware_overmatch_risk ? "bg-red-500/20 text-red-100" : "bg-emerald-500/20 text-emerald-100")}>
              Overmatch risk: {String(uploadResult.target_aware_overmatch_risk || false)}
            </span>
          </div>
          {practiceFeedbackScoreWarning && (
            <div className="mt-2 rounded-lg bg-amber-500/10 border border-amber-300/30 p-2 text-amber-100">
              {practiceFeedbackScoreWarning}
            </div>
          )}

          <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-2">
            <div className="rounded-lg bg-slate-950/50 border border-sky-700/40 p-2">
              <div className="text-sky-200 font-semibold">Audio recognition, free ASR</div>
              <div className="mt-1 text-slate-100">{String((demoFreeAsr && demoFreeAsr.transcript_raw) || "")}</div>
              <div className="mt-1">similarity: {formatPercent(demoFreeAsr ? demoFreeAsr.similarity : null, 1)}</div>
              <div className="mt-1 text-sky-200">Free ASR: recognition without target phrase assistance.</div>
            </div>
            <div className="rounded-lg bg-slate-950/50 border border-sky-700/40 p-2">
              <div className="text-sky-200 font-semibold">Lip movement / visual effort</div>
              <div className="mt-1">label: {String(demoVisualEffortLabel)}</div>
              <div>score: {formatPercent(demoVisualEffortScore, 1)}</div>
              <div>lip tracking: {formatPercent(demoLipTrackingScore, 1)}</div>
              <div className="mt-1 text-sky-200">Lip movement score estimates visible lip activity and tracking quality; it is not a clinical articulation assessment.</div>
            </div>
            <div className="rounded-lg bg-slate-950/50 border border-amber-500/30 p-2">
              <div className="text-amber-100 font-semibold">Assisted target-aware check</div>
              <div className="mt-1">{String((demoTargetAsr && demoTargetAsr.transcript_raw) || "")}</div>
              <div className="mt-1">match: {formatPercent(demoTargetAsr ? demoTargetAsr.similarity : null, 1)}</div>
              <div className="mt-1 text-amber-100">Target-aware assisted: uses the displayed phrase as context; not proof of spoken content.</div>
            </div>
            <div className="rounded-lg bg-slate-950/50 border border-slate-700/50 p-2">
              <div className="text-slate-200 font-semibold">Capture status</div>
              <div>audio quality: {String(demoAudioQualityStatus)}</div>
              <div>audio RMS: {backendAudioQuality ? formatMetricNumber(backendAudioQuality.rms, 6) : (localAudioQuality ? formatMetricNumber(localAudioQuality.rms, 6) : "n/a")}</div>
              <div>lip tracking status: {formatPercent(demoLipTrackingScore, 1)}</div>
              <div>target_aware_overmatch_risk: {String(uploadResult.target_aware_overmatch_risk || false)}</div>
            </div>
          </div>

          {demoVisualEffort && demoVisualEffort.visual_effort_warning && (
            <div className="mt-3 rounded-lg bg-amber-500/10 border border-amber-300/30 p-2 text-amber-100">
              {String(demoVisualEffort.visual_effort_warning)}
            </div>
          )}

          <div className="mt-3 text-sky-200">
            This score is an engineering similarity metric for practice feedback, not a clinical assessment.
          </div>
          <div className="mt-1 text-sky-200">Free ASR: recognition without target phrase assistance.</div>
          <div className="mt-1 text-sky-200">Target-aware assisted: uses the displayed phrase as context; not proof by itself.</div>
          <div className="mt-1 text-sky-200">Lip movement score estimates visible lip activity and tracking quality; it is not a clinical articulation assessment.</div>

          <div className="mt-3 rounded-lg bg-slate-950/40 border border-sky-700/40 p-2">
            <div className="font-semibold">Best Unbiased Recognized Attempt</div>
            <div>best_unbiased_source: {lastEvaluation.prompted_scoring.best_unbiased ? String(lastEvaluation.prompted_scoring.best_unbiased.source) : "n/a"}</div>
            <div>best_unbiased_transcript: {lastEvaluation.prompted_scoring.best_unbiased ? String(lastEvaluation.prompted_scoring.best_unbiased.transcript_raw || "") : "n/a"}</div>
            <div>best_unbiased_CER: {lastEvaluation.prompted_scoring.best_unbiased ? formatMetricNumber(lastEvaluation.prompted_scoring.best_unbiased.cer, 4) : "n/a"}</div>
            <div>best_unbiased_WER: {lastEvaluation.prompted_scoring.best_unbiased ? formatMetricNumber(lastEvaluation.prompted_scoring.best_unbiased.wer, 4) : "n/a"}</div>
            <div>best_unbiased_similarity: {lastEvaluation.prompted_scoring.best_unbiased ? formatMetricNumber(lastEvaluation.prompted_scoring.best_unbiased.similarity, 4) : "n/a"}</div>
          </div>
          <div className="mt-2 overflow-x-auto">
            <table className="min-w-full text-left text-[11px] border-collapse">
              <thead>
                <tr className="text-sky-200">
                  <th className="pr-3 pb-1">Source</th>
                  <th className="pr-3 pb-1">Transcript</th>
                  <th className="pr-3 pb-1">CER</th>
                  <th className="pr-3 pb-1">WER</th>
                  <th className="pr-3 pb-1">Similarity</th>
                </tr>
              </thead>
              <tbody>
                {lastEvaluation.prompted_scoring.ordered_sources.map(function (candidate) {
                  return (
                    <tr key={"prompted_score_" + candidate.source} className="border-t border-sky-900/60">
                      <td className="pr-3 py-1 whitespace-nowrap">{candidate.label}</td>
                      <td className="pr-3 py-1">{String(candidate.transcript_raw || "")}</td>
                      <td className="pr-3 py-1">{formatMetricNumber(candidate.cer, 4)}</td>
                      <td className="pr-3 py-1">{formatMetricNumber(candidate.wer, 4)}</td>
                      <td className="pr-3 py-1">{formatMetricNumber(candidate.similarity, 4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="mt-2">
            <details className="rounded-lg bg-slate-950/30 border border-slate-700/40 p-2">
              <summary className="cursor-pointer font-semibold text-slate-200">Advanced Diagnostics</summary>
              <div className="mt-2">
                <div>pretrained_asr_status: {String(uploadResult.pretrained_asr_status || "not_requested")}</div>
                <div>pretrained_asr_decode_mode: {String(uploadResult.pretrained_asr_decode_mode || "not_requested")}</div>
                <div>pretrained_asr_decode_options_used: {uploadResult.pretrained_asr_decode_options_used ? JSON.stringify(uploadResult.pretrained_asr_decode_options_used) : "{}"}</div>
                <div>pretrained_asr_basic_decode_options_used: {uploadResult.pretrained_asr_basic_decode_options_used ? JSON.stringify(uploadResult.pretrained_asr_basic_decode_options_used) : "{}"}</div>
                <div>pretrained_asr_basic_raw_transcript: {String(uploadResult.pretrained_asr_basic_raw_transcript || "")}</div>
                <div>lip_motion_score: {formatMetricNumber(demoVisualEffort && demoVisualEffort.lip_motion_score, 4)}</div>
                <div>lip_active_frame_ratio: {formatMetricNumber(demoVisualEffort && demoVisualEffort.lip_active_frame_ratio, 4)}</div>
                <div>visual_effort_warning: {String((demoVisualEffort && demoVisualEffort.visual_effort_warning) || "")}</div>
                <div>pretrained_asr_warning: {String(uploadResult.pretrained_asr_warning || "")}</div>
              </div>
            </details>
          </div>
          <div className="mt-3 rounded-lg bg-amber-500/10 border border-amber-300/30 p-2 text-amber-100">
            <div className="font-semibold">Assisted target-aware check</div>
            <div>target_transcript: {String(uploadResult.pretrained_asr_target_transcript || uploadResult.pretrained_asr_transcript || "")}</div>
            <div>target_raw_transcript: {String(uploadResult.pretrained_asr_target_raw_transcript || uploadResult.pretrained_asr_raw_transcript || "")}</div>
            <div>target_decode_options_used: {uploadResult.pretrained_asr_target_decode_options_used ? JSON.stringify(uploadResult.pretrained_asr_target_decode_options_used) : "{}"}</div>
            <div>target_prompt_used: {String(uploadResult.pretrained_asr_target_prompt_used || "")}</div>
            <div>assisted_target_match_similarity: {formatMetricNumber(lastEvaluation.prompted_scoring.assisted_target_match_similarity, 4)}</div>
          </div>
          {lastEvaluation.prompted_scoring.target_aware_overmatch_risk && (
            <div className="mt-3 rounded-lg bg-red-500/15 border border-red-300/40 p-2 text-red-100 font-semibold">
              Target-aware ASR matched the displayed phrase, but free ASR did not. Treat this as a prompt-assisted hypothesis, not confirmation that the phrase was spoken.
            </div>
          )}
          <div className="mt-2 text-sky-200">
            This score is an engineering similarity metric for practice feedback, not a clinical assessment.
          </div>
          <div className="mt-1 text-sky-200">
            Target-aware decode can bias recognition toward the displayed phrase but does not force correctness.
          </div>
          </div>
        </details>
      )}

      
      <details className="mt-8 rounded-3xl p-5 w-full">
        <summary className="cursor-pointer text-base font-semibold">Advanced Research Tools</summary>
        <div className="mt-4 flex flex-col gap-6">
          {props.advancedDevTools}
<details className="mt-4 rounded-2xl p-4">
        <summary className="cursor-pointer text-sm font-semibold">Fusion Controls and Live Capture Research Tools</summary>

      <div className="mt-3">
        <label className="block text-[11px] text-slate-400 mb-1 uppercase tracking-[0.14em]">
          Expected phrase
        </label>
        <input
          type="text"
          value={expectedPhrase}
          onChange={function (event) { setExpectedPhrase(event.target.value); }}
          placeholder="Optional: enter target phrase for local CER/WER estimate"
          className="w-full rounded-xl bg-slate-900/80 border border-slate-700 px-3 py-2 text-xs text-slate-200"
        />
      </div>

      <div className="mt-3 rounded-xl bg-slate-900/40 border border-slate-700/50 p-3">
        <label className="flex items-start gap-2 text-xs text-slate-200">
          <input
            type="checkbox"
            checked={enablePretrainedAsr}
            onChange={function (event) { setEnablePretrainedAsr(!!event.target.checked); }}
            disabled={isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
            className="mt-0.5"
          />
          <span>
            <span className="font-semibold">Run prompted pretrained ASR scoring</span>
            <span className="block mt-1 text-slate-400">
              Uses local faster-whisper to produce an additional transcript and score it against the expected phrase. Does not replace CTC fusion.
            </span>
          </span>
        </label>
      </div>

      <div className="mt-3 rounded-xl bg-slate-900/40 border border-slate-700/50 p-3">
        <div className="text-[11px] uppercase tracking-[0.14em] text-slate-300 mb-2">
          Audio Capture Mode
        </div>
        <select
          value={audioCaptureMode}
          onChange={function (event) { setAudioCaptureMode(String(event.target.value || "browser_default")); }}
          disabled={isCapturing || isTransitioning}
          className="w-full rounded-lg bg-slate-900/80 border border-slate-700 px-3 py-2 text-xs text-slate-200"
        >
          <option value="browser_default">Browser default</option>
          <option value="raw_mic_no_processing">Raw mic / no processing</option>
        </select>
        <div className="mt-2 text-xs text-slate-400">
          Current mode: {getAudioCaptureModeLabel(audioCaptureMode)}
        </div>
        <div className="mt-1 text-xs text-sky-200">
          On this machine, Browser default currently produced stronger audio than Raw mic mode. Raw mode is diagnostic, not automatically better.
        </div>
        <div className="mt-1 text-xs text-slate-500">
          Raw mode requests: echoCancellation=false, noiseSuppression=false, autoGainControl=false, channelCount=1.
        </div>
      </div>

      <div className="mt-3 rounded-xl bg-slate-900/40 border border-slate-700/50 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-[11px] uppercase tracking-[0.14em] text-slate-300">
            Fusion Parameters
          </div>
          <button
            onClick={function () { setShowAdvancedFusion(!showAdvancedFusion); }}
            className="px-3 py-1.5 rounded-lg bg-slate-700 hover:bg-slate-600 text-slate-100 text-[11px] font-semibold"
          >
            {showAdvancedFusion ? "Hide Advanced" : "Show Advanced"}
          </button>
        </div>
        <p className="mt-2 text-xs text-slate-400">
          Fusion formula uses alpha as audio weight. Higher alpha gives more audio influence; lower alpha gives more video influence.
        </p>
        <p className="mt-1 text-xs text-amber-300">
          Current 5-take aggregate suggests alpha=0.2 has the best mean CER. This is provisional and should be re-evaluated with more phrases/speakers.
        </p>

        <div className="mt-2 flex flex-wrap gap-2">
          <button
            onClick={function () { applyFusionPreset("balanced"); }}
            className="px-3 py-1.5 rounded-lg bg-slate-700 hover:bg-slate-600 text-slate-100 text-[11px] font-semibold"
          >
            Balanced/default
          </button>
          <button
            onClick={function () { applyFusionPreset("video_heavy"); }}
            className="px-3 py-1.5 rounded-lg bg-sky-700 hover:bg-sky-600 text-white text-[11px] font-semibold"
          >
            Recommended / Video-heavy (alpha=0.2)
          </button>
          <button
            onClick={function () { applyFusionPreset("audio_heavy"); }}
            className="px-3 py-1.5 rounded-lg bg-rose-700 hover:bg-rose-600 text-white text-[11px] font-semibold"
          >
            Audio-heavy
          </button>
        </div>
        <div className="mt-2 text-xs text-slate-400">
          Current controls: alpha={alpha}, tau_a={tauA}, tau_v={tauV}, beta_a={betaA}, beta_v={betaV}
        </div>

        {showAdvancedFusion && (
          <div className="mt-3 grid grid-cols-1 sm:grid-cols-5 gap-2">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">alpha</label>
              <input type="number" step="0.05" value={alpha} onChange={function (e) { setAlpha(e.target.value); }} className="w-full rounded-lg bg-slate-900/80 border border-slate-700 px-2 py-1 text-xs text-slate-200" />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">tau_a</label>
              <input type="number" step="0.05" min="0.0001" value={tauA} onChange={function (e) { setTauA(e.target.value); }} className="w-full rounded-lg bg-slate-900/80 border border-slate-700 px-2 py-1 text-xs text-slate-200" />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">tau_v</label>
              <input type="number" step="0.05" min="0.0001" value={tauV} onChange={function (e) { setTauV(e.target.value); }} className="w-full rounded-lg bg-slate-900/80 border border-slate-700 px-2 py-1 text-xs text-slate-200" />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">beta_a</label>
              <input type="number" step="0.05" value={betaA} onChange={function (e) { setBetaA(e.target.value); }} className="w-full rounded-lg bg-slate-900/80 border border-slate-700 px-2 py-1 text-xs text-slate-200" />
            </div>
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">beta_v</label>
              <input type="number" step="0.05" value={betaV} onChange={function (e) { setBetaV(e.target.value); }} className="w-full rounded-lg bg-slate-900/80 border border-slate-700 px-2 py-1 text-xs text-slate-200" />
            </div>
          </div>
        )}
      </div>

      <div className="mt-4 relative overflow-hidden rounded-2xl bg-black aspect-video border border-slate-700/40 shadow-inner">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="w-full h-full object-cover"
        />
        {!cameraReady && (
          <div className="absolute inset-0 flex items-center justify-center text-slate-500 text-sm bg-slate-900/80">
            Camera standby
          </div>
        )}
        {isCapturing && (
          <div className="absolute top-3 right-3 flex items-center gap-2 bg-red-600/90 rounded-full px-3 py-1 text-xs font-bold text-white">
            <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
            REC {elapsedSeconds.toFixed(1)}s
          </div>
        )}
      </div>

      <div className="mt-4 flex flex-wrap gap-3 items-center">
        <button
          onClick={startSynchronizedCapture}
          disabled={isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (isCapturing || isTransitioning || isUploading || isAlphaSweepRunning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-emerald-600 hover:bg-emerald-500 text-white")
          }
        >
          Start Synchronized Capture
        </button>
        <button
          onClick={stopSynchronizedCapture}
          disabled={!isCapturing || isTransitioning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (!isCapturing || isTransitioning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-red-600 hover:bg-red-500 text-white")
          }
        >
          Stop Synchronized Capture
        </button>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-3">
        <label className="inline-flex items-center gap-2 text-xs text-slate-300">
          <input
            type="checkbox"
            checked={autoStopAtThreeSeconds}
            onChange={function (event) { setAutoStopAtThreeSeconds(!!event.target.checked); }}
            disabled={isCapturing || isTransitioning}
          />
          Auto-stop at 3.0 seconds
        </label>
      </div>
      <p className="mt-2 text-xs text-sky-200">
        For fair fixed-window evaluation, target 2.8–3.0 seconds. The model window is about 3.005 seconds.
      </p>

      <div className="mt-3 flex flex-wrap gap-3 items-center">
        <button
          onClick={runSynchronizedMultimodalUpload}
          disabled={!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-violet-600 hover:bg-violet-500 text-white")
          }
        >
          {isUploading ? "Uploading..." : "Run Synchronized Multimodal Upload"}
        </button>
        <button
          onClick={runAlphaSweepOnSameBlobs}
          disabled={!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-cyan-700 hover:bg-cyan-600 text-white")
          }
        >
          {isAlphaSweepRunning ? "Running Alpha Sweep..." : "Run Alpha Sweep on Same Blobs"}
        </button>
        <button
          onClick={runFineLowAlphaSweepOnSameBlobs}
          disabled={!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-sky-700 hover:bg-sky-600 text-white")
          }
        >
          {isAlphaSweepRunning ? "Running Fine Sweep..." : "Run Fine Low-Alpha Sweep"}
        </button>
        <span className="text-xs text-slate-400">
          WAV: {wavBlob ? (wavBlob.size + " bytes") : "missing"} | WebM: {webmBlob ? (webmBlob.size + " bytes") : "missing"}
        </span>
        <span className={"text-[11px] px-2 py-1 rounded-full " + getAudioQualityBadgeClassName(localAudioQualityStatus)}>
          Audio quality: {localAudioQualityStatus}
        </span>
      </div>
      <div className="mt-2">
        <div className="mt-4 rounded-xl bg-slate-900/40 border border-sky-700/40 p-3 text-xs text-slate-300">
          <div className="text-[11px] uppercase tracking-[0.14em] text-sky-200 mb-2">
            Upload recorded attempt video
          </div>
          <p className="text-slate-400">
            Select a short recorded video containing both face/lips and audio. WebM, MP4, and MOV are accepted when local decode dependencies can read them.
          </p>
          <p className="mt-1 text-sky-200">
            Recorded video upload is recommended for stable audio and lip analysis.
          </p>
          <div className="mt-3 flex flex-wrap gap-3 items-center">
            <input
              type="file"
              accept="video/webm,video/mp4,video/quicktime,.webm,.mp4,.mov,.mkv"
              onChange={onRecordedVideoFileChange}
              disabled={isCapturing || isTransitioning || isUploading || isRecordedVideoUploading || isAlphaSweepRunning}
              className="text-xs text-slate-300 file:mr-3 file:px-3 file:py-1.5 file:rounded-lg file:border-0 file:bg-slate-700 file:text-slate-100 hover:file:bg-slate-600"
            />
            <button
              onClick={runRecordedVideoUpload}
              disabled={!recordedVideoFile || isCapturing || isTransitioning || isUploading || isRecordedVideoUploading || isAlphaSweepRunning}
              className={
                "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
                (!recordedVideoFile || isCapturing || isTransitioning || isUploading || isRecordedVideoUploading || isAlphaSweepRunning
                  ? "bg-slate-700 text-slate-400 cursor-not-allowed"
                  : "bg-sky-700 hover:bg-sky-600 text-white")
              }
            >
              {isRecordedVideoUploading ? "Processing recorded video..." : "Run Recorded Video Upload"}
            </button>
          </div>
          <div className="mt-2 text-slate-400">
            Selected: {recordedVideoFile ? (recordedVideoFile.name + " | " + String(recordedVideoFile.size) + " bytes") : "none"}
          </div>
          <div className="mt-1 text-slate-500">
            Uses the current expected phrase, fusion parameters, and prompted pretrained ASR checkbox. It reuses the same backend inference route and scoring panel as synchronized capture.
          </div>
        </div>
      </div>

      <div className="mt-2">
        <label className="block text-[11px] text-slate-400 mb-1 uppercase tracking-[0.14em]">
          Custom alpha sweep list (comma-separated 0..1)
        </label>
        <div className="flex flex-wrap gap-2 items-center">
          <input
            type="text"
            value={customAlphaListInput}
            onChange={function (event) { setCustomAlphaListInput(event.target.value); }}
            placeholder="0,0.05,0.1,0.15,0.2,0.25,0.3"
            className="flex-1 min-w-[300px] rounded-lg bg-slate-900/80 border border-slate-700 px-3 py-2 text-xs text-slate-200"
            disabled={isUploading || isAlphaSweepRunning || isCapturing || isTransitioning}
          />
          <button
            onClick={runCustomAlphaSweepOnSameBlobs}
            disabled={!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning}
            className={
              "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
              (!wavBlob || !webmBlob || isCapturing || isTransitioning || isUploading || isAlphaSweepRunning
                ? "bg-slate-700 text-slate-400 cursor-not-allowed"
                : "bg-indigo-700 hover:bg-indigo-600 text-white")
            }
          >
            {isAlphaSweepRunning ? "Running Custom Sweep..." : "Run Custom Alpha Sweep"}
          </button>
        </div>
      </div>
      {alphaSweepInputWarning && (
        <p className="mt-2 text-xs text-amber-200">{alphaSweepInputWarning}</p>
      )}
      {alphaSweepProgressText && (
        <p className="mt-2 text-xs text-cyan-200">{alphaSweepProgressText}</p>
      )}
      {alphaSweepSummary && (
        <div className="mt-3 rounded-xl bg-cyan-500/10 border border-cyan-400/30 p-3 text-xs text-cyan-100">
          <div className="font-semibold mb-1">Alpha Sweep Summary</div>
          <div>best fused_CER: {alphaSweepSummary.best_fused_cer == null ? "n/a" : formatMetricNumber(alphaSweepSummary.best_fused_cer, 4)}</div>
          <div>best fused_WER: {alphaSweepSummary.best_fused_wer == null ? "n/a" : formatMetricNumber(alphaSweepSummary.best_fused_wer, 4)}</div>
          <div>best alpha(s) by fused_CER: {formatAlphaListForDisplay(alphaSweepSummary.best_alphas_by_fused_cer)}</div>
          <div>best alpha(s) by fused_WER: {formatAlphaListForDisplay(alphaSweepSummary.best_alphas_by_fused_wer)}</div>
          <div className="mt-2 font-semibold">Best fused transcript candidates (CER ties)</div>
          {Array.isArray(alphaSweepSummary.best_transcript_candidates_by_fused_cer) &&
          alphaSweepSummary.best_transcript_candidates_by_fused_cer.length > 0 ? (
            alphaSweepSummary.best_transcript_candidates_by_fused_cer.map(function (candidate, idx) {
              return (
                <div key={"cer_candidate_" + String(idx)}>
                  alpha={formatAlphaValueForDisplay(candidate.alpha)} | fused="{String(candidate.fused_transcript || "")}" | CER={candidate.fused_cer == null ? "n/a" : formatMetricNumber(candidate.fused_cer, 4)} | WER={candidate.fused_wer == null ? "n/a" : formatMetricNumber(candidate.fused_wer, 4)}
                </div>
              );
            })
          ) : (
            <div>n/a</div>
          )}
          <div className="mt-2 font-semibold">Best fused transcript candidates (WER ties)</div>
          {Array.isArray(alphaSweepSummary.best_transcript_candidates_by_fused_wer) &&
          alphaSweepSummary.best_transcript_candidates_by_fused_wer.length > 0 ? (
            alphaSweepSummary.best_transcript_candidates_by_fused_wer.map(function (candidate, idx) {
              return (
                <div key={"wer_candidate_" + String(idx)}>
                  alpha={formatAlphaValueForDisplay(candidate.alpha)} | fused="{String(candidate.fused_transcript || "")}" | CER={candidate.fused_cer == null ? "n/a" : formatMetricNumber(candidate.fused_cer, 4)} | WER={candidate.fused_wer == null ? "n/a" : formatMetricNumber(candidate.fused_wer, 4)}
                </div>
              );
            })
          ) : (
            <div>n/a</div>
          )}
          <div>successful_runs: {String(alphaSweepSummary.successful_runs || 0)} / {String(alphaSweepSummary.total_runs || 0)}</div>
        </div>
      )}
      <p className="mt-2 text-xs text-slate-400">
        You can change fusion parameters and run the same blobs again without rerecording.
      </p>

      {localDiag && (
        <div className="mt-4 rounded-xl bg-slate-900/60 border border-slate-700/50 p-3 text-xs text-slate-300">
          <div className="text-slate-200 font-semibold mb-2">Local Capture Diagnostics</div>
          <div className="mb-2 flex flex-wrap gap-2">
            <button
              onClick={downloadLatestWavBlob}
              disabled={!wavBlob}
              className={
                "px-3 py-1.5 rounded-lg font-semibold text-[11px] transition-colors " +
                (!wavBlob
                  ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                  : "bg-slate-700 hover:bg-slate-600 text-slate-100")
              }
            >
              Download latest WAV
            </button>
            <button
              onClick={downloadLatestWebmBlob}
              disabled={!webmBlob}
              className={
                "px-3 py-1.5 rounded-lg font-semibold text-[11px] transition-colors " +
                (!webmBlob
                  ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                  : "bg-slate-700 hover:bg-slate-600 text-slate-100")
              }
            >
              Download latest WebM
            </button>
          </div>
          <div>started_at_ms: {String(localDiag.started_at_ms)}</div>
          <div>stopped_at_ms: {String(localDiag.stopped_at_ms)}</div>
          <div>duration_ms: {String(localDiag.duration_ms)}</div>
          <div>audio_duration_ms: {String(localDiag.audio_duration_ms)}</div>
          <div>wav_size_bytes: {String(localDiag.wav_size_bytes)}</div>
          <div>webm_size_bytes: {String(localDiag.webm_size_bytes)}</div>
          <div>audio_capture_mode_requested: {String(localDiag.audio_capture_mode_requested || "n/a")}</div>
          <div>audio_capture_mode_effective: {String(localDiag.audio_capture_mode_effective || "n/a")}</div>
          <div>audio_capture_fallback_reason: {String(localDiag.audio_capture_fallback_reason || "none")}</div>
          <div>audio_constraints_requested: {localDiag.audio_constraints_requested != null ? JSON.stringify(localDiag.audio_constraints_requested) : "n/a"}</div>
          <div>audio_sample_rate_hz: {String(localDiag.audio_sample_rate_hz)}</div>
          <div>audio_num_samples: {String(localDiag.audio_num_samples)}</div>
          <div>synchronization_note: {String(localDiag.synchronization_note)}</div>

          <div className="mt-3 pt-3 border-t border-slate-800">
            <div className="text-slate-200 font-semibold mb-1">Audio Track Settings (getSettings)</div>
            <div>echoCancellation: {localAudioTrackSettings && localAudioTrackSettings.audio_track_echo_cancellation != null ? String(localAudioTrackSettings.audio_track_echo_cancellation) : "n/a"}</div>
            <div>noiseSuppression: {localAudioTrackSettings && localAudioTrackSettings.audio_track_noise_suppression != null ? String(localAudioTrackSettings.audio_track_noise_suppression) : "n/a"}</div>
            <div>autoGainControl: {localAudioTrackSettings && localAudioTrackSettings.audio_track_auto_gain_control != null ? String(localAudioTrackSettings.audio_track_auto_gain_control) : "n/a"}</div>
            <div>sampleRate: {localAudioTrackSettings && localAudioTrackSettings.audio_track_sample_rate != null ? String(localAudioTrackSettings.audio_track_sample_rate) : "n/a"}</div>
            <div>channelCount: {localAudioTrackSettings && localAudioTrackSettings.audio_track_channel_count != null ? String(localAudioTrackSettings.audio_track_channel_count) : "n/a"}</div>
            {hasTrackChannelCountMismatch && (
              <div className="text-amber-200">
                Browser returned channelCount={String(actualTrackChannelCount)}; requested channelCount={String(requestedTrackChannelCount)}.
              </div>
            )}
            <div>deviceId(masked): {localAudioTrackSettings && localAudioTrackSettings.audio_track_device_id_masked != null ? String(localAudioTrackSettings.audio_track_device_id_masked) : "n/a"}</div>
          </div>

          <div className="mt-3 pt-3 border-t border-slate-800">
            <div className="text-slate-200 font-semibold mb-1">Audio Quality Diagnostics (Browser PCM)</div>
            <div>status: {String(localAudioQualityStatus)}</div>
            <div>duration_seconds: {localAudioQuality ? formatMetricNumber(localAudioQuality.duration_seconds, 4) : "n/a"}</div>
            <div>sample_rate_hz: {localAudioQuality ? String(localAudioQuality.sample_rate_hz) : "n/a"}</div>
            <div>num_samples: {localAudioQuality ? String(localAudioQuality.num_samples) : "n/a"}</div>
            <div>min: {localAudioQuality ? formatMetricNumber(localAudioQuality.min, 6) : "n/a"}</div>
            <div>max: {localAudioQuality ? formatMetricNumber(localAudioQuality.max, 6) : "n/a"}</div>
            <div>mean: {localAudioQuality ? formatMetricNumber(localAudioQuality.mean, 6) : "n/a"}</div>
            <div>RMS: {localAudioQuality ? formatMetricNumber(localAudioQuality.rms, 6) : "n/a"}</div>
            <div>peak_abs: {localAudioQuality ? formatMetricNumber(localAudioQuality.peak_abs, 6) : "n/a"}</div>
            <div>
              low_energy_percent_abs_le_{localAudioQuality ? String(localAudioQuality.low_energy_threshold) : String(AUDIO_LOW_ENERGY_THRESHOLD)}:
              {" "}
              {localAudioQuality ? formatMetricNumber(localAudioQuality.low_energy_percent, 6) : "n/a"}
            </div>
            <div>
              near_clipping_percent_abs_ge_{localAudioQuality ? String(localAudioQuality.near_clipping_threshold) : String(AUDIO_NEAR_CLIPPING_THRESHOLD)}:
              {" "}
              {localAudioQuality ? formatMetricNumber(localAudioQuality.near_clipping_percent, 6) : "n/a"}
            </div>
            {localAudioQualityWarnings.length > 0 && (
              <div className="mt-2 rounded-lg bg-amber-500/10 border border-amber-400/30 p-2 text-amber-200">
                <div className="font-semibold mb-1">Audio Quality Warnings</div>
                {localAudioQualityWarnings.map(function (warningMessage, warningIdx) {
                  return <div key={"audio_quality_warning_" + String(warningIdx)}>- {String(warningMessage)}</div>;
                })}
              </div>
            )}
            <div className="mt-2 text-sky-200">
              Target browser WAV RMS closer to ~0.05–0.07 and low-energy percentage below ~0.30 based on TORGO comparison.
            </div>
          </div>

          <div className="mt-3 pt-3 border-t border-slate-800">
            <div className="text-slate-200 font-semibold mb-1">Audio Activity Timeline (10 bins)</div>
            <div>active_bin_count (RMS >= 0.01): {localAudioActivityTimeline ? String(localAudioActivityTimeline.active_bin_count) : "n/a"}</div>
            <div>max_bin_rms: {localAudioActivityTimeline ? formatMetricNumber(localAudioActivityTimeline.max_bin_rms, 6) : "n/a"}</div>
            <div>min_bin_rms: {localAudioActivityTimeline ? formatMetricNumber(localAudioActivityTimeline.min_bin_rms, 6) : "n/a"}</div>
            <div>first_active_bin: {localAudioActivityTimeline && localAudioActivityTimeline.first_active_bin != null ? String(localAudioActivityTimeline.first_active_bin) : "n/a"}</div>
            <div>last_active_bin: {localAudioActivityTimeline && localAudioActivityTimeline.last_active_bin != null ? String(localAudioActivityTimeline.last_active_bin) : "n/a"}</div>

            {localAudioActivityWarnings.length > 0 && (
              <div className="mt-2 rounded-lg bg-amber-500/10 border border-amber-400/30 p-2 text-amber-200">
                <div className="font-semibold mb-1">Audio Activity Warnings</div>
                {localAudioActivityWarnings.map(function (warningMessage, warningIdx) {
                  return <div key={"audio_activity_warning_" + String(warningIdx)}>- {String(warningMessage)}</div>;
                })}
              </div>
            )}

            {localAudioActivityBins.length > 0 ? (
              <div className="mt-2 overflow-x-auto">
                <table className="min-w-full text-left text-[11px] border-collapse">
                  <thead>
                    <tr className="text-slate-400">
                      <th className="pr-3 pb-1">Bin</th>
                      <th className="pr-3 pb-1">RMS</th>
                      <th className="pr-3 pb-1">peak_abs</th>
                      <th className="pr-3 pb-1">low_energy_percent</th>
                    </tr>
                  </thead>
                  <tbody>
                    {localAudioActivityBins.map(function (binRow) {
                      return (
                        <tr key={"audio_bin_" + String(binRow.bin_index)} className="border-t border-slate-800">
                          <td className="pr-3 py-1">{String(binRow.bin_index)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(binRow.rms, 6)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(binRow.peak_abs, 6)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(binRow.low_energy_percent, 6)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="mt-2 text-slate-500">No timeline bins available.</div>
            )}
          </div>
        </div>
      )}

      </details>

      {uploadResult && (
        <details className="mt-4 rounded-2xl p-4 text-xs">
          <summary className="cursor-pointer font-semibold">Technical Diagnostics: Backend Upload Response</summary>
          <div className="mt-3">
          <div className="text-slate-200 font-semibold mb-2">Backend Upload Response</div>
          <div>status: {String(uploadResult.status)}</div>
          <div>mode: {String(uploadResult.mode)}</div>
          <div>audio_transcript: {String(uploadResult.audio_transcript)}</div>
          <div>video_transcript: {String(uploadResult.video_transcript)}</div>
          <div>fused_transcript: {String(uploadResult.fused_transcript || uploadResult.transcript)}</div>
          <div>transcript (compat/fused): {String(uploadResult.transcript)}</div>
          <div>audio_logits_shape: {Array.isArray(uploadResult.audio_logits_shape) ? JSON.stringify(uploadResult.audio_logits_shape) : String(uploadResult.audio_logits_shape)}</div>
          <div>video_logits_shape: {Array.isArray(uploadResult.video_logits_shape) ? JSON.stringify(uploadResult.video_logits_shape) : String(uploadResult.video_logits_shape)}</div>
          <div>fused_logits_or_log_probs_shape: {Array.isArray(uploadResult.fused_logits_or_log_probs_shape) ? JSON.stringify(uploadResult.fused_logits_or_log_probs_shape) : String(uploadResult.fused_logits_or_log_probs_shape)}</div>
          <div>active_fusion_params: {activeFusionParams ? JSON.stringify(activeFusionParams) : "none"}</div>
          <div>timing: {uploadResult.timing ? JSON.stringify(uploadResult.timing) : "none"}</div>
          {backendAudioDiag && (
            <div className="mt-3 pt-3 border-t border-slate-800">
              <div className="text-slate-200 font-semibold mb-1">Audio Decode Diagnostics</div>
              <div>audio_filename: {String(backendAudioDiag.filename || "")}</div>
              <div>audio_extraction_source: {String(backendAudioDiag.extraction_source || "")}</div>
              <div>audio_decode_backend: {String(backendAudioDiag.decode_backend || "")}</div>
              <div>input_sample_rate: {String(backendAudioDiag.input_sample_rate)}</div>
              <div>output_sample_rate: {String(backendAudioDiag.output_sample_rate)}</div>
              <div>num_samples: {String(backendAudioDiag.num_samples)}</div>
              <div>duration_seconds: {formatMetricNumber(backendAudioDiag.duration_seconds, 4)}</div>
              {backendAudioQuality && (
                <div className="mt-1">
                  <div>audio_rms: {formatMetricNumber(backendAudioQuality.rms, 6)}</div>
                  <div>audio_peak_abs: {formatMetricNumber(backendAudioQuality.peak_abs, 6)}</div>
                  <div>audio_low_energy_percent: {formatMetricNumber(backendAudioQuality.low_energy_percent, 6)}</div>
                </div>
              )}
            </div>
          )}
          {uploadResult.pretrained_asr_enabled != null && (
            <div className="mt-2 pt-2 border-t border-slate-800">
              <div>pretrained_asr_enabled: {String(uploadResult.pretrained_asr_enabled)}</div>
              <div>pretrained_asr_status: {String(uploadResult.pretrained_asr_status)}</div>
              <div>pretrained_asr_backend: {String(uploadResult.pretrained_asr_backend)}</div>
              <div>pretrained_asr_model: {String(uploadResult.pretrained_asr_model)}</div>
              <div>pretrained_asr_decode_mode: {String(uploadResult.pretrained_asr_decode_mode || "")}</div>
              <div>pretrained_asr_decode_options_used: {uploadResult.pretrained_asr_decode_options_used ? JSON.stringify(uploadResult.pretrained_asr_decode_options_used) : "{}"}</div>
              <div>pretrained_asr_target_prompt_used: {String(uploadResult.pretrained_asr_target_prompt_used || "")}</div>
              <div>pretrained_asr_raw_transcript: {String(uploadResult.pretrained_asr_raw_transcript || "")}</div>
              <div>pretrained_asr_transcript: {String(uploadResult.pretrained_asr_transcript || "")}</div>
              <div className="text-amber-200">legacy compatibility transcript fields above are debug only; prompted scoring uses free/target split fields below.</div>
              <div>pretrained_asr_basic_transcript: {String(uploadResult.pretrained_asr_basic_transcript || "")}</div>
              <div>pretrained_asr_basic_raw_transcript: {String(uploadResult.pretrained_asr_basic_raw_transcript || "")}</div>
              <div>pretrained_asr_basic_decode_options_used: {uploadResult.pretrained_asr_basic_decode_options_used ? JSON.stringify(uploadResult.pretrained_asr_basic_decode_options_used) : "{}"}</div>
              <div>pretrained_asr_basic_timing_s: {String(uploadResult.pretrained_asr_basic_timing_s)}</div>
              <div>pretrained_asr_target_transcript: {String(uploadResult.pretrained_asr_target_transcript || "")}</div>
              <div>pretrained_asr_target_raw_transcript: {String(uploadResult.pretrained_asr_target_raw_transcript || "")}</div>
              <div>pretrained_asr_target_decode_options_used: {uploadResult.pretrained_asr_target_decode_options_used ? JSON.stringify(uploadResult.pretrained_asr_target_decode_options_used) : "{}"}</div>
              <div>pretrained_asr_target_timing_s: {String(uploadResult.pretrained_asr_target_timing_s)}</div>
              <div>pretrained_asr_timing_s: {String(uploadResult.pretrained_asr_timing_s)}</div>
              <div>target_aware_overmatch_risk: {String(uploadResult.target_aware_overmatch_risk || false)}</div>
              <div>target_aware_overmatch_warning: {String(uploadResult.target_aware_overmatch_warning || "")}</div>
              <div>pretrained_asr_warning: {String(uploadResult.pretrained_asr_warning || "")}</div>
              <div>pretrained_asr_error: {String(uploadResult.pretrained_asr_error || "")}</div>
            </div>
          )}
          <div>warnings: {uploadWarnings.length > 0 ? JSON.stringify(uploadWarnings) : "[]"}</div>

          {videoDiag && (
            <div className="mt-3 pt-3 border-t border-slate-800">
              <div className="text-slate-200 font-semibold mb-1">Video Preprocessing Diagnostics</div>
              <div>decoded_frame_count: {String(videoDiag.decoded_frame_count)}</div>
              <div>fps: {String(videoDiag.fps)}</div>
              <div>duration_estimate_ms: {String(videoDiag.duration_estimate_ms)}</div>
              <div>timestamp_availability: {String(videoDiag.timestamp_availability)}</div>
              <div>mediapipe_available: {String(videoDiag.mediapipe_available)}</div>
              <div>lip_preprocessing_available: {String(videoDiag.lip_preprocessing_available)}</div>
              <div>processed_frame_count: {String(videoDiag.processed_frame_count)}</div>
              <div>detection_success_count: {String(videoDiag.detection_success_count)}</div>
              <div>fallback_count: {String(videoDiag.fallback_count)}</div>
              <div>failed_detection_count: {String(videoDiag.failed_detection_count)}</div>
              <div>timestamp_count: {String(videoDiag.timestamp_count)}</div>
              <div>pixel_min: {String(videoDiag.pixel_min)}</div>
              <div>pixel_max: {String(videoDiag.pixel_max)}</div>
              <div>output_shape: {Array.isArray(videoDiag.output_shape) ? JSON.stringify(videoDiag.output_shape) : String(videoDiag.output_shape)}</div>
              <div>lip_tracking_quality_score: {formatMetricNumber(videoDiag.lip_tracking_quality_score, 4)}</div>
              <div>lip_motion_score: {formatMetricNumber(videoDiag.lip_motion_score, 4)}</div>
              <div>lip_active_frame_ratio: {formatMetricNumber(videoDiag.lip_active_frame_ratio, 4)}</div>
              <div>visual_effort_score: {formatMetricNumber(videoDiag.visual_effort_score, 4)}</div>
              <div>visual_effort_label: {String(videoDiag.visual_effort_label || "")}</div>
              <div>visual_effort_warning: {String(videoDiag.visual_effort_warning || "")}</div>
            </div>
          )}
          </div>
        </details>
      )}

      <details className="mt-4 rounded-2xl p-4 text-xs">
        <summary className="cursor-pointer font-semibold">Evaluation Log & Exports</summary>
        <div className="mt-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-slate-200 font-semibold">Local Evaluation Session Log</div>
          <div className="flex flex-wrap gap-2">
            <input
              ref={importEvaluationJsonInputRef}
              type="file"
              accept=".json,application/json"
              multiple
              onChange={importEvaluationJsonFiles}
              className="hidden"
            />
            <button
              onClick={triggerImportEvaluationJsonDialog}
              className="px-3 py-1.5 rounded-lg font-semibold text-[11px] transition-colors bg-slate-700 hover:bg-slate-600 text-slate-100"
            >
              Import Evaluation JSON
            </button>
            <button
              onClick={exportEvaluationLogAsCsv}
              disabled={!evaluationLog.length}
              className={
                "px-3 py-1.5 rounded-lg font-semibold text-[11px] transition-colors " +
                (!evaluationLog.length
                  ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                  : "bg-slate-700 hover:bg-slate-600 text-slate-100")
              }
            >
              Export CSV
            </button>
            <button
              onClick={exportEvaluationLogAsJson}
              disabled={!evaluationLog.length}
              className={
                "px-3 py-1.5 rounded-lg font-semibold text-[11px] transition-colors " +
                (!evaluationLog.length
                  ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                  : "bg-slate-700 hover:bg-slate-600 text-slate-100")
              }
            >
              Export JSON
            </button>
            <button
              onClick={clearEvaluationLog}
              disabled={!evaluationLog.length}
              className={
                "px-3 py-1.5 rounded-lg font-semibold text-[11px] transition-colors " +
                (!evaluationLog.length
                  ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                  : "bg-slate-700 hover:bg-slate-600 text-slate-100")
              }
            >
              Clear evaluation log
            </button>
          </div>
        </div>
        <div className="mt-2 text-[11px] text-slate-500">
          Session scope: aggregate and row-level summaries below cover only this browser session unless exported.
        </div>
        {importStatus && (
          <div
            className={
              "mt-2 rounded-lg border p-2 text-[11px] " +
              (importStatus.level === "error"
                ? "bg-red-500/10 border-red-400/30 text-red-200"
                : importStatus.level === "warning"
                  ? "bg-amber-500/10 border-amber-400/30 text-amber-200"
                  : "bg-emerald-500/10 border-emerald-400/30 text-emerald-200")
            }
          >
            <div className="font-semibold">Import status</div>
            <div>{String(importStatus.message || "")}</div>
            {Array.isArray(importStatus.file_summaries) && importStatus.file_summaries.length > 0 && (
              <div className="mt-1">
                {importStatus.file_summaries.map(function (item, idx) {
                  return <div key={"import_file_summary_" + String(idx)}>{String(item)}</div>;
                })}
              </div>
            )}
            {Array.isArray(importStatus.errors) && importStatus.errors.length > 0 && (
              <div className="mt-1">
                {importStatus.errors.map(function (item, idx) {
                  return <div key={"import_error_" + String(idx)}>{String(item)}</div>;
                })}
              </div>
            )}
          </div>
        )}

        {evaluationLog.length > 0 ? (
          <div className="mt-3 overflow-x-auto">
            <table className="min-w-full text-left text-[11px] border-collapse">
              <thead>
                <tr className="text-slate-400">
                  <th className="pr-3 pb-1">Attempt</th>
                  <th className="pr-3 pb-1">Timestamp</th>
                  <th className="pr-3 pb-1">Expected phrase</th>
                  <th className="pr-3 pb-1">alpha</th>
                  <th className="pr-3 pb-1">tau_a</th>
                  <th className="pr-3 pb-1">tau_v</th>
                  <th className="pr-3 pb-1">beta_a</th>
                  <th className="pr-3 pb-1">beta_v</th>
                  <th className="pr-3 pb-1">Audio transcript</th>
                  <th className="pr-3 pb-1">Video transcript</th>
                  <th className="pr-3 pb-1">Fused transcript</th>
                  <th className="pr-3 pb-1">Free ASR</th>
                  <th className="pr-3 pb-1">Target ASR</th>
                  <th className="pr-3 pb-1">A CER</th>
                  <th className="pr-3 pb-1">A WER</th>
                  <th className="pr-3 pb-1">V CER</th>
                  <th className="pr-3 pb-1">V WER</th>
                  <th className="pr-3 pb-1">F CER</th>
                  <th className="pr-3 pb-1">F WER</th>
                  <th className="pr-3 pb-1">Free CER</th>
                  <th className="pr-3 pb-1">Free Sim</th>
                  <th className="pr-3 pb-1">Target Sim</th>
                  <th className="pr-3 pb-1">Best unbiased</th>
                  <th className="pr-3 pb-1">Best unbiased sim</th>
                  <th className="pr-3 pb-1">Overmatch risk</th>
                  <th className="pr-3 pb-1">Usable ratio</th>
                  <th className="pr-3 pb-1">Detection ratio</th>
                  <th className="pr-3 pb-1">Total s</th>
                  <th className="pr-3 pb-1">Status</th>
                </tr>
              </thead>
              <tbody>
                {evaluationLog.map(function (row) {
                  return (
                    <tr key={row.attempt_number} className="border-t border-slate-800">
                      <td className="pr-3 py-1">{String(row.attempt_number)}</td>
                      <td className="pr-3 py-1 whitespace-nowrap">{String(row.timestamp)}</td>
                      <td className="pr-3 py-1">{String(row.expected_phrase || "")}</td>
                      <td className="pr-3 py-1">{row.alpha == null ? "n/a" : String(row.alpha)}</td>
                      <td className="pr-3 py-1">{row.tau_a == null ? "n/a" : String(row.tau_a)}</td>
                      <td className="pr-3 py-1">{row.tau_v == null ? "n/a" : String(row.tau_v)}</td>
                      <td className="pr-3 py-1">{row.beta_a == null ? "n/a" : String(row.beta_a)}</td>
                      <td className="pr-3 py-1">{row.beta_v == null ? "n/a" : String(row.beta_v)}</td>
                      <td className="pr-3 py-1">{String(row.audio_transcript || "")}</td>
                      <td className="pr-3 py-1">{String(row.video_transcript || "")}</td>
                      <td className="pr-3 py-1">{String(row.fused_transcript || row.transcript || "")}</td>
                      <td className="pr-3 py-1">{String(row.pretrained_asr_basic_transcript || "")}</td>
                      <td className="pr-3 py-1">{String(row.pretrained_asr_target_transcript || row.pretrained_asr_transcript || "")}</td>
                      <td className="pr-3 py-1">{row.audio_cer == null ? "n/a" : formatMetricNumber(row.audio_cer, 4)}</td>
                      <td className="pr-3 py-1">{row.audio_wer == null ? "n/a" : formatMetricNumber(row.audio_wer, 4)}</td>
                      <td className="pr-3 py-1">{row.video_cer == null ? "n/a" : formatMetricNumber(row.video_cer, 4)}</td>
                      <td className="pr-3 py-1">{row.video_wer == null ? "n/a" : formatMetricNumber(row.video_wer, 4)}</td>
                      <td className="pr-3 py-1">{row.fused_cer == null ? "n/a" : formatMetricNumber(row.fused_cer, 4)}</td>
                      <td className="pr-3 py-1">{row.fused_wer == null ? "n/a" : formatMetricNumber(row.fused_wer, 4)}</td>
                      <td className="pr-3 py-1">{row.pretrained_asr_basic_CER == null ? "n/a" : formatMetricNumber(row.pretrained_asr_basic_CER, 4)}</td>
                      <td className="pr-3 py-1">{row.pretrained_asr_basic_similarity == null ? "n/a" : formatMetricNumber(row.pretrained_asr_basic_similarity, 4)}</td>
                      <td className="pr-3 py-1">{row.pretrained_asr_target_similarity == null ? "n/a" : formatMetricNumber(row.pretrained_asr_target_similarity, 4)}</td>
                      <td className="pr-3 py-1">{String(row.best_unbiased_source || row.best_prompted_source || "")}</td>
                      <td className="pr-3 py-1">{row.best_unbiased_similarity == null ? "n/a" : formatMetricNumber(row.best_unbiased_similarity, 4)}</td>
                      <td className="pr-3 py-1">{String(row.target_aware_overmatch_risk || false)}</td>
                      <td className="pr-3 py-1">
                        {(row.usable_lip_frame_ratio == null && row.usable_frame_ratio == null)
                          ? "n/a"
                          : formatMetricNumber(
                            row.usable_lip_frame_ratio == null ? row.usable_frame_ratio : row.usable_lip_frame_ratio,
                            4
                          )}
                      </td>
                      <td className="pr-3 py-1">{row.detection_success_ratio == null ? "n/a" : formatMetricNumber(row.detection_success_ratio, 4)}</td>
                      <td className="pr-3 py-1">
                        {(row["timing.total_s"] == null && row.total_s == null)
                          ? "n/a"
                          : formatMetricNumber(row["timing.total_s"] == null ? row.total_s : row["timing.total_s"], 4)}
                      </td>
                      <td className="pr-3 py-1">{String(row.status || "")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="mt-3 text-slate-500">No evaluation attempts logged yet.</div>
        )}

        <div className="mt-4 rounded-xl bg-cyan-500/10 border border-cyan-400/30 p-3 text-xs text-cyan-100">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="font-semibold">Aggregate Alpha Summary</div>
            <div className="flex flex-wrap gap-2">
              <button
                onClick={exportAggregateSummaryAsCsv}
                disabled={!aggregateRows.length}
                className={
                  "px-3 py-1.5 rounded-lg font-semibold text-[11px] transition-colors " +
                  (!aggregateRows.length
                    ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                    : "bg-slate-700 hover:bg-slate-600 text-slate-100")
                }
              >
                Export Aggregate CSV
              </button>
              <button
                onClick={exportAggregateSummaryAsJson}
                disabled={!aggregateRows.length}
                className={
                  "px-3 py-1.5 rounded-lg font-semibold text-[11px] transition-colors " +
                  (!aggregateRows.length
                    ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                    : "bg-slate-700 hover:bg-slate-600 text-slate-100")
                }
              >
                Export Aggregate JSON
              </button>
            </div>
          </div>
          <div className="mt-2 text-cyan-200">
            Aggregate alpha summary remains fusion-only; prompted ASR scores are logged at row level.
          </div>

          {aggregateRows.length > 0 ? (
            <React.Fragment>
              <div className="mt-2">
                <div>successful rows grouped: {String(aggregateAlphaSummary.successful_row_count || 0)} across {String(aggregateAlphaSummary.grouped_alpha_count || 0)} alpha value(s)</div>
                <div>best mean fused_CER: {aggregateAlphaSummary.best_mean_fused_CER == null ? "n/a" : formatMetricNumber(aggregateAlphaSummary.best_mean_fused_CER, 4)}</div>
                <div>best alpha(s) by mean fused_CER: {formatAlphaListForDisplay(aggregateAlphaSummary.best_alphas_by_mean_fused_CER)}</div>
                {aggregateAlphaSummary.best_alphas_by_mean_fused_CER.length > 1 && (
                  <div className="text-cyan-200">fused_CER tie group detected.</div>
                )}
                <div>best mean fused_WER: {aggregateAlphaSummary.best_mean_fused_WER == null ? "n/a" : formatMetricNumber(aggregateAlphaSummary.best_mean_fused_WER, 4)}</div>
                <div>best alpha(s) by mean fused_WER: {formatAlphaListForDisplay(aggregateAlphaSummary.best_alphas_by_mean_fused_WER)}</div>
                {aggregateAlphaSummary.best_alphas_by_mean_fused_WER.length > 1 && (
                  <div className="text-cyan-200">fused_WER tie group detected.</div>
                )}
              </div>

              <div className="mt-3 overflow-x-auto">
                <table className="min-w-full text-left text-[11px] border-collapse">
                  <thead>
                    <tr className="text-cyan-200">
                      <th className="pr-3 pb-1">alpha</th>
                      <th className="pr-3 pb-1">count</th>
                      <th className="pr-3 pb-1">mean F CER</th>
                      <th className="pr-3 pb-1">mean F WER</th>
                      <th className="pr-3 pb-1">min F CER</th>
                      <th className="pr-3 pb-1">max F CER</th>
                      <th className="pr-3 pb-1">mean A CER</th>
                      <th className="pr-3 pb-1">mean V CER</th>
                      <th className="pr-3 pb-1">mean total_s</th>
                      <th className="pr-3 pb-1">best labels</th>
                    </tr>
                  </thead>
                  <tbody>
                    {aggregateRows.map(function (row) {
                      var isBestCer = !!aggregateBestCerKeySet[row.alpha_key];
                      var isBestWer = !!aggregateBestWerKeySet[row.alpha_key];
                      var rowLabel = isBestCer && isBestWer
                        ? "best mean CER/WER"
                        : isBestCer
                          ? "best mean CER"
                          : isBestWer
                            ? "best mean WER"
                            : "";
                      return (
                        <tr key={"aggregate_alpha_" + row.alpha_key} className={"border-t " + (isBestCer || isBestWer ? "border-cyan-400/40 bg-cyan-500/10" : "border-cyan-900/40")}>
                          <td className="pr-3 py-1">{formatAlphaValueForDisplay(row.alpha)}</td>
                          <td className="pr-3 py-1">{String(row.count)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(row.mean_fused_CER, 4)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(row.mean_fused_WER, 4)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(row.min_fused_CER, 4)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(row.max_fused_CER, 4)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(row.mean_audio_CER, 4)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(row.mean_video_CER, 4)}</td>
                          <td className="pr-3 py-1">{formatMetricNumber(row.mean_total_s, 4)}</td>
                          <td className="pr-3 py-1">{rowLabel || "n/a"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </React.Fragment>
          ) : (
            <div className="mt-2 text-cyan-200">
              No successful rows with numeric alpha are available for aggregate statistics yet.
            </div>
          )}
        </div>
        </div>
      </details>

              </div>
      </details>

{uploadError && (
        <div className="mt-4 rounded-xl bg-red-500/10 border border-red-400/30 p-3 text-xs text-red-200">
          <div className="font-semibold mb-1">Synchronized Capture Error</div>
          <div>code: {String(uploadError.code || "unknown_error")}</div>
          <div>message: {String(uploadError.message || "Unknown error")}</div>
          <div>active_fusion_params: {lastUsedFusionParams ? JSON.stringify(lastUsedFusionParams) : "none"}</div>
          {uploadError.details && (
            <div>details: {JSON.stringify(uploadError.details)}</div>
          )}
        </div>
      )}
    </div>
  );
}
