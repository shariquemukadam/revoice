/* ── AudioUploadTest.jsx ── development helper for WAV upload diagnostics ── */

function AudioUploadTest({ onWavBlobReady }) {
  const { useState, useRef, useEffect } = React;

  const streamRef = useRef(null);
  const audioContextRef = useRef(null);
  const sourceRef = useRef(null);
  const processorRef = useRef(null);
  const muteGainRef = useRef(null);
  const chunksRef = useRef([]);
  const timerRef = useRef(null);
  const recordStartedAtRef = useRef(0);
  const lastSampleRateRef = useRef(16000);
  const transitionLockRef = useRef(false);

  const [isRecording, setIsRecording] = useState(false);
  const [isTransitioning, setIsTransitioning] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isPlanning, setIsPlanning] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  const [lastBlob, setLastBlob] = useState(null);
  const [localInfo, setLocalInfo] = useState(null);

  const [uploadDiag, setUploadDiag] = useState(null);
  const [uploadWarnings, setUploadWarnings] = useState([]);
  const [segmentPlan, setSegmentPlan] = useState(null);
  const [segmentWarnings, setSegmentWarnings] = useState([]);
  const [apiError, setApiError] = useState(null);

  const [strideMs, setStrideMs] = useState(2500);
  const [minTailMs, setMinTailMs] = useState(300);

  function cleanupAudioGraph() {
    try {
      if (processorRef.current) processorRef.current.disconnect();
      if (sourceRef.current) sourceRef.current.disconnect();
      if (muteGainRef.current) muteGainRef.current.disconnect();
    } catch (err) {
      console.warn("Audio graph cleanup warning:", err);
    }
    processorRef.current = null;
    sourceRef.current = null;
    muteGainRef.current = null;
  }

  async function stopTracksAndContext() {
    cleanupAudioGraph();

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(function (t) { t.stop(); });
      streamRef.current = null;
    }

    if (audioContextRef.current) {
      try {
        await audioContextRef.current.close();
      } catch (err) {
        console.warn("AudioContext close warning:", err);
      }
      audioContextRef.current = null;
    }
  }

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

  function resetRunOutputs() {
    setApiError(null);
    setUploadDiag(null);
    setUploadWarnings([]);
    setSegmentPlan(null);
    setSegmentWarnings([]);
  }

  async function startRecording() {
    if (isRecording || isTransitioning || transitionLockRef.current) return;
    transitionLockRef.current = true;
    setIsTransitioning(true);

    resetRunOutputs();
    setLocalInfo(null);
    setLastBlob(null);
    if (typeof onWavBlobReady === "function") {
      onWavBlobReady(null);
    }
    setElapsed(0);
    chunksRef.current = [];
    recordStartedAtRef.current = 0;

    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }

    try {
      var stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      streamRef.current = stream;

      var AudioContextCtor = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextCtor) {
        throw new Error("Web Audio API is not supported in this browser.");
      }

      var audioContext = new AudioContextCtor();
      audioContextRef.current = audioContext;
      lastSampleRateRef.current = audioContext.sampleRate;

      var source = audioContext.createMediaStreamSource(stream);
      sourceRef.current = source;

      var processor = audioContext.createScriptProcessor(4096, source.channelCount || 1, 1);
      processorRef.current = processor;

      var muteGain = audioContext.createGain();
      muteGain.gain.value = 0;
      muteGainRef.current = muteGain;

      processor.onaudioprocess = function (event) {
        if (recordStartedAtRef.current === 0) return;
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

        chunksRef.current.push(mono);
      };

      source.connect(processor);
      processor.connect(muteGain);
      muteGain.connect(audioContext.destination);

      recordStartedAtRef.current = Date.now();
      timerRef.current = setInterval(function () {
        setElapsed((Date.now() - recordStartedAtRef.current) / 1000);
      }, 100);
      setIsRecording(true);
    } catch (err) {
      setApiError({
        detail: {
          code: "audio_capture_failure",
          message: String(err && err.message ? err.message : err),
        },
      });
      await stopTracksAndContext();
      setIsRecording(false);
      recordStartedAtRef.current = 0;
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    } finally {
      transitionLockRef.current = false;
      setIsTransitioning(false);
    }
  }

  async function stopRecording() {
    if (!isRecording || isTransitioning || transitionLockRef.current) return;
    transitionLockRef.current = true;
    setIsTransitioning(true);
    setIsRecording(false);

    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }

    try {
      recordStartedAtRef.current = 0;
      await stopTracksAndContext();

      var merged = mergeFloat32Chunks(chunksRef.current);
      chunksRef.current = [];

      if (!merged.length) {
        setApiError({
          detail: {
            code: "empty_audio_capture",
            message: "No audio samples were captured.",
          },
        });
        return;
      }

      var wavBlob = encodeMonoPcm16Wav(merged, lastSampleRateRef.current);
      setLastBlob(wavBlob);
      if (typeof onWavBlobReady === "function") {
        onWavBlobReady(wavBlob);
      }
      setLocalInfo({
        sample_rate: lastSampleRateRef.current,
        num_samples: merged.length,
        duration_s: merged.length / lastSampleRateRef.current,
        wav_size_bytes: wavBlob.size,
        encoding: "PCM16 mono WAV",
      });
    } catch (err) {
      setApiError({
        detail: {
          code: "audio_stop_failure",
          message: String(err && err.message ? err.message : err),
        },
      });
    } finally {
      transitionLockRef.current = false;
      setIsTransitioning(false);
    }
  }

  async function uploadWavDiagnostics() {
    if (!lastBlob || isRecording || isTransitioning || isUploading || isPlanning) return;
    setIsUploading(true);
    setApiError(null);
    setUploadDiag(null);
    setUploadWarnings([]);

    try {
      var formData = new FormData();
      formData.append("audio_file", lastBlob, "browser_mic.wav");

      var resp = await fetch("/api/inference/multimodal/upload", {
        method: "POST",
        body: formData,
      });

      var body = null;
      try {
        body = await resp.json();
      } catch (parseErr) {
        body = { detail: { code: "invalid_json", message: "Backend did not return JSON." } };
      }

      if (!resp.ok) {
        setApiError(body);
      } else {
        setUploadDiag(body.audio || null);
        setUploadWarnings(Array.isArray(body.warnings) ? body.warnings : []);
      }
    } catch (err) {
      setApiError({
        detail: {
          code: "upload_failure",
          message: String(err && err.message ? err.message : err),
        },
      });
    } finally {
      setIsUploading(false);
    }
  }

  async function requestSegmentPlan() {
    if (!lastBlob || isRecording || isTransitioning || isUploading || isPlanning) return;
    setIsPlanning(true);
    setApiError(null);
    setSegmentPlan(null);
    setSegmentWarnings([]);

    try {
      var formData = new FormData();
      formData.append("audio_file", lastBlob, "browser_mic.wav");
      formData.append("stride_ms", String(strideMs));
      formData.append("min_tail_ms", String(minTailMs));

      var resp = await fetch("/api/inference/audio/segment-plan", {
        method: "POST",
        body: formData,
      });

      var body = null;
      try {
        body = await resp.json();
      } catch (parseErr) {
        body = { detail: { code: "invalid_json", message: "Backend did not return JSON." } };
      }

      if (!resp.ok) {
        setApiError(body);
      } else {
        setSegmentPlan(body.segment_plan || null);
        setSegmentWarnings(Array.isArray(body.warnings) ? body.warnings : []);
      }
    } catch (err) {
      setApiError({
        detail: {
          code: "segment_plan_failure",
          message: String(err && err.message ? err.message : err),
        },
      });
    } finally {
      setIsPlanning(false);
    }
  }

  useEffect(function () {
    return function cleanupOnUnmount() {
      recordStartedAtRef.current = 0;
      transitionLockRef.current = false;
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
      cleanupAudioGraph();
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(function (t) { t.stop(); });
        streamRef.current = null;
      }
      if (audioContextRef.current) {
        audioContextRef.current.close().catch(function () {});
        audioContextRef.current = null;
      }
    };
  }, []);

  return (
    <div className="bg-white/5 backdrop-blur-md rounded-3xl p-6 w-full max-w-3xl border border-white/10">
      <h2 className="text-xs font-bold text-slate-400 uppercase tracking-[0.2em] mb-4">
        WAV Upload Diagnostics (Dev Test)
      </h2>

      <div className="flex flex-wrap gap-3 items-center">
        <button
          onClick={startRecording}
          disabled={isRecording || isTransitioning || isUploading || isPlanning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (isRecording || isTransitioning || isUploading || isPlanning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-emerald-600 hover:bg-emerald-500 text-white")
          }
        >
          Start Audio Capture
        </button>
        <button
          onClick={stopRecording}
          disabled={!isRecording || isTransitioning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (!isRecording || isTransitioning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-red-600 hover:bg-red-500 text-white")
          }
        >
          Stop + Build WAV
        </button>
      </div>

      <div className="mt-3 flex flex-wrap gap-3 items-end">
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Stride ms</label>
          <input
            type="number"
            value={strideMs}
            min="1"
            step="100"
            onChange={function (e) { setStrideMs(Number(e.target.value)); }}
            className="w-28 rounded-lg bg-slate-900/80 border border-slate-700 px-2 py-1 text-xs text-slate-200"
          />
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Min tail ms</label>
          <input
            type="number"
            value={minTailMs}
            min="0"
            step="50"
            onChange={function (e) { setMinTailMs(Number(e.target.value)); }}
            className="w-28 rounded-lg bg-slate-900/80 border border-slate-700 px-2 py-1 text-xs text-slate-200"
          />
        </div>
        <button
          onClick={uploadWavDiagnostics}
          disabled={!lastBlob || isUploading || isPlanning || isRecording || isTransitioning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (!lastBlob || isUploading || isPlanning || isRecording || isTransitioning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-blue-600 hover:bg-blue-500 text-white")
          }
        >
          {isUploading ? "Uploading..." : "Upload WAV Diagnostics"}
        </button>
        <button
          onClick={requestSegmentPlan}
          disabled={!lastBlob || isPlanning || isUploading || isRecording || isTransitioning}
          className={
            "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
            (!lastBlob || isPlanning || isUploading || isRecording || isTransitioning
              ? "bg-slate-700 text-slate-400 cursor-not-allowed"
              : "bg-indigo-600 hover:bg-indigo-500 text-white")
          }
        >
          {isPlanning ? "Planning..." : "Get Segment Plan"}
        </button>
      </div>

      <p className="mt-3 text-xs text-slate-500">
        Audio-only diagnostics and segmentation planning. No model inference is run here.
      </p>
      <p className="mt-1 text-xs text-slate-500">
        Full multimodal inference still requires synchronized video lip-frame preprocessing.
      </p>

      {isRecording && (
        <p className="mt-2 text-sm text-emerald-300">Recording... {elapsed.toFixed(1)}s</p>
      )}

      {localInfo && (
        <div className="mt-4 rounded-xl bg-slate-900/60 border border-slate-700/50 p-3 text-xs text-slate-300">
          <div>Local WAV: {localInfo.encoding}</div>
          <div>Sample rate: {localInfo.sample_rate} Hz</div>
          <div>Samples: {localInfo.num_samples}</div>
          <div>Duration: {localInfo.duration_s.toFixed(3)} s</div>
          <div>File size: {localInfo.wav_size_bytes} bytes</div>
        </div>
      )}

      {uploadDiag && (
        <div className="mt-4 rounded-xl bg-slate-900/60 border border-slate-700/50 p-3 text-xs text-slate-300">
          <div className="text-slate-200 font-semibold mb-2">Upload Diagnostics</div>
          <div>Input sample rate: {String(uploadDiag.input_sample_rate)}</div>
          <div>Output sample rate: {String(uploadDiag.output_sample_rate)}</div>
          <div>Samples: {String(uploadDiag.num_samples)}</div>
          <div>Dtype: {String(uploadDiag.dtype)}</div>
          <div>Resampled: {String(uploadDiag.resampled)}</div>
          <div>Inference-compatible: {String(uploadDiag.compatible_with_inference_preprocessing)}</div>
        </div>
      )}

      {segmentPlan && (
        <div className="mt-4 rounded-xl bg-slate-900/60 border border-slate-700/50 p-3 text-xs text-slate-300">
          <div className="text-slate-200 font-semibold mb-2">Segment Plan (Planning Only)</div>
          <div>Input duration: {String(segmentPlan.input_duration_ms)} ms</div>
          <div>Target window duration: {String(segmentPlan.target_duration_ms)} ms</div>
          <div>Target samples: {String(segmentPlan.target_samples)}</div>
          <div>Stride: {String(segmentPlan.stride_ms)} ms</div>
          <div>Overlap: {String(segmentPlan.overlap_ms)} ms</div>
          <div>Number of chunks: {String(segmentPlan.num_chunks)}</div>

          {Array.isArray(segmentPlan.chunks) && segmentPlan.chunks.length > 0 && (
            <div className="mt-3 overflow-x-auto">
              <table className="min-w-full text-left text-[11px] border-collapse">
                <thead>
                  <tr className="text-slate-400">
                    <th className="pr-3 pb-1">Chunk</th>
                    <th className="pr-3 pb-1">Start ms</th>
                    <th className="pr-3 pb-1">End ms</th>
                    <th className="pr-3 pb-1">Actual samples</th>
                    <th className="pr-3 pb-1">Padded</th>
                  </tr>
                </thead>
                <tbody>
                  {segmentPlan.chunks.map(function (chunk) {
                    return (
                      <tr key={chunk.chunk_index} className="border-t border-slate-800">
                        <td className="pr-3 py-1">{String(chunk.chunk_index)}</td>
                        <td className="pr-3 py-1">{String(chunk.start_ms)}</td>
                        <td className="pr-3 py-1">{String(chunk.end_ms)}</td>
                        <td className="pr-3 py-1">{String(chunk.actual_num_samples)}</td>
                        <td className="pr-3 py-1">{String(chunk.padded)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {(uploadWarnings.length > 0 || segmentWarnings.length > 0) && (
        <div className="mt-4 rounded-xl bg-amber-500/10 border border-amber-400/30 p-3 text-xs text-amber-200">
          <div className="font-semibold mb-1">Warnings</div>
          {uploadWarnings.map(function (w, idx) {
            return <div key={"u" + idx}>- {w}</div>;
          })}
          {segmentWarnings.map(function (w, idx) {
            return <div key={"s" + idx}>- {w}</div>;
          })}
        </div>
      )}

      {apiError && apiError.detail && (
        <div className="mt-4 rounded-xl bg-red-500/10 border border-red-400/30 p-3 text-xs text-red-200">
          <div className="font-semibold mb-1">Request Error</div>
          <div>Code: {String(apiError.detail.code || "unknown_error")}</div>
          <div>Message: {String(apiError.detail.message || "Unknown error")}</div>
        </div>
      )}
    </div>
  );
}
