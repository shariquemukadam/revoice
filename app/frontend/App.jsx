/* ── App.jsx ── root component, no import/export ── */

/* ── 1000-Grid Corpus Generator ──────────────────────────────── */
var GRID_CORPUS = (function () {
  var commands     = ["bin", "lay", "place", "set"];
  var colors       = ["blue", "green", "red", "white"];
  var prepositions = ["at", "by", "in", "with"];
  var letters      = "abcdefghijklmnopqrstuvxyz".split("");
  var digits       = ["zero","one","two","three","four","five","six","seven","eight","nine"];
  var adverbs      = ["again", "now", "please", "soon"];

  var phrases = [];
  var pick = function (arr, seed) { return arr[seed % arr.length]; };

  for (var i = 0; i < 1000; i++) {
    phrases.push(
      pick(commands, i) + " " +
      pick(colors, Math.floor(i / 4)) + " " +
      pick(prepositions, Math.floor(i / 16)) + " " +
      pick(letters, Math.floor(i / 64)) + " " +
      pick(digits, Math.floor(i / 7)) + " " +
      pick(adverbs, Math.floor(i / 3))
    );
  }
  return phrases;
})();

var REVOICE_EXERCISE_CATEGORIES = {
  basic_sounds: {
    label: "Basic sounds",
    difficulty: "Beginner",
    phrases: ["ah", "ee", "oh", "oo", "pa", "ma", "ta", "ka"],
  },
  short_words: {
    label: "Short words",
    difficulty: "Easy",
    phrases: ["blue", "green", "red", "white", "now", "soon", "again", "please"],
  },
  functional_phrases: {
    label: "Functional phrases",
    difficulty: "Moderate",
    phrases: [
      "hello how are you",
      "I need help",
      "thank you very much",
      "please call me",
      "I am ready now",
      "see you soon",
    ],
  },
  number_letter_phrases: {
    label: "Number/letter phrases",
    difficulty: "Advanced",
    phrases: GRID_CORPUS,
  },
  custom_phrase: {
    label: "Custom phrase",
    difficulty: "Custom",
    phrases: [],
  },
};

function App() {
  var _React = React,
      useState  = _React.useState,
      useEffect = _React.useEffect,
      useRef    = _React.useRef,
      useCallback = _React.useCallback;

  var _s  = useState("Offline");     var status       = _s[0];  var setStatus      = _s[1];
  var _v  = useState(0);             var visual       = _v[0];  var setVisual      = _v[1];
  var _a  = useState(0);             var audio        = _a[0];  var setAudio       = _a[1];
  var _f  = useState("System Ready");var feedback     = _f[0];  var setFeedback    = _f[1];
  var _pi = useState(0);             var phraseIdx    = _pi[0]; var setPhraseIdx   = _pi[1];
  var _pr = useState(false);         var isProcessing = _pr[0]; var setIsProcessing= _pr[1];
  var _wd = useState([]);            var wordDiff     = _wd[0]; var setWordDiff    = _wd[1];
  var _wb = useState(null);          var latestWavBlob = _wb[0]; var setLatestWavBlob = _wb[1];
  var _wbs = useState(0);            var latestWavBlobSize = _wbs[0]; var setLatestWavBlobSize = _wbs[1];
  var _vb = useState(null);          var latestVideoBlob = _vb[0]; var setLatestVideoBlob = _vb[1];
  var _vbs = useState(0);            var latestVideoBlobSize = _vbs[0]; var setLatestVideoBlobSize = _vbs[1];
  var _mu = useState(false);         var isMultimodalUploading = _mu[0]; var setIsMultimodalUploading = _mu[1];
  var _mr = useState(null);          var multimodalUploadResult = _mr[0]; var setMultimodalUploadResult = _mr[1];
  var _me = useState(null);          var multimodalUploadError = _me[0]; var setMultimodalUploadError = _me[1];
  var _ec = useState("number_letter_phrases"); var exerciseCategory = _ec[0]; var setExerciseCategory = _ec[1];
  var _cp = useState("set blue by k nine now"); var customPhrase = _cp[0]; var setCustomPhrase = _cp[1];

  var socketRef = useRef(null);

  // Connect Socket.IO
  useEffect(function () {
    var s = io(window.location.origin);
    socketRef.current = s;

    s.on("connect", function ()    { setStatus("Connected"); });
    s.on("disconnect", function () { setStatus("Offline");   });

    s.on("server_status", function (data) {
      console.log("[AMAC]", data.msg);
    });

    s.on("analysis_result", function (data) {
      setVisual(data.visual_score);
      setAudio(data.audio_score);
      setFeedback(data.feedback);
      setWordDiff(data.word_diff || []);
      setIsProcessing(false);
    });

    return function () { s && s.disconnect(); };
  }, []);

  var activeExercise = REVOICE_EXERCISE_CATEGORIES[exerciseCategory] || REVOICE_EXERCISE_CATEGORIES.number_letter_phrases;
  var activePhraseList = exerciseCategory === "custom_phrase"
    ? [customPhrase || "Enter a custom phrase"]
    : (activeExercise.phrases || GRID_CORPUS);
  var phrase = activePhraseList[phraseIdx % Math.max(1, activePhraseList.length)] || "";
  var phraseDifficulty = activeExercise.difficulty || "Practice";

  var pickNextPhrase = useCallback(function () {
    if (exerciseCategory === "custom_phrase") return;
    setPhraseIdx(function (prev) {
      var count = activePhraseList.length || 1;
      var next = Math.floor(Math.random() * count);
      while (count > 1 && next === prev) next = Math.floor(Math.random() * count);
      return next;
    });
  }, [exerciseCategory, activePhraseList]);

  useEffect(function () {
    setPhraseIdx(0);
  }, [exerciseCategory]);

  // Load first random phrase
  useEffect(function () { pickNextPhrase(); }, []);

  // Send recorded blob
  var sendBlob = useCallback(function (blob) {
    var s = socketRef.current;
    if (!s || !s.connected) return;

    setIsProcessing(true);
    setFeedback("Processing...");

    // Read the blob as ArrayBuffer and send binary
    var reader = new FileReader();
    reader.onload = function () {
      s.emit("stream_data", { blob: reader.result, phrase: phrase });
    };
    reader.readAsArrayBuffer(blob);
  }, [phrase]);

  var onWavBlobReady = useCallback(function (blob) {
    setLatestWavBlob(blob || null);
    setLatestWavBlobSize(blob ? blob.size : 0);
  }, []);

  var onRecordedVideoBlob = useCallback(function (blob) {
    setLatestVideoBlob(blob || null);
    setLatestVideoBlobSize(blob ? blob.size : 0);
  }, []);

  var runMultimodalUploadTest = useCallback(async function () {
    setMultimodalUploadResult(null);
    setMultimodalUploadError(null);

    if (!latestWavBlob || !latestVideoBlob) {
      setMultimodalUploadError({
        code: "missing_blob_states",
        message: "Both a WAV blob and a recorded WebM blob are required.",
        details: {
          has_wav_blob: !!latestWavBlob,
          has_video_blob: !!latestVideoBlob,
          wav_blob_size_bytes: latestWavBlob ? latestWavBlob.size : 0,
          video_blob_size_bytes: latestVideoBlob ? latestVideoBlob.size : 0,
        },
      });
      return;
    }

    setIsMultimodalUploading(true);

    try {
      var formData = new FormData();
      formData.append("audio_file", latestWavBlob, "browser_mic.wav");
      formData.append("video_file", latestVideoBlob, "browser_capture.webm");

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
        setMultimodalUploadError(body.detail || {
          code: "upload_failed",
          message: "Multimodal upload request failed.",
          details: {},
        });
      } else {
        setMultimodalUploadResult(body);
      }
    } catch (err) {
      setMultimodalUploadError({
        code: "upload_exception",
        message: String(err && err.message ? err.message : err),
        details: {},
      });
    } finally {
      setIsMultimodalUploading(false);
    }
  }, [latestWavBlob, latestVideoBlob]);

  var videoDiag = multimodalUploadResult && multimodalUploadResult.video
    ? multimodalUploadResult.video
    : null;

  var uploadWarnings = multimodalUploadResult && Array.isArray(multimodalUploadResult.warnings)
    ? multimodalUploadResult.warnings
    : [];

  var hasBothUploadBlobs = !!latestWavBlob && !!latestVideoBlob;
  var missingBlobDetails = {
    has_wav_blob: !!latestWavBlob,
    has_video_blob: !!latestVideoBlob,
    wav_blob_size_bytes: latestWavBlobSize,
    video_blob_size_bytes: latestVideoBlobSize,
  };

  return (
    <div className="min-h-screen flex flex-col items-center px-4 py-8 bg-slate-50 text-slate-900 relative overflow-hidden">
      {/* Background ambient glow */}
      <div className="fixed inset-0 pointer-events-none bg-gradient-to-b from-sky-50 via-white to-slate-50" />

      {/* ── Header ── */}
      <header className="w-full max-w-5xl flex justify-between items-center mb-6 relative z-10">
        <div>
          <h1 className="text-3xl font-extrabold text-slate-900">
            Revoice
          </h1>
          <p className="text-slate-600 text-sm mt-1">
            Multimodal speech-practice scoring using audio and lip movement
          </p>
        </div>
        <div
          className={"px-4 py-1.5 rounded-full text-xs font-mono flex items-center gap-2 transition-colors " + (
            status === "Connected"
              ? "bg-emerald-50 text-emerald-700 border border-emerald-200"
              : "bg-red-50 text-red-700 border border-red-200"
          )}
        >
          <span
            className={"w-2 h-2 rounded-full " + (
              status === "Connected" ? "bg-emerald-400 animate-pulse" : "bg-red-400"
            )}
          />
          {status}
        </div>
      </header>

      {/* ── Main Content ── */}
      <main className="w-full max-w-5xl flex flex-col items-center gap-6 relative z-10">
        <PhraseChallenge
          phrase={phrase}
          phraseIndex={phraseIdx}
          totalPhrases={activePhraseList.length}
          onNewPhrase={pickNextPhrase}
          categories={REVOICE_EXERCISE_CATEGORIES}
          selectedCategory={exerciseCategory}
          onCategoryChange={setExerciseCategory}
          difficulty={phraseDifficulty}
          customPhrase={customPhrase}
          onCustomPhraseChange={setCustomPhrase}
        />
        <SynchronizedCaptureTest 
          phrase={phrase}
          advancedDevTools={
            <div className="flex flex-col gap-6 w-full">
              <VideoFeed onData={sendBlob} onRecordedBlob={onRecordedVideoBlob} />
              <MetricsPanel
                visual={visual}
                audio={audio}
                feedback={feedback}
                isProcessing={isProcessing}
                wordDiff={wordDiff}
              />
              <AudioUploadTest onWavBlobReady={onWavBlobReady} />

              <div className="bg-white/5 backdrop-blur-md rounded-3xl p-6 w-full border border-white/10">
                <h2 className="text-xs font-bold text-slate-400 uppercase tracking-[0.2em] mb-4">
                  Full Browser Multimodal Upload Test (Dev Validation Path)
                </h2>

                <p className="text-xs text-slate-400">
                  This action uploads browser-captured WAV + WebM to validate the backend multimodal pipeline.
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  This does not validate model quality or transcription accuracy.
                </p>

                <div className="mt-3 flex flex-wrap gap-3 items-center">
                  <button
                    onClick={runMultimodalUploadTest}
                    disabled={!hasBothUploadBlobs || isMultimodalUploading}
                    className={
                      "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
                      (!hasBothUploadBlobs || isMultimodalUploading
                        ? "bg-slate-700 text-slate-400 cursor-not-allowed"
                        : "bg-fuchsia-600 hover:bg-fuchsia-500 text-white")
                    }
                  >
                    {isMultimodalUploading ? "Uploading..." : "Run Full Browser Multimodal Upload Test"}
                  </button>
                  <span className="text-xs text-slate-400">
                    WAV: {latestWavBlob ? (latestWavBlobSize + " bytes") : "missing"} | WebM: {latestVideoBlob ? (latestVideoBlobSize + " bytes") : "missing"}
                  </span>
                </div>

                {!hasBothUploadBlobs && (
                  <div className="mt-3 rounded-xl bg-amber-500/10 border border-amber-400/30 p-3 text-xs text-amber-200">
                    <div className="font-semibold mb-1">Prerequisite Status</div>
                    <div>code: missing_blob_states</div>
                    <div>message: Capture/build WAV in AudioUploadTest and record WebM in VideoFeed first.</div>
                    <div>has_wav_blob: {String(missingBlobDetails.has_wav_blob)}</div>
                    <div>has_video_blob: {String(missingBlobDetails.has_video_blob)}</div>
                    <div>wav_blob_size_bytes: {String(missingBlobDetails.wav_blob_size_bytes)}</div>
                    <div>video_blob_size_bytes: {String(missingBlobDetails.video_blob_size_bytes)}</div>
                  </div>
                )}

                {multimodalUploadResult && (
                  <div className="mt-4 rounded-xl bg-slate-900/60 border border-slate-700/50 p-3 text-xs text-slate-300">
                    <div className="text-slate-200 font-semibold mb-2">Upload Response</div>
                    <div>status: {String(multimodalUploadResult.status)}</div>
                    <div>mode: {String(multimodalUploadResult.mode)}</div>
                    <div>inference_ready: {String(multimodalUploadResult.inference_ready)}</div>
                    <div>transcript: {String(multimodalUploadResult.transcript)}</div>
                    <div>audio_logits_shape: {Array.isArray(multimodalUploadResult.audio_logits_shape) ? JSON.stringify(multimodalUploadResult.audio_logits_shape) : String(multimodalUploadResult.audio_logits_shape)}</div>
                    <div>video_logits_shape: {Array.isArray(multimodalUploadResult.video_logits_shape) ? JSON.stringify(multimodalUploadResult.video_logits_shape) : String(multimodalUploadResult.video_logits_shape)}</div>
                    <div>fused_logits_or_log_probs_shape: {Array.isArray(multimodalUploadResult.fused_logits_or_log_probs_shape) ? JSON.stringify(multimodalUploadResult.fused_logits_or_log_probs_shape) : String(multimodalUploadResult.fused_logits_or_log_probs_shape)}</div>
                    <div>device: {String(multimodalUploadResult.device)}</div>
                    <div>timing: {multimodalUploadResult.timing ? JSON.stringify(multimodalUploadResult.timing) : "none"}</div>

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
                      </div>
                    )}
                  </div>
                )}

                {uploadWarnings.length > 0 && (
                  <div className="mt-4 rounded-xl bg-amber-500/10 border border-amber-400/30 p-3 text-xs text-amber-200">
                    <div className="font-semibold mb-1">Warnings</div>
                    {uploadWarnings.map(function (w, idx) {
                      return <div key={idx}>- {w}</div>;
                    })}
                  </div>
                )}

                {multimodalUploadError && (
                  <div className="mt-4 rounded-xl bg-red-500/10 border border-red-400/30 p-3 text-xs text-red-200">
                    <div className="font-semibold mb-1">Upload Error</div>
                    <div>code: {String(multimodalUploadError.code || "unknown_error")}</div>
                    <div>message: {String(multimodalUploadError.message || "Unknown error")}</div>
                    {multimodalUploadError.details && (
                      <div>details: {JSON.stringify(multimodalUploadError.details)}</div>
                    )}
                  </div>
                )}
              </div>
            </div>
          }
        />
      </main>

      {/* ── Footer ── */}
      <footer className="mt-16 mb-4 text-slate-600 text-[10px] text-center uppercase tracking-[0.25em] relative z-10">
        AMAC Multimodal v2 &bull; Research Prototype 2026
      </footer>
    </div>
  );
}
