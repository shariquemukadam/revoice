/* ── VideoFeed.jsx ── global component, no import/export ── */

function VideoFeed({ onData, onRecordedBlob }) {
  const { useState, useRef, useCallback } = React;
  const videoRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const [isRecording, setIsRecording] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [holdTime, setHoldTime] = useState(0);
  const [lastRecordedBlob, setLastRecordedBlob] = useState(null);
  const [lastRecordedBlobSize, setLastRecordedBlobSize] = useState(0);
  const [isPreprocessChecking, setIsPreprocessChecking] = useState(false);
  const [preprocessCheckResult, setPreprocessCheckResult] = useState(null);
  const [preprocessCheckError, setPreprocessCheckError] = useState(null);
  const holdInterval = useRef(null);

  const initStream = async () => {
    if (streamRef.current) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" },
        audio: true,
      });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
      setCameraReady(true);
    } catch (err) {
      console.error("Camera error:", err);
      alert("Camera & microphone access is required.");
    }
  };

  const startRecording = useCallback(async () => {
    if (isRecording || mediaRecorderRef.current) return;
    await initStream();
    if (!streamRef.current) return;

    chunksRef.current = [];
    const mimeType = MediaRecorder.isTypeSupported("video/webm; codecs=vp9,opus")
      ? "video/webm; codecs=vp9,opus"
      : "video/webm";
    const recorder = new MediaRecorder(streamRef.current, { mimeType });

    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
    };

    recorder.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: mimeType });
      if (blob.size > 0) {
        setLastRecordedBlob(blob);
        setLastRecordedBlobSize(blob.size);
        if (typeof onRecordedBlob === "function") {
          onRecordedBlob(blob);
        }
        onData(blob);
      }
    };

    recorder.start();
    mediaRecorderRef.current = recorder;
    setIsRecording(true);
    setHoldTime(0);
    holdInterval.current = setInterval(() => setHoldTime((t) => t + 0.1), 100);
  }, [onData, onRecordedBlob]);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      mediaRecorderRef.current = null;
      setIsRecording(false);
      clearInterval(holdInterval.current);
    }
  }, [isRecording]);

  const runPreprocessCheck = useCallback(async () => {
    if (!lastRecordedBlob || isRecording || isPreprocessChecking) return;
    setIsPreprocessChecking(true);
    setPreprocessCheckResult(null);
    setPreprocessCheckError(null);

    try {
      const formData = new FormData();
      formData.append("video_file", lastRecordedBlob, "browser_capture.webm");

      const resp = await fetch("/api/inference/video/preprocess-check", {
        method: "POST",
        body: formData,
      });

      let body = null;
      try {
        body = await resp.json();
      } catch (_err) {
        body = {
          detail: {
            code: "invalid_json",
            message: "Backend did not return JSON.",
          },
        };
      }

      if (!resp.ok) {
        setPreprocessCheckError(body.detail || {
          code: "request_failed",
          message: "Preprocess check request failed.",
          details: {},
        });
      } else {
        setPreprocessCheckResult(body);
      }
    } catch (err) {
      setPreprocessCheckError({
        code: "request_exception",
        message: String(err && err.message ? err.message : err),
        details: {},
      });
    } finally {
      setIsPreprocessChecking(false);
    }
  }, [lastRecordedBlob, isRecording, isPreprocessChecking]);

  const diag = preprocessCheckResult
    ? preprocessCheckResult.lip_preprocess_diagnostics || {}
    : preprocessCheckError
      ? preprocessCheckError.details || {}
      : null;

  const decodedFrameCount = preprocessCheckResult && preprocessCheckResult.decoded_frame_count != null
    ? preprocessCheckResult.decoded_frame_count
    : diag && diag.decoded_frame_count;
  const fpsValue = preprocessCheckResult && preprocessCheckResult.fps != null
    ? preprocessCheckResult.fps
    : diag && diag.fps;
  const durationEstimateMs = preprocessCheckResult && preprocessCheckResult.duration_estimate_ms != null
    ? preprocessCheckResult.duration_estimate_ms
    : diag && diag.duration_estimate_ms;
  const timestampAvailability = preprocessCheckResult && preprocessCheckResult.timestamp_availability != null
    ? preprocessCheckResult.timestamp_availability
    : diag && diag.timestamp_availability;
  const mediapipeAvailable = preprocessCheckResult && preprocessCheckResult.mediapipe_available != null
    ? preprocessCheckResult.mediapipe_available
    : diag && diag.mediapipe_available;
  const lipPreprocessingAvailable = preprocessCheckResult && preprocessCheckResult.lip_preprocessing_available != null
    ? preprocessCheckResult.lip_preprocessing_available
    : diag && diag.lip_preprocessing_available;

  return (
    <div className="bg-white/5 backdrop-blur-md rounded-3xl p-6 w-full max-w-3xl relative overflow-hidden border border-white/10">
      <div className="absolute -top-20 -left-20 w-40 h-40 bg-purple-500/10 rounded-full blur-3xl pointer-events-none" />
      <h2 className="text-xs font-bold text-slate-400 uppercase tracking-[0.2em] mb-4 flex items-center gap-2">
        <span className="text-purple-400">
          <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
          </svg>
        </span>
        Live Video Input
      </h2>

      {/* Video viewport */}
      <div className="relative overflow-hidden rounded-2xl bg-black aspect-video border border-slate-700/40 shadow-inner">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="w-full h-full object-cover"
        />
        {!cameraReady && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-900/80 backdrop-blur-sm gap-3">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-12 h-12 text-slate-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
            </svg>
            <p className="text-slate-500 text-sm">Camera Standby</p>
          </div>
        )}

        {/* Recording indicator */}
        {isRecording && (
          <div className="absolute top-3 right-3 flex items-center gap-2 bg-red-600/90 backdrop-blur rounded-full px-3 py-1 text-xs font-bold text-white">
            <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
            REC {holdTime.toFixed(1)}s
          </div>
        )}
      </div>

      {/* Hold-to-Record button */}
      <div className="mt-6 relative flex justify-center">
        <button
          onMouseDown={startRecording}
          onMouseUp={stopRecording}
          onTouchStart={startRecording}
          onTouchEnd={stopRecording}
          onContextMenu={(e) => { e.preventDefault(); return false; }}
          style={{ userSelect: "none", WebkitUserSelect: "none", touchAction: "none" }}
          className={`relative w-full py-4 rounded-2xl font-bold text-lg transition-all transform active:scale-[0.97] shadow-xl
            ${isRecording
              ? "bg-gradient-to-r from-red-600 to-red-500 text-white shadow-red-500/30 animate-glow"
              : "bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white shadow-blue-600/20 hover:shadow-blue-500/40"
            }`}
        >
          <span className="flex items-center justify-center gap-3">
            {isRecording ? (
              <>
                <span className="relative w-3 h-3 rounded-full bg-white rec-ring" />
                Release to Send &middot; {holdTime.toFixed(1)}s
              </>
            ) : (
              <>
                <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
                </svg>
                Hold to Record
              </>
            )}
          </span>
        </button>
      </div>

      <p className="mt-3 text-xs text-slate-500 text-center">
        {isRecording
          ? "Recording video + audio — release when done."
          : "Press and hold the button, then speak the phrase clearly."}
      </p>

      <div className="mt-5 rounded-2xl border border-sky-500/20 bg-sky-500/5 p-4">
        <h3 className="text-[11px] font-bold text-sky-300 uppercase tracking-[0.18em]">
          Browser Video Preprocess Check (Temporary Dev Action)
        </h3>
        <p className="mt-2 text-xs text-slate-400">
          This validates browser-recorded video preprocessing only. It does not run full multimodal browser inference.
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Step: hold-to-record, release, then run this check on the captured WebM blob.
        </p>

        <div className="mt-3 flex flex-wrap items-center gap-3">
          <button
            onClick={runPreprocessCheck}
            disabled={!lastRecordedBlob || isRecording || isPreprocessChecking}
            className={
              "px-4 py-2 rounded-xl font-semibold text-sm transition-colors " +
              (!lastRecordedBlob || isRecording || isPreprocessChecking
                ? "bg-slate-700 text-slate-400 cursor-not-allowed"
                : "bg-sky-600 hover:bg-sky-500 text-white")
            }
          >
            {isPreprocessChecking ? "Checking..." : "Validate Video Preprocess"}
          </button>
          <span className="text-xs text-slate-400">
            Last capture: {lastRecordedBlob ? (lastRecordedBlobSize + " bytes") : "none"}
          </span>
        </div>

        {diag && (
          <div className="mt-3 rounded-xl bg-slate-900/60 border border-slate-700/50 p-3 text-xs text-slate-300">
            <div>decoded_frame_count: {String(decodedFrameCount)}</div>
            <div>fps: {String(fpsValue)}</div>
            <div>duration_estimate_ms: {String(durationEstimateMs)}</div>
            <div>timestamp_availability: {String(timestampAvailability)}</div>
            <div>mediapipe_available: {String(mediapipeAvailable)}</div>
            <div>lip_preprocessing_available: {String(lipPreprocessingAvailable)}</div>
            <div>processed_frame_count: {String(diag.processed_frame_count)}</div>
            <div>detection_success_count: {String(diag.detection_success_count)}</div>
            <div>fallback_count: {String(diag.fallback_count)}</div>
            <div>failed_detection_count: {String(diag.failed_detection_count)}</div>
            <div>timestamp_count: {String(diag.timestamp_count)}</div>
            <div>pixel_min: {String(diag.pixel_min)}</div>
            <div>pixel_max: {String(diag.pixel_max)}</div>
            <div>output_shape: {Array.isArray(diag.output_shape) ? JSON.stringify(diag.output_shape) : String(diag.output_shape)}</div>
          </div>
        )}

        {preprocessCheckError && (
          <div className="mt-3 rounded-xl bg-red-500/10 border border-red-400/30 p-3 text-xs text-red-200">
            <div className="font-semibold mb-1">Preprocess Check Error</div>
            <div>code: {String(preprocessCheckError.code || "unknown_error")}</div>
            <div>message: {String(preprocessCheckError.message || "Unknown error")}</div>
          </div>
        )}
      </div>
    </div>
  );
}
