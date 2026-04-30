/* ── MetricsPanel.jsx ── global component, no import/export ── */

function MetricsPanel({ visual, audio, feedback, isProcessing, wordDiff }) {
  const { useMemo } = React;

  const overallScore = useMemo(
    () => Math.round((visual + audio) / 2),
    [visual, audio]
  );

  const scoreColor = (v) =>
    v >= 80 ? "text-emerald-400" : v >= 50 ? "text-amber-400" : "text-red-400";
  const barColor = (v) =>
    v >= 80 ? "bg-emerald-500" : v >= 50 ? "bg-amber-500" : "bg-red-500";
  const barGlow = (v) =>
    v >= 80 ? "shadow-emerald-500/40" : v >= 50 ? "shadow-amber-500/40" : "shadow-red-500/40";

  const diff = wordDiff || [];

  return (
    <div className="flex flex-col gap-6 w-full max-w-3xl">
      {/* ── Score Cards ── */}
      <div className="bg-white/5 backdrop-blur-md rounded-3xl p-6 border border-white/10 relative overflow-hidden">
        <div className="absolute -bottom-16 -right-16 w-32 h-32 bg-emerald-500/10 rounded-full blur-3xl pointer-events-none" />
        <h2 className="text-xs font-bold text-slate-400 uppercase tracking-[0.2em] mb-6 flex items-center gap-2">
          <span className="text-emerald-400">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
            </svg>
          </span>
          Model Metrics
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Visual Score */}
          <div className="bg-slate-900/60 backdrop-blur-sm rounded-2xl p-5 border border-slate-700/30">
            <p className="text-[10px] text-slate-500 uppercase font-bold tracking-wider mb-3">
              Visual (Lips)
            </p>
            <div className="flex items-baseline gap-1 mb-3">
              <span className={"text-4xl font-extrabold font-mono transition-all duration-500 " + scoreColor(visual)}>{visual}</span>
              <span className="text-slate-600 font-bold text-sm">%</span>
            </div>
            <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
              <div className={"score-fill h-full rounded-full " + barColor(visual) + " shadow-sm " + barGlow(visual)} style={{ width: visual + "%" }} />
            </div>
          </div>

          {/* Audio Score */}
          <div className="bg-slate-900/60 backdrop-blur-sm rounded-2xl p-5 border border-slate-700/30">
            <p className="text-[10px] text-slate-500 uppercase font-bold tracking-wider mb-3">
              Audio (Speech)
            </p>
            <div className="flex items-baseline gap-1 mb-3">
              <span className={"text-4xl font-extrabold font-mono transition-all duration-500 " + scoreColor(audio)}>{audio}</span>
              <span className="text-slate-600 font-bold text-sm">%</span>
            </div>
            <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
              <div className={"score-fill h-full rounded-full " + barColor(audio) + " shadow-sm " + barGlow(audio)} style={{ width: audio + "%" }} />
            </div>
          </div>

          {/* Overall / Combined */}
          <div className="bg-slate-900/60 backdrop-blur-sm rounded-2xl p-5 border border-slate-700/30 flex flex-col justify-between">
            <p className="text-[10px] text-slate-500 uppercase font-bold tracking-wider mb-3">
              Combined
            </p>
            <div className="flex items-baseline gap-1 mb-3">
              <span className={"text-4xl font-extrabold font-mono transition-all duration-500 " + scoreColor(overallScore)}>{overallScore}</span>
              <span className="text-slate-600 font-bold text-sm">%</span>
            </div>
            <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
              <div className="score-fill h-full rounded-full bg-gradient-to-r from-emerald-500 to-blue-500 shadow-sm" style={{ width: overallScore + "%" }} />
            </div>
          </div>
        </div>
      </div>

      {/* ── Transcription & Word Diff ── */}
      <div className="bg-white/5 backdrop-blur-md rounded-3xl p-6 border border-white/10 relative overflow-hidden">
        <div className="absolute -top-12 -left-12 w-24 h-24 bg-blue-500/10 rounded-full blur-2xl pointer-events-none" />
        <h2 className="text-xs font-bold text-slate-400 uppercase tracking-[0.2em] mb-4 flex items-center gap-2">
          <span className="text-blue-400">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
            </svg>
          </span>
          Transcription &amp; Feedback
        </h2>

        <div className="bg-slate-900/50 backdrop-blur-sm rounded-2xl p-6 border border-slate-700/20 min-h-[80px]">
          {isProcessing ? (
            <div className="flex items-center gap-3 text-slate-400">
              <svg className="animate-spin w-5 h-5 text-blue-400" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
              </svg>
              <span>Analyzing audio &amp; video&hellip;</span>
            </div>
          ) : diff.length > 0 ? (
            <div>
              <p className="text-[10px] text-slate-500 uppercase font-bold tracking-wider mb-3">
                Word-by-word comparison
              </p>
              <div className="flex flex-wrap gap-2 mb-4">
                {diff.map(function (d, i) {
                  if (d.status === "correct") {
                    return (
                      <span key={i} className="px-3 py-1.5 rounded-lg bg-emerald-500/15 text-emerald-300 text-sm font-medium border border-emerald-500/20">
                        {d.word}
                      </span>
                    );
                  }
                  if (d.status === "partial") {
                    return (
                      <span key={i} className="px-3 py-1.5 rounded-lg bg-amber-500/15 text-amber-300 text-sm font-medium border border-amber-500/20" title={"Expected: " + d.expected}>
                        <span className="opacity-50 mr-1 text-xs">{d.expected} →</span>
                        <span className="font-bold">{d.word}</span>
                      </span>
                    );
                  }
                  if (d.status === "wrong") {
                    return (
                      <span key={i} className="px-3 py-1.5 rounded-lg bg-red-500/20 text-red-400 text-sm font-medium border border-red-500/30" title={"Expected: " + d.expected}>
                        <span className="line-through opacity-60 mr-1">{d.expected}</span>
                        <span className="font-bold">{d.word}</span>
                      </span>
                    );
                  }
                  if (d.status === "missing") {
                    return (
                      <span key={i} className="px-3 py-1.5 rounded-lg bg-red-500/15 text-red-400/70 text-sm font-medium border border-red-500/20 border-dashed italic">
                        {d.expected} <span className="text-[10px]">(missing)</span>
                      </span>
                    );
                  }
                  /* extra */
                  return (
                    <span key={i} className="px-3 py-1.5 rounded-lg bg-amber-500/15 text-amber-400 text-sm font-medium border border-amber-500/20 italic">
                      +{d.word}
                    </span>
                  );
                })}
              </div>
              <p className="text-sm text-slate-400 italic">
                Transcribed: &ldquo;{feedback}&rdquo;
              </p>
            </div>
          ) : (
            <p className="text-xl text-slate-200 font-medium leading-relaxed italic">
              &ldquo;{feedback}&rdquo;
            </p>
          )}
        </div>
      </div>
    </div>
  );
}