/* ── PhraseChallenge.jsx ── global component, no import/export ── */

function PhraseChallenge({
  phrase,
  phraseIndex,
  totalPhrases,
  onNewPhrase,
  categories,
  selectedCategory,
  onCategoryChange,
  difficulty,
  customPhrase,
  onCustomPhraseChange,
}) {
  const { useState, useEffect } = React;
  const [animating, setAnimating] = useState(false);

  useEffect(() => {
    setAnimating(true);
    const t = setTimeout(() => setAnimating(false), 400);
    return () => clearTimeout(t);
  }, [phrase]);

  return (
    <div className="rv-phrase-card bg-white/95 backdrop-blur-md rounded-3xl p-8 w-full max-w-3xl text-center relative overflow-hidden border border-slate-200">
      {/* subtle gradient accent */}
      <div className="absolute -top-24 -right-24 w-48 h-48 bg-blue-500/10 rounded-full blur-3xl pointer-events-none" />
      <div className="absolute -bottom-24 -left-24 w-48 h-48 bg-emerald-500/10 rounded-full blur-3xl pointer-events-none" />

      <div className="relative z-10">
        <div className="flex items-center justify-center gap-3 mb-2">
          <span className="text-blue-700">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" />
            </svg>
          </span>
          <h2 className="rv-phrase-label text-xs font-bold text-slate-700 uppercase tracking-[0.2em]">
            Phrase Challenge
          </h2>
        </div>

        {phraseIndex != null && (
          <p className="rv-phrase-subtitle text-[11px] text-slate-600 mb-4 font-mono font-semibold">
            Sentence {phraseIndex + 1} of {totalPhrases}
          </p>
        )}

        <div className={`transition-all duration-300 ${animating ? 'opacity-0 translate-y-2' : 'opacity-100 translate-y-0'}`}>
          <p className="rv-target-phrase text-3xl md:text-4xl font-extrabold text-slate-950 leading-relaxed px-4">
            &ldquo;{phrase || "Loading..."}&rdquo;
          </p>
        </div>

        <button
          onClick={onNewPhrase}
          className="mt-6 px-6 py-2.5 rounded-full text-sm font-semibold transition-all
                     bg-gradient-to-r from-blue-600 to-blue-500 hover:from-blue-500 hover:to-blue-400
                     text-white shadow-lg shadow-blue-500/20 hover:shadow-blue-500/40
                     active:scale-95 transform"
        >
          Next Phrase &rarr;
        </button>

        <div className="rv-exercise-panel mt-6 text-left">
          <div className="flex flex-col gap-3 md:flex-row md:items-end">
            <label className="flex-1">
              <span className="block text-[11px] font-bold uppercase tracking-[0.14em] text-slate-600">
                Exercise category
              </span>
              <select
                value={selectedCategory || "number_letter_phrases"}
                onChange={function (event) {
                  onCategoryChange && onCategoryChange(String(event.target.value || "number_letter_phrases"));
                }}
                className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm font-semibold text-slate-900"
              >
                {Object.keys(categories || {}).map(function (key) {
                  var item = categories[key] || {};
                  return (
                    <option key={key} value={key}>
                      {item.label || key}
                    </option>
                  );
                })}
              </select>
            </label>
            <div className="rv-difficulty-badge">
              Difficulty: {String(difficulty || "Practice")}
            </div>
          </div>

          {selectedCategory === "custom_phrase" && (
            <label className="mt-3 block">
              <span className="block text-[11px] font-bold uppercase tracking-[0.14em] text-slate-600">
                Custom phrase
              </span>
              <input
                type="text"
                value={customPhrase || ""}
                onChange={function (event) {
                  onCustomPhraseChange && onCustomPhraseChange(event.target.value);
                }}
                placeholder="Type a phrase to practice"
                className="mt-1 w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm font-semibold text-slate-900"
              />
            </label>
          )}
        </div>
      </div>
    </div>
  );
}
