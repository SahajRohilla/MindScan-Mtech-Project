// frontend/src/App.jsx

import { useState } from "react";
import InputForm     from "./components/InputForm";
import ResultCard    from "./components/ResultCard";
import SHAPChart     from "./components/SHAPChart";
import AttentionMap  from "./components/AttentionMap";
import SeverityBadge from "./components/SeverityBadge";
import { predict, getAttention } from "./api/client";

export default function App() {
  const [loading,    setLoading]    = useState(false);
  const [result,     setResult]     = useState(null);
  const [attention,  setAttention]  = useState(null);
  const [error,      setError]      = useState(null);

  async function handleSubmit({ text, phqScore, explain }) {
    setLoading(true);
    setError(null);
    setResult(null);
    setAttention(null);

    try {
      // Run prediction + attention in parallel
      const [predRes, attnRes] = await Promise.all([
        predict(text, phqScore, explain),
        getAttention(text)
      ]);

      setResult(predRes);
      setAttention(attnRes);
    } catch (err) {
      setError(
        err?.response?.data?.detail ||
        "Something went wrong. Is the API running?"
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-gray-50">

      {/* ── Header ── */}
      <header className="bg-[#0D1B3E] text-white py-4 px-6
                         flex items-center gap-3 shadow-md">
        <span className="text-2xl">🧠</span>
        <div>
          <h1 className="text-xl font-bold tracking-wide">
            MINDSCAN
          </h1>
          <p className="text-xs text-teal-300">
            Mental Health Detection · Severity Classification ·
            Explainable BioBERT
          </p>
        </div>
        <span className="ml-auto text-xs text-gray-400">
          Clinical Decision Support Tool · BITS Pilani
        </span>
      </header>

      {/* ── Main ── */}
      <main className="max-w-7xl mx-auto px-4 py-8
                       grid grid-cols-1 lg:grid-cols-2 gap-8">

        {/* ── Left: Input ── */}
        <div>
          <InputForm
            onSubmit={handleSubmit}
            loading={loading}
          />

          {/* Error */}
          {error && (
            <div className="mt-4 p-4 bg-red-50 border
                            border-red-300 rounded-lg
                            text-red-700 text-sm">
              ⚠️ {error}
            </div>
          )}

          {/* Disclaimer */}
          <p className="mt-4 text-xs text-gray-400 leading-relaxed">
            ⚕️ MINDSCAN is a research prototype. Predictions are
            AI-assisted and must be reviewed by a qualified mental
            health professional before any clinical decision is made.
          </p>
        </div>

        {/* ── Right: Results ── */}
        <div className="space-y-6">
          {result && (
            <>
              <ResultCard result={result} />
              <SeverityBadge
                severity={result.severity.severity}
                method={result.severity.method}
                confidence={result.severity.confidence}
              />
              {result.top_positive_words?.length > 0 && (
                <SHAPChart
                  positiveWords={result.top_positive_words}
                  negativeWords={result.top_negative_words}
                  dsm5Words={result.dsm5_aligned_words}
                  label={result.disorder}
                />
              )}
              {attention && (
                <AttentionMap data={attention} />
              )}
            </>
          )}

          {/* Placeholder */}
          {!result && !loading && (
            <div className="h-64 flex items-center
                            justify-center border-2
                            border-dashed border-gray-200
                            rounded-xl text-gray-400 text-sm">
              Results will appear here after analysis
            </div>
          )}

          {/* Loading */}
          {loading && (
            <div className="h-64 flex flex-col items-center
                            justify-center gap-3">
              <div className="w-10 h-10 border-4
                              border-teal-500
                              border-t-transparent
                              rounded-full animate-spin" />
              <p className="text-sm text-gray-500">
                Analyzing clinical text...
              </p>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}