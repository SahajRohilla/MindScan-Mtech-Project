// frontend/src/components/InputForm.jsx

import { useState } from "react";

export default function InputForm({ onSubmit, loading }) {
  const [text,     setText]     = useState("");
  const [phqScore, setPhqScore] = useState("");
  const [explain,  setExplain]  = useState(true);

  function handleSubmit(e) {
    e.preventDefault();
    if (text.trim().length < 10) return;
    onSubmit({
      text:     text.trim(),
      phqScore: phqScore ? parseFloat(phqScore) : null,
      explain
    });
  }

  const charCount = text.length;
  const isReady   = charCount >= 10 && !loading;

  return (
    <form
      onSubmit={handleSubmit}
      className="bg-white rounded-xl shadow-sm
                 border border-gray-200 p-6 space-y-5"
    >
      {/* ── Title ── */}
      <div>
        <h2 className="text-lg font-bold text-gray-800">
          Clinical Text Analysis
        </h2>
        <p className="text-xs text-gray-500 mt-1">
          Enter patient interview transcript or
          counseling session text
        </p>
      </div>

      {/* ── Text Input ── */}
      <div>
        <label className="block text-sm font-medium
                          text-gray-700 mb-1">
          Clinical Text
          <span className="text-red-500 ml-1">*</span>
        </label>
        <textarea
          value={text}
          onChange={e => setText(e.target.value)}
          placeholder={
            "Enter clinical interview transcript or " +
            "counseling conversation text here...\n\n" +
            "Example: I have been feeling hopeless " +
            "for weeks. I lost interest in everything " +
            "I used to enjoy..."
          }
          rows={8}
          className="w-full border border-gray-300
                     rounded-lg px-3 py-2 text-sm
                     focus:outline-none focus:ring-2
                     focus:ring-teal-500
                     resize-none placeholder-gray-400"
        />
        <div className="flex justify-between mt-1">
          <span className="text-xs text-gray-400">
            Minimum 10 characters required
          </span>
          <span className={`text-xs font-medium ${
            charCount >= 10
              ? "text-teal-600"
              : "text-red-400"
          }`}>
            {charCount} chars
          </span>
        </div>
      </div>

      {/* ── PHQ-9 Score ── */}
      <div>
        <label className="block text-sm font-medium
                          text-gray-700 mb-1">
          PHQ-9 Score
          <span className="text-gray-400 font-normal ml-1">
            (optional — 0 to 27)
          </span>
        </label>
        <input
          type="number"
          value={phqScore}
          onChange={e => setPhqScore(e.target.value)}
          min={0}
          max={27}
          placeholder="e.g. 14"
          className="w-32 border border-gray-300
                     rounded-lg px-3 py-2 text-sm
                     focus:outline-none focus:ring-2
                     focus:ring-teal-500"
        />
        <p className="text-xs text-gray-400 mt-1">
          If provided, PHQ-9 score will be used for
          clinical severity estimation
        </p>
      </div>

      {/* ── SHAP Toggle ── */}
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={() => setExplain(!explain)}
          className={`relative w-11 h-6 rounded-full
                      transition-colors duration-200 ${
            explain ? "bg-teal-500" : "bg-gray-300"
          }`}
        >
          <span className={`absolute top-0.5 left-0.5
                            w-5 h-5 bg-white rounded-full
                            shadow transition-transform
                            duration-200 ${
            explain ? "translate-x-5" : "translate-x-0"
          }`} />
        </button>
        <div>
          <p className="text-sm font-medium text-gray-700">
            SHAP Explanation
          </p>
          <p className="text-xs text-gray-400">
            {explain
              ? "Word contributions will be computed"
              : "Faster — no explanation"
            }
          </p>
        </div>
      </div>

      {/* ── Submit ── */}
      <button
        type="submit"
        disabled={!isReady}
        className={`w-full py-3 rounded-lg font-semibold
                    text-sm transition-all duration-200 ${
          isReady
            ? "bg-[#0D1B3E] text-white hover:bg-[#1A3A6B]"
            : "bg-gray-200 text-gray-400 cursor-not-allowed"
        }`}
      >
        {loading ? (
          <span className="flex items-center
                           justify-center gap-2">
            <span className="w-4 h-4 border-2
                             border-white
                             border-t-transparent
                             rounded-full animate-spin" />
            Analyzing...
          </span>
        ) : (
          "🔍 Analyze Clinical Text"
        )}
      </button>
    </form>
  );
}