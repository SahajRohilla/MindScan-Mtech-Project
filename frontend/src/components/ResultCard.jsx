// frontend/src/components/ResultCard.jsx

const DISORDER_STYLES = {
  Depression: {
    bg:     "bg-red-50",
    border: "border-red-300",
    badge:  "bg-red-100 text-red-800",
    bar:    "bg-red-500",
    icon:   "😔"
  },
  Anxiety: {
    bg:     "bg-amber-50",
    border: "border-amber-300",
    badge:  "bg-amber-100 text-amber-800",
    bar:    "bg-amber-500",
    icon:   "😰"
  },
  PTSD: {
    bg:     "bg-purple-50",
    border: "border-purple-300",
    badge:  "bg-purple-100 text-purple-800",
    bar:    "bg-purple-500",
    icon:   "🧩"
  },
  Normal: {
    bg:     "bg-green-50",
    border: "border-green-300",
    badge:  "bg-green-100 text-green-800",
    bar:    "bg-green-500",
    icon:   "✅"
  },
  Uncertain: {
    bg:     "bg-gray-50",
    border: "border-gray-300",
    badge:  "bg-gray-100 text-gray-700",
    bar:    "bg-gray-400",
    icon:   "❓"
  }
};

export default function ResultCard({ result }) {
  const {
    disorder,
    confidence,
    uncertain,
    all_probabilities,
    clinical_summary
  } = result;

  const style = DISORDER_STYLES[disorder]
    ?? DISORDER_STYLES["Uncertain"];

  return (
    <div className={`rounded-xl border-2 p-5 space-y-4
                     ${style.bg} ${style.border}`}>

      {/* ── Header ── */}
      <div className="flex items-center
                      justify-between">
        <div className="flex items-center gap-2">
          <span className="text-2xl">{style.icon}</span>
          <div>
            <p className="text-xs text-gray-500 uppercase
                          tracking-wide font-medium">
              Detected Disorder
            </p>
            <span className={`text-xl font-bold
                              px-3 py-0.5 rounded-full
                              ${style.badge}`}>
              {disorder}
            </span>
          </div>
        </div>

        {/* Confidence */}
        <div className="text-right">
          <p className="text-xs text-gray-500">Confidence</p>
          <p className="text-2xl font-bold text-gray-800">
            {(confidence * 100).toFixed(1)}%
          </p>
        </div>
      </div>

      {/* ── Uncertain Warning ── */}
      {uncertain && (
        <div className="flex items-center gap-2 p-3
                        bg-yellow-50 border border-yellow-300
                        rounded-lg text-yellow-800 text-sm">
          <span>⚠️</span>
          <span>
            Low confidence — manual clinical review advised
          </span>
        </div>
      )}

      {/* ── Confidence Bar ── */}
      <div>
        <div className="flex justify-between text-xs
                        text-gray-500 mb-1">
          <span>Confidence</span>
          <span>{(confidence * 100).toFixed(1)}%</span>
        </div>
        <div className="w-full bg-gray-200 rounded-full h-2">
          <div
            className={`h-2 rounded-full
                        transition-all duration-500
                        ${style.bar}`}
            style={{ width: `${confidence * 100}%` }}
          />
        </div>
      </div>

      {/* ── All Probabilities ── */}
      <div>
        <p className="text-xs font-semibold text-gray-600
                      mb-2 uppercase tracking-wide">
          All Class Probabilities
        </p>
        <div className="space-y-1.5">
          {Object.entries(all_probabilities)
            .sort((a, b) => b[1] - a[1])
            .map(([label, prob]) => {
              const s = DISORDER_STYLES[label]
                ?? DISORDER_STYLES["Uncertain"];
              return (
                <div key={label}
                     className="flex items-center gap-2">
                  <span className="text-xs w-20
                                   text-gray-600">
                    {label}
                  </span>
                  <div className="flex-1 bg-gray-200
                                  rounded-full h-1.5">
                    <div
                      className={`h-1.5 rounded-full
                                  ${s.bar}`}
                      style={{ width: `${prob * 100}%` }}
                    />
                  </div>
                  <span className="text-xs text-gray-500
                                   w-10 text-right">
                    {(prob * 100).toFixed(1)}%
                  </span>
                </div>
              );
            })}
        </div>
      </div>

      {/* ── Clinical Summary ── */}
      <div className="p-3 bg-white rounded-lg
                      border border-gray-200">
        <p className="text-xs font-semibold text-gray-600
                      uppercase tracking-wide mb-1">
          Clinical Summary
        </p>
        <p className="text-sm text-gray-700 leading-relaxed">
          {clinical_summary}
        </p>
      </div>
    </div>
  );
}