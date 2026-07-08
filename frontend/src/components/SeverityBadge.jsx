// frontend/src/components/SeverityBadge.jsx

const SEVERITY_STYLES = {
  Mild: {
    bg:   "bg-yellow-100",
    text: "text-yellow-800",
    border: "border-yellow-300",
    icon: "🟡",
    desc: "Mild symptoms — monitoring recommended"
  },
  Moderate: {
    bg:   "bg-orange-100",
    text: "text-orange-800",
    border: "border-orange-300",
    icon: "🟠",
    desc: "Moderate symptoms — professional consultation advised"
  },
  Severe: {
    bg:   "bg-red-100",
    text: "text-red-800",
    border: "border-red-300",
    icon: "🔴",
    desc: "Severe symptoms — urgent clinical attention required"
  },
  None: {
    bg:   "bg-green-100",
    text: "text-green-800",
    border: "border-green-300",
    icon: "🟢",
    desc: "No significant severity indicators detected"
  },
  Uncertain: {
    bg:   "bg-gray-100",
    text: "text-gray-700",
    border: "border-gray-300",
    icon: "⬜",
    desc: "Confidence too low — manual review required"
  },
  Unknown: {
    bg:   "bg-gray-100",
    text: "text-gray-700",
    border: "border-gray-300",
    icon: "❓",
    desc: "Severity could not be determined"
  }
};

export default function SeverityBadge({
  severity,
  method,
  confidence
}) {
  const style = SEVERITY_STYLES[severity]
    ?? SEVERITY_STYLES["Unknown"];

  return (
    <div className={`rounded-xl border-2 p-4
                     ${style.bg} ${style.border}`}>

      {/* ── Header ── */}
      <p className="text-xs text-gray-500 uppercase
                    tracking-wide font-medium mb-2">
        Severity Estimation
      </p>

      <div className="flex items-center
                      justify-between">
        {/* Badge */}
        <div className="flex items-center gap-2">
          <span className="text-2xl">{style.icon}</span>
          <span className={`text-xl font-bold
                            ${style.text}`}>
            {severity}
          </span>
        </div>

        {/* Confidence */}
        {confidence !== null &&
         confidence !== undefined && (
          <div className="text-right">
            <p className="text-xs text-gray-500">
              Confidence
            </p>
            <p className={`text-lg font-bold ${style.text}`}>
              {(confidence * 100).toFixed(0)}%
            </p>
          </div>
        )}
      </div>

      {/* Description */}
      <p className={`text-sm mt-2 ${style.text}`}>
        {style.desc}
      </p>

      {/* Method */}
      <div className="mt-3 flex items-center gap-1.5">
        <span className="text-xs text-gray-400">
          Method:
        </span>
        <span className="text-xs font-medium
                         text-gray-600 bg-white
                         px-2 py-0.5 rounded-full
                         border border-gray-200">
          {method}
        </span>
      </div>

      {/* PHQ-9 Scale Reference */}
      <div className="mt-3 pt-3 border-t border-white/60">
        <p className="text-xs text-gray-500 mb-1.5">
          PHQ-9 Scale Reference
        </p>
        <div className="flex gap-1">
          {[
            { label: "None",     range: "0-4",  color: "bg-green-400"  },
            { label: "Mild",     range: "5-9",  color: "bg-yellow-400" },
            { label: "Moderate", range: "10-14",color: "bg-orange-400" },
            { label: "Severe",   range: "15+",  color: "bg-red-400"    },
          ].map(s => (
            <div key={s.label}
                 className="flex-1 text-center">
              <div className={`h-1.5 rounded-full
                               ${s.color} mb-1`} />
              <p className="text-[10px] text-gray-500">
                {s.label}
              </p>
              <p className="text-[10px] text-gray-400">
                {s.range}
              </p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}