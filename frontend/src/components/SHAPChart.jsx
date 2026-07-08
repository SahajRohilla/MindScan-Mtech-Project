// frontend/src/components/SHAPChart.jsx

import {
  BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip,
  ReferenceLine, ResponsiveContainer, Cell
} from "recharts";

export default function SHAPChart({
  positiveWords,
  negativeWords,
  dsm5Words,
  label
}) {
  // Combine + sort by absolute value
  const allWords = [
    ...positiveWords,
    ...negativeWords
  ]
    .sort((a, b) => Math.abs(b.score) - Math.abs(a.score))
    .slice(0, 12)
    .reverse();

  const data = allWords.map(w => ({
    word:      w.word,
    score:     parseFloat(w.score.toFixed(4)),
    isDSM5:    dsm5Words.includes(w.word),
    isPositive: w.score > 0
  }));

  const CustomTooltip = ({ active, payload }) => {
    if (!active || !payload?.length) return null;
    const d = payload[0].payload;
    return (
      <div className="bg-white border border-gray-200
                      rounded-lg p-2 shadow text-xs">
        <p className="font-semibold text-gray-800">
          {d.word}
          {d.isDSM5 && (
            <span className="ml-1 text-teal-600">
              ★ DSM-5
            </span>
          )}
        </p>
        <p className={d.isPositive
          ? "text-green-600"
          : "text-red-500"
        }>
          SHAP: {d.score > 0 ? "+" : ""}{d.score}
        </p>
        <p className="text-gray-400 mt-0.5">
          {d.isPositive
            ? "Pushes toward prediction"
            : "Pushes away from prediction"
          }
        </p>
      </div>
    );
  };

  return (
    <div className="bg-white rounded-xl border
                    border-gray-200 p-5 shadow-sm">

      {/* Header */}
      <div className="flex items-center
                      justify-between mb-1">
        <h3 className="text-sm font-bold text-gray-800">
          SHAP Word Contributions
        </h3>
        <span className="text-xs text-gray-400">
          Predicted: {label}
        </span>
      </div>
      <p className="text-xs text-gray-400 mb-4">
        Green → pushes toward {label} |
        Red → pushes away |
        ★ → DSM-5 clinical indicator
      </p>

      {/* Chart */}
      <ResponsiveContainer width="100%" height={280}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 0, right: 50, left: 10, bottom: 0 }}
        >
          <CartesianGrid
            strokeDasharray="3 3"
            horizontal={false}
          />
          <XAxis
            type="number"
            tick={{ fontSize: 10 }}
            tickFormatter={v =>
              v > 0 ? `+${v}` : `${v}`
            }
          />
          <YAxis
            type="category"
            dataKey="word"
            tick={{ fontSize: 11 }}
            width={90}
          />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine x={0} stroke="#94A3B8" />
          <Bar dataKey="score" radius={[0, 4, 4, 0]}>
            {data.map((entry, i) => (
              <Cell
                key={i}
                fill={
                  entry.isDSM5
                    ? (entry.isPositive
                        ? "#0D9488"
                        : "#DC2626")
                    : (entry.isPositive
                        ? "#34D399"
                        : "#F87171")
                }
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      {/* DSM-5 Legend */}
      {dsm5Words.length > 0 && (
        <div className="mt-3 pt-3
                        border-t border-gray-100">
          <p className="text-xs text-gray-500 mb-1.5">
            ★ DSM-5 Aligned Clinical Indicators
          </p>
          <div className="flex flex-wrap gap-1.5">
            {dsm5Words.map(w => (
              <span
                key={w}
                className="text-xs px-2 py-0.5
                           bg-teal-50 text-teal-700
                           border border-teal-200
                           rounded-full font-medium"
              >
                {w}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}