// frontend/src/components/AttentionMap.jsx

export default function AttentionMap({ data }) {
  if (!data?.tokens?.length) return null;

  const { tokens, cls_attention, top_attended } = data;

  // First 24 tokens only (skip CLS, SEP, PAD)
  const filtered = tokens
    .map((t, i) => ({
      token: t,
      attn:  cls_attention[i] ?? 0
    }))
    .filter(t => !["[CLS]","[SEP]","[PAD]"].includes(t.token))
    .slice(0, 24);

  const maxAttn = Math.max(...filtered.map(t => t.attn));

  function getOpacity(val) {
    return Math.max(0.08, val / maxAttn);
  }

  function getTextColor(val) {
    return val / maxAttn > 0.5
      ? "text-white"
      : "text-gray-700";
  }

  return (
    <div className="bg-white rounded-xl border
                    border-gray-200 p-5 shadow-sm">

      {/* Header */}
      <h3 className="text-sm font-bold text-gray-800 mb-1">
        Attention Visualization
      </h3>
      <p className="text-xs text-gray-400 mb-4">
        Darker tokens received more attention from
        BioBERT's [CLS] token across all 12 encoder layers
      </p>

      {/* Token Grid */}
      <div className="flex flex-wrap gap-1.5 mb-5">
        {filtered.map((t, i) => (
          <span
            key={i}
            title={`Attention: ${t.attn.toFixed(4)}`}
            className={`px-2 py-1 rounded text-xs
                        font-medium cursor-default
                        transition-all ${getTextColor(t.attn)}`}
            style={{
              backgroundColor: `rgba(13, 148, 136,
                ${getOpacity(t.attn)})`
            }}
          >
            {t.token.replace("##", "")}
          </span>
        ))}
      </div>

      {/* Top Attended Tokens */}
      {top_attended?.length > 0 && (
        <div className="pt-3 border-t border-gray-100">
          <p className="text-xs font-semibold
                        text-gray-600 mb-2 uppercase
                        tracking-wide">
            Top Attended Tokens
          </p>
          <div className="space-y-1.5">
            {top_attended.slice(0, 6).map(([tok, val], i) => (
              <div key={i}
                   className="flex items-center gap-2">
                <span className="text-xs font-medium
                                 text-gray-700 w-28
                                 truncate">
                  {tok.replace("##", "")}
                </span>
                <div className="flex-1 bg-gray-100
                                rounded-full h-1.5">
                  <div
                    className="h-1.5 rounded-full bg-teal-500"
                    style={{
                      width: `${(val / maxAttn) * 100}%`
                    }}
                  />
                </div>
                <span className="text-xs text-gray-400
                                 w-14 text-right">
                  {val.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Color scale */}
      <div className="mt-4 pt-3 border-t border-gray-100
                      flex items-center gap-2">
        <span className="text-xs text-gray-400">Low</span>
        <div className="flex-1 h-2 rounded-full"
          style={{
            background:
              "linear-gradient(to right, " +
              "rgba(13,148,136,0.08), " +
              "rgba(13,148,136,1))"
          }}
        />
        <span className="text-xs text-gray-400">High</span>
        <span className="text-xs text-gray-400 ml-1">
          Attention
        </span>
      </div>
    </div>
  );
}