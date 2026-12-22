"use client";

/** Image with labelled bounding boxes and garment mask outlines. Boxes are normalised [x, y, w, h], polygons [[x, y], ...], both in original-image space. */
export default function AnnotatedImage({ src, detections = [], scanning = false }) {
  return (
    <div className={`stage ${scanning ? "analyzing" : ""}`}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt="Uploaded outfit" />
      {scanning && <div className="scanline" />}
      {!scanning && detections.some((d) => d.polygon && d.polygon.length > 2) && (
        <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true"
          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}>
          {detections.map((d, i) =>
            d.polygon && d.polygon.length > 2 ? (
              <polygon key={i} points={d.polygon.map((p) => p.join(",")).join(" ")}
                fill={d.colour && d.colour !== "unknown" ? d.hex : "#22d3ee"} fillOpacity="0.3"
                stroke="#22d3ee" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
            ) : null
          )}
        </svg>
      )}
      {!scanning &&
        detections.map((d, i) => (
          <div
            key={i}
            className="det-box"
            style={{ left: `${d.box[0] * 100}%`, top: `${d.box[1] * 100}%`, width: `${d.box[2] * 100}%`, height: `${d.box[3] * 100}%`, "--i": i }}
          >
            <span>
              <i style={{ background: d.hex }} />
              {d.colour && d.colour !== "unknown" ? d.colour + " " : ""}{d.name || d.label} · {Math.round(d.confidence * 100)}%
            </span>
          </div>
        ))}
    </div>
  );
}
