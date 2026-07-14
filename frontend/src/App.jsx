import React, { useState } from "react";
import "./App.css";

const STAGE_LABELS = {
  ingest_preprocess: "Ingest & Preprocess",
  crater_detection: "Crater Detection",
  depth_estimation: "Depth Estimation",
  psr_detection: "PSR Detection",
  postprocess_exports: "Postprocess & Export",
};

function StageIndicator({ stages }) {
  const order = Object.keys(STAGE_LABELS);
  return (
    <div className="pipeline-stages">
      {order.map((key) => {
        const val = (stages?.[key] || "pending").toLowerCase();
        const isCompleted = val === "completed";
        const isProcessing = val === "processing";
        const cls = isCompleted ? "completed" : isProcessing ? "processing" : "";
        return (
          <div key={key} className={`stage-item ${cls}`}>
            <div className="stage-dot" />
            <span className="stage-name">{STAGE_LABELS[key]}</span>
            <span className="stage-status-badge">
              {isCompleted ? "✓ Done" : isProcessing ? "Running…" : "Pending"}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function MetricsRow({ summary }) {
  return (
    <div className="results-grid">
      <div className="metric-card">
        <div className="metric-val accent">{summary.craters_detected}</div>
        <div className="metric-label">Craters Detected</div>
      </div>
      <div className="metric-card">
        <div className="metric-val gold">
          {summary.craters_detected > 0
            ? (summary.depth_estimates.reduce((s, c) => s + c.depth_meters, 0) / summary.depth_estimates.length).toFixed(1)
            : "—"}
        </div>
        <div className="metric-label">Avg Depth (m)</div>
      </div>
      <div className="metric-card">
        <div className="metric-val purple">{summary.psr_shadow_tiles}</div>
        <div className="metric-label">PSR Regions</div>
      </div>
      <div className="metric-card">
        <div className="metric-val success">
          {summary.craters_detected > 0
            ? Math.max(...summary.depth_estimates.map((c) => c.radius))
            : "—"}
          <span style={{ fontSize: "1rem", fontWeight: 500, color: "var(--text-secondary)" }}>px</span>
        </div>
        <div className="metric-label">Largest Radius</div>
      </div>
    </div>
  );
}

function CraterTable({ craters }) {
  if (!craters || craters.length === 0) {
    return <p style={{ color: "var(--text-muted)", fontSize: "0.875rem", textAlign: "center", padding: "20px 0" }}>No crater data to display.</p>;
  }
  return (
    <div className="table-wrapper">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Center X</th>
            <th>Center Y</th>
            <th>Radius (px)</th>
            <th>Depth (m)</th>
            <th>PSR</th>
          </tr>
        </thead>
        <tbody>
          {craters.map((c, i) => (
            <tr key={i}>
              <td style={{ color: "var(--text-muted)" }}>{i + 1}</td>
              <td>{c.x}</td>
              <td>{c.y}</td>
              <td>{c.radius}</td>
              <td style={{ fontWeight: 600, color: "var(--gold)" }}>{c.depth_meters?.toFixed(1)}</td>
              <td>
                <span className={`psr-badge ${c.is_psr ? "psr-yes" : "psr-no"}`}>
                  {c.is_psr ? "✦ PSR" : "Clear"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [isDragOver, setIsDragOver] = useState(false);

  async function onSubmit(e) {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("dem_file", file);

      const resp = await fetch("/api/process-dem", {
        method: "POST",
        body: formData,
      });

      if (!resp.ok) throw new Error(`Server error: ${resp.status} ${resp.statusText}`);
      const data = await resp.json();
      setResult(data);
    } catch (err) {
      setError(err.message || String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-wrapper">
      {/* Header */}
      <header className="header">
        <div className="header-logo">
          <div className="logo-icon" />
          <span className="logo-text">LunarAI</span>
        </div>
        <span className="header-badge">Deep Learning Pipeline</span>
      </header>

      {/* Hero */}
      <section className="hero">
        <div className="hero-tag">🌕 Planetary Science × AI</div>
        <h1>
          Lunar Crater Detection &<br />
          <span>Topography Analysis</span>
        </h1>
        <p className="hero-sub">
          Upload a DEM or satellite image to automatically detect craters, estimate depths, and identify Permanently Shadowed Regions using our Deep Learning pipeline.
        </p>
      </section>

      {/* Stats Row */}
      <div className="stats-row">
        <div className="stat-card">
          <div className="stat-val">U-Net</div>
          <div className="stat-lbl">DL Architecture</div>
        </div>
        <div className="stat-card">
          <div className="stat-val">224×224</div>
          <div className="stat-lbl">Input Resolution</div>
        </div>
        <div className="stat-card">
          <div className="stat-val">5</div>
          <div className="stat-lbl">Pipeline Stages</div>
        </div>
        <div className="stat-card">
          <div className="stat-val">PSR</div>
          <div className="stat-lbl">Shadow Detection</div>
        </div>
      </div>

      {/* Main Grid */}
      <main className="main-content">

        {/* Upload Card */}
        <div className="card">
          <p className="card-title">Upload DEM / Image</p>
          <form onSubmit={onSubmit}>
            <div
              className={`upload-zone ${isDragOver ? "active" : ""}`}
              onDragOver={(e) => { e.preventDefault(); setIsDragOver(true); }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={(e) => { e.preventDefault(); setIsDragOver(false); setFile(e.dataTransfer.files?.[0] || null); }}
            >
              <input
                id="dem-file-input"
                type="file"
                accept=".tif,.tiff,.img,.nc,.h5,.png,.jpg,.jpeg"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
              />
              <span className="upload-icon">🛰</span>
              <div className="upload-label">
                <strong>Drag & drop</strong> or click to browse<br />
              </div>
              <div className="upload-hint">.tif · .img · .nc · .h5 · .png · .jpg</div>
            </div>

            {file && (
              <div className="upload-filename">
                <span>📄</span>
                <span>{file.name}</span>
                <span style={{ marginLeft: "auto", color: "var(--text-muted)", fontSize: "0.75rem" }}>
                  {(file.size / 1024).toFixed(1)} KB
                </span>
              </div>
            )}

            <button id="process-btn" className="btn-primary" type="submit" disabled={!file || loading}>
              {loading ? (
                <><span className="spinner" /> Analyzing…</>
              ) : (
                "⚡ Run Detection Pipeline"
              )}
            </button>
          </form>
        </div>

        {/* Pipeline Stages Card */}
        <div className="card">
          <p className="card-title">Pipeline Stages</p>
          <StageIndicator stages={result?.stages} />
          {result && (
            <div style={{ marginTop: 18, padding: "12px 16px", background: "rgba(34,197,94,0.07)", border: "1px solid rgba(34,197,94,0.2)", borderRadius: "var(--radius-sm)", fontSize: "0.82rem", color: "#86efac" }}>
              ✓ Job ID: <span style={{ fontFamily: "monospace", opacity: 0.7 }}>{result.job_id}</span>
            </div>
          )}
          {!result && !loading && (
            <div style={{ marginTop: 12, padding: "12px 16px", background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.06)", borderRadius: "var(--radius-sm)", fontSize: "0.82rem", color: "var(--text-muted)", textAlign: "center" }}>
              Upload a file and run the pipeline to see stage progress.
            </div>
          )}
        </div>

        {/* Error */}
        {error && (
          <div className="error-banner full-width">
            <span>⚠️</span>
            <div>
              <strong>Pipeline Error</strong><br />
              <span style={{ opacity: 0.8 }}>{error}</span>
            </div>
          </div>
        )}

        {/* Results */}
        {result && result.summary && (
          <div className="card full-width">
            <p className="card-title">Detection Results — {result.summary.filename}</p>
            <MetricsRow summary={result.summary} />
            <p className="card-title" style={{ marginBottom: 12 }}>Crater Detail Table</p>
            <CraterTable craters={result.summary.depth_estimates} />
            {result.summary.message && (
              <div style={{ marginTop: 16, fontSize: "0.78rem", color: "var(--text-muted)", textAlign: "right" }}>
                ℹ️ {result.summary.message}
              </div>
            )}
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="footer">
        LunarAI · Crater Depth & Topography Analysis ·{" "}
        <a href="https://nasa.gov" target="_blank" rel="noreferrer">NASA Data Sources</a>
      </footer>
    </div>
  );
}
