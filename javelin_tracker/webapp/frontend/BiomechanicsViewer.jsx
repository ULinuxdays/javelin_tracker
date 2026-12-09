/* eslint-disable no-undef */
/* global React, ReactDOM, Plotly */
/** @jsxRuntime classic */

(function () {
  'use strict';

  if (typeof React === 'undefined' || typeof ReactDOM === 'undefined') {
    console.error('BiomechanicsViewer: React not loaded.');
    return;
  }

  const { useCallback, useEffect, useMemo, useRef, useState } = React;

  function showToast(message, type = 'info') {
    const toast = document.getElementById('appToast');
    if (!toast) return;
    toast.classList.remove('success', 'error');
    if (type === 'success') toast.classList.add('success');
    if (type === 'error') toast.classList.add('error');
    toast.textContent = message;
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 3500);
  }

  function formatNumber(value, digits = 2) {
    const num = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(num)) return '—';
    return num.toFixed(digits);
  }

  async function fetchJson(url, options) {
    const response = await fetch(url, options);
    const text = await response.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch (_err) {
      data = null;
    }
    return { response, data, rawText: text };
  }

  function renderResponsivePlot(node, traces, layout) {
    Plotly.react(node, traces, layout, { displayModeBar: false, responsive: true });
    let observer;
    if ('ResizeObserver' in window) {
      let width = node.clientWidth;
      observer = new ResizeObserver(() => {
        const nextWidth = node.clientWidth;
        if (nextWidth && nextWidth !== width) {
          Plotly.Plots.resize(node).catch(() => {});
        }
        width = nextWidth;
      });
      observer.observe(node);
    }
    return () => {
      observer?.disconnect();
      Plotly.purge(node);
    };
  }

  function SeverityBadge({ status }) {
    const norm = String(status || '').toLowerCase();
    const cls =
      norm === 'good'
        ? 'severity-badge good'
        : norm === 'warning'
          ? 'severity-badge warning'
          : norm === 'poor'
            ? 'severity-badge poor'
            : 'severity-badge';

    const label =
      norm === 'good'
        ? 'good'
        : norm === 'warning'
          ? 'warning'
          : norm === 'poor'
            ? 'poor'
            : '—';

    return (
      <span className={cls}>
        <span className="severity-dot" aria-hidden="true" />
        {label}
      </span>
    );
  }

  function SkeletonLine({ style }) {
    return <div className="skeleton-line" style={style} />;
  }

  function IssuesCard({ comparison }) {
    const issues = Array.isArray(comparison?.top_issues) ? comparison.top_issues : [];
    const top = issues.slice(0, 5);
    const overall = comparison?.overall_score;

    return (
      <div className="biomech-card">
        <div className="biomech-card__header">
          <div>
            <h4>Issues</h4>
            <p className="muted small">Top deviations vs elite reference.</p>
          </div>
          <div className="biomech-score-pill" title="Overall score">
            {overall != null ? formatNumber(overall, 0) : '—'}
          </div>
        </div>
        {!top.length ? (
          <p className="muted small">No comparison issues available yet.</p>
        ) : (
          <ul className="biomech-issue-list">
            {top.map((issue, idx) => (
              <li key={idx} className="biomech-issue">
                <div className="biomech-issue__main">
                  <div className="biomech-issue__metric">{issue.metric || 'metric'}</div>
                  <div className="muted small">
                    z={formatNumber(issue.z_score, 2)} · score={formatNumber(issue.score, 0)}
                  </div>
                </div>
                <SeverityBadge status={issue.status} />
              </li>
            ))}
          </ul>
        )}
      </div>
    );
  }

  function TrackingQcCard({ report, sessionId, onSeekToFrame }) {
    const counts = report?.counts || {};
    const clusters = Array.isArray(report?.bad_frame_clusters) ? report.bad_frame_clusters : [];
    const worst = Array.isArray(report?.worst_joints) ? report.worst_joints : [];
    const bone = report?.bone_length_invariants || null;
    const lrSanity = report?.left_right_sanity || null;
    const flaggedSegments = Array.isArray(bone?.summary?.flagged_segments) ? bone.summary.flagged_segments : [];
    const topUnstableSegments = Array.isArray(bone?.summary?.top_unstable_segments) ? bone.summary.top_unstable_segments : [];
    const lrSwapTotal = Number(lrSanity?.swaps_total);
    const lrUncertainTotal = Number(lrSanity?.uncertain_total);
    const lrSwapPairs = Array.isArray(lrSanity?.top_swap_pairs_by_frame) ? lrSanity.top_swap_pairs_by_frame : [];

    return (
      <div className="biomech-card">
        <div className="biomech-card__header">
          <div>
            <h4>Tracking QC</h4>
            <p className="muted small">Confidence diagnostics for pose tracking.</p>
          </div>
          <div className="biomech-actions no-print">
            <a
              className="btn btn-ghost"
              href={`/api/sessions/${sessionId}/biomechanics/confidence-report`}
              target="_blank"
              rel="noreferrer"
            >
              Report
            </a>
            <a
              className="btn btn-ghost"
              href={`/api/sessions/${sessionId}/biomechanics/confidence-log`}
              target="_blank"
              rel="noreferrer"
              title="Only available when THROWS_TRACKER_POSE_CONFIDENCE_LOG=true"
            >
              Log
            </a>
          </div>
        </div>

        {!report ? (
          <p className="muted small">Confidence report not available yet.</p>
        ) : (
          <>
            <p className="muted small">
              Frames: {counts.total_frames ?? '—'} · missing pose: {counts.missing_pose_frames ?? '—'} · low-confidence:{' '}
              {counts.low_confidence_frames ?? '—'} · filtered snaps: {counts.outlier_suppressed_frames ?? '—'}
              {counts.max_missing_streak ? ` · max missing streak: ${counts.max_missing_streak}` : ''}
            </p>
            {worst.length ? (
              <p className="muted small">
                <strong>Worst joints:</strong> {worst.join(', ')}
              </p>
            ) : null}
            {Number.isFinite(lrSwapTotal) || Number.isFinite(lrUncertainTotal) ? (
              <p className="muted small">
                <strong>Left/right sanity:</strong> swaps corrected {Number.isFinite(lrSwapTotal) ? lrSwapTotal : '—'} ·
                uncertain {Number.isFinite(lrUncertainTotal) ? lrUncertainTotal : '—'}
                {lrSwapPairs.length ? ` · top: ${lrSwapPairs.map((p) => p?.pair).filter(Boolean).join(', ')}` : ''}
              </p>
            ) : null}
            {bone?.error ? <p className="muted small">Bone-length invariants unavailable: {bone.error}</p> : null}
            {flaggedSegments.length ? (
              <p className="muted small">
                <strong>Bone-length invariants flagged:</strong> {flaggedSegments.join(', ')} (see Report for details)
              </p>
            ) : topUnstableSegments.length ? (
              <p className="muted small">
                <strong>Most variable segments:</strong> {topUnstableSegments.join(', ')}
              </p>
            ) : null}
            {!clusters.length ? (
              <p className="muted small">No tracking dropouts detected.</p>
            ) : (
              <ul className="biomech-feedback-list">
                {clusters.slice(0, 6).map((c, idx) => (
                  <li key={idx} className="biomech-feedback">
                    <div className="biomech-feedback__head">
                      <div className="biomech-feedback__metric">
                        {c.type || 'cluster'} · frames {c.start_frame}–{c.end_frame}
                      </div>
                      {c.likely_cause ? <span className="muted small">{c.likely_cause}</span> : null}
                    </div>
                    {Array.isArray(c.worst_joints) && c.worst_joints.length ? (
                      <div className="muted small">
                        <strong>Worst joints:</strong> {c.worst_joints.join(', ')}
                      </div>
                    ) : null}
                    {Number.isFinite(Number(c.start_frame)) ? (
                      <button
                        type="button"
                        className="link-button no-print"
                        onClick={() => onSeekToFrame?.(Number(c.start_frame))}
                      >
                        Jump to {c.start_frame}
                      </button>
                    ) : null}
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
      </div>
    );
  }

  function _angleSeries(anglesData, angleName) {
    const rows = Array.isArray(anglesData) ? anglesData : [];
    const filtered = rows.filter((row) => row?.angle_name === angleName);
    const x = [];
    const y = [];
    for (const row of filtered) {
      const t = Number(row.timestamp_ms);
      const v = Number(row.value_degrees);
      if (!Number.isFinite(t) || !Number.isFinite(v)) continue;
      if (row.valid === false) continue;
      x.push(t);
      y.push(v);
    }
    return { x, y };
  }

  function _phaseWindowsMs(metrics, xFallback) {
    const pb = metrics?.phase_boundaries || {};
    const meta = metrics?.video_metadata || {};
    const fps = Number(meta.fps) || 30;
    const approach = Number(pb.approach_start_frame ?? 0);
    const delivery = Number(pb.delivery_start_frame ?? 0);
    const release = Number(pb.release_frame ?? 0);
    const frameToMs = (f) => (Number.isFinite(f) ? (f / fps) * 1000.0 : 0);

    const startMs = xFallback?.[0] ?? 0;
    const endMs = xFallback?.[xFallback.length - 1] ?? frameToMs(release + 10);
    const approachStart = frameToMs(approach);
    const deliveryStart = frameToMs(delivery);
    const releaseStart = frameToMs(release);

    return {
      approach: [Math.max(startMs, approachStart), Math.max(startMs, deliveryStart)],
      delivery: [Math.max(startMs, deliveryStart), Math.max(startMs, releaseStart)],
      release: [Math.max(startMs, releaseStart), Math.max(startMs, endMs)],
    };
  }

  function _refStat(reference, phase, metricName) {
    const key = `${phase}.${metricName}`;
    const entry = reference?.metrics?.[key] || reference?.[key] || null;
    if (!entry) return null;
    const mean = Number(entry.mean);
    const std = Number(entry.std);
    if (!Number.isFinite(mean)) return null;
    return { mean, std: Number.isFinite(std) ? std : 0, unit: entry.unit || 'degrees' };
  }

  function AngleChart({ title, angleName, metrics, reference, referenceMetricName }) {
    const plotRef = useRef(null);
    const anglesData = metrics?.angles?.data;
    const series = useMemo(() => _angleSeries(anglesData, angleName), [anglesData, angleName]);
    const windows = useMemo(() => _phaseWindowsMs(metrics, series.x), [metrics, series.x]);

    useEffect(() => {
      if (typeof Plotly === 'undefined') return;
      const node = plotRef.current;
      if (!node) return;

      // Find peak value index for annotation
      const peakIdx = series.y.reduce((best, v, i) => (v > (series.y[best] || -Infinity) ? i : best), 0);
      const lastIdx = series.y.length - 1;

      const traces = [
        {
          x: series.x,
          y: series.y,
          type: 'scatter',
          mode: 'lines',
          name: 'Athlete',
          line: { color: 'rgba(255,255,255,0.85)', width: 2.5, shape: 'spline', smoothing: 1.3 },
          fill: 'tozeroy',
          fillcolor: 'rgba(255,255,255,0.06)',
          fillgradient: {
            type: 'vertical',
            colorscale: [
              [0, 'rgba(255,255,255,0)'],
              [1, 'rgba(255,255,255,0.10)'],
            ],
          },
          hovertemplate: '%{y:.1f}°<br>%{x:.0f}ms<extra></extra>',
        },
      ];

      // Add subtle markers at peak and last data points
      if (series.x.length > 2) {
        traces.push({
          x: [series.x[peakIdx], series.x[lastIdx]],
          y: [series.y[peakIdx], series.y[lastIdx]],
          type: 'scatter',
          mode: 'markers+text',
          marker: { color: 'rgba(255,255,255,0.9)', size: 7, line: { color: 'rgba(255,255,255,0.3)', width: 2 } },
          text: [series.y[peakIdx]?.toFixed(1) + '°', series.y[lastIdx]?.toFixed(1) + '°'],
          textposition: 'top center',
          textfont: { color: 'rgba(255,255,255,0.7)', size: 11 },
          showlegend: false,
          hoverinfo: 'skip',
        });
      }

      const shapes = [];
      if (reference && referenceMetricName) {
        for (const phase of ['approach', 'delivery', 'release']) {
          const stat = _refStat(reference, phase, referenceMetricName);
          if (!stat) continue;
          const [x0, x1] = windows[phase] || [];
          if (!Number.isFinite(x0) || !Number.isFinite(x1) || x1 <= x0) continue;
          const lo = stat.mean - (stat.std || 0);
          const hi = stat.mean + (stat.std || 0);
          if (!Number.isFinite(lo) || !Number.isFinite(hi)) continue;
          shapes.push({
            type: 'rect',
            xref: 'x',
            yref: 'y',
            x0,
            x1,
            y0: lo,
            y1: hi,
            fillcolor: 'rgba(255,255,255,0.04)',
            line: { width: 0 },
            layer: 'below',
          });
          shapes.push({
            type: 'line',
            xref: 'x',
            yref: 'y',
            x0,
            x1,
            y0: stat.mean,
            y1: stat.mean,
            line: { color: 'rgba(255,255,255,0.2)', width: 1, dash: 'dot' },
            layer: 'below',
          });
        }
      }

      const layout = {
        margin: { l: 38, r: 16, t: 10, b: 30 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        xaxis: {
          title: { text: 'time (ms)', font: { size: 11, color: 'rgba(255,255,255,0.35)' } },
          tickformat: '.0f',
          tickfont: { size: 10, color: 'rgba(255,255,255,0.3)' },
          gridcolor: 'rgba(255,255,255,0.04)',
          zeroline: false,
          showline: false,
        },
        yaxis: {
          title: { text: 'degrees', font: { size: 11, color: 'rgba(255,255,255,0.35)' } },
          tickfont: { size: 10, color: 'rgba(255,255,255,0.3)' },
          gridcolor: 'rgba(255,255,255,0.06)',
          zeroline: false,
          showline: false,
        },
        shapes,
        showlegend: false,
      };

      return renderResponsivePlot(node, traces, layout);
    }, [series.x, series.y, reference, referenceMetricName, title, windows]);

    const hasData = series.x.length > 1;
    return (
      <div className="biomech-card">
        <div className="biomech-card__header">
          <div>
            <h4>{title}</h4>
            <p className="muted small">
              Athlete angle trajectory{referenceMetricName ? ' + elite band (mean±std)' : ''}.
            </p>
          </div>
        </div>
        {!hasData ? (
          <p className="muted small">No valid angle samples available.</p>
        ) : (
          <div ref={plotRef} className="plotly-chart" />
        )}
      </div>
    );
  }

  function _coerceLandmarkTuple(value) {
    if (!value) return null;
    if (Array.isArray(value)) {
      const x = Number(value[0]);
      const y = Number(value[1]);
      const z = Number(value[2]);
      const c = value.length >= 4 ? Number(value[3]) : 1.0;
      return { x, y, z: Number.isFinite(z) ? z : 0, c: Number.isFinite(c) ? c : 1.0 };
    }
    if (typeof value === 'object') {
      const x = Number(value.x);
      const y = Number(value.y);
      const z = Number(value.z);
      const c = Number(value.visibility ?? value.confidence ?? value.c ?? 1.0);
      return { x, y, z: Number.isFinite(z) ? z : 0, c: Number.isFinite(c) ? c : 1.0 };
    }
    return null;
  }

  function _normalizeLandmarkSpace(value) {
    const raw = String(value || '').trim().toLowerCase().replace(/-/g, '_');
    if (!raw) return null;
    if (raw === 'frame_norm') return 'frame_norm_full';
    if (raw === 'frame_px') return 'frame_px_full';
    return raw;
  }

  function _syncCanvasToVideoRect(canvas, videoRect, stageRect, dpr) {
    if (!canvas || !videoRect) return null;
    const cssW = Math.max(1, Number(videoRect.width) || 1);
    const cssH = Math.max(1, Number(videoRect.height) || 1);

    // Keep the overlay pinned to the *video element*, not the stage container.
    // This prevents drift in fullscreen where the stage may letterbox.
    if (stageRect) {
      const offsetX = (Number(videoRect.left) || 0) - (Number(stageRect.left) || 0);
      const offsetY = (Number(videoRect.top) || 0) - (Number(stageRect.top) || 0);
      canvas.style.left = `${offsetX}px`;
      canvas.style.top = `${offsetY}px`;
    } else {
      canvas.style.left = '0px';
      canvas.style.top = '0px';
    }
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.style.right = 'auto';
    canvas.style.bottom = 'auto';

    const backingW = Math.max(1, Math.round(cssW * (dpr || 1)));
    const backingH = Math.max(1, Math.round(cssH * (dpr || 1)));
    const resized = canvas.width !== backingW || canvas.height !== backingH;
    if (resized) {
      // Setting width/height resets the drawing state (including transforms).
      canvas.width = backingW;
      canvas.height = backingH;
    }

    const ctx = canvas.getContext('2d');
    if (ctx) {
      // Defensive: ensure no stale transforms remain if we ever add ctx.scale().
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    }
    return { cssW, cssH, backingW, backingH, resized };
  }

  function _syncOverlayToVideoRect(el, videoRect, stageRect) {
    if (!el || !videoRect) return null;
    const cssW = Math.max(1, Number(videoRect.width) || 1);
    const cssH = Math.max(1, Number(videoRect.height) || 1);

    if (stageRect) {
      const offsetX = (Number(videoRect.left) || 0) - (Number(stageRect.left) || 0);
      const offsetY = (Number(videoRect.top) || 0) - (Number(stageRect.top) || 0);
      el.style.left = `${offsetX}px`;
      el.style.top = `${offsetY}px`;
    } else {
      el.style.left = '0px';
      el.style.top = '0px';
    }

    el.style.width = `${cssW}px`;
    el.style.height = `${cssH}px`;
    el.style.right = 'auto';
    el.style.bottom = 'auto';
    return { cssW, cssH };
  }

  function _syncCanvasToStage(canvas, stageEl, dpr) {
    if (!canvas || !stageEl) return null;
    const rect = stageEl.getBoundingClientRect();
    const cssW = Math.max(1, Number(rect.width) || 1);
    const cssH = Math.max(1, Number(rect.height) || 1);
    const backingW = Math.max(1, Math.round(cssW * (dpr || 1)));
    const backingH = Math.max(1, Math.round(cssH * (dpr || 1)));
    const resized = canvas.width !== backingW || canvas.height !== backingH;
    if (resized) {
      canvas.width = backingW;
      canvas.height = backingH;
    }
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.setTransform(1, 0, 0, 1, 0, 0);
    return { cssW, cssH, backingW, backingH, resized };
  }

  function _toFramePx(point, fullW, fullH, landmarkSpace, geometry) {
    if (!point) return null;
    const x = Number(point.x);
    const y = Number(point.y);
    const c = Number(point.c);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    const fw = Math.max(1, Number(fullW) || 1);
    const fh = Math.max(1, Number(fullH) || 1);

    const space = _normalizeLandmarkSpace(landmarkSpace) || 'frame_norm_full';
    if (space === 'frame_px_full') {
      return { x, y, c: Number.isFinite(c) ? c : 1.0 };
    }
    if (space === 'frame_norm_full') {
      return { x: x * fw, y: y * fh, c: Number.isFinite(c) ? c : 1.0 };
    }

    // Robust fallback: support model-input normalized coords when geometry contains ROI crop bounds.
    if (space === 'model_input_norm') {
      const roi = geometry?.roi_used;
      if (Array.isArray(roi) && roi.length === 4) {
        const x0 = Number(roi[0]);
        const y0 = Number(roi[1]);
        const x1 = Number(roi[2]);
        const y1 = Number(roi[3]);
        if (Number.isFinite(x0) && Number.isFinite(y0) && Number.isFinite(x1) && Number.isFinite(y1) && x1 > x0 && y1 > y0) {
          return { x: x0 + x * (x1 - x0), y: y0 + y * (y1 - y0), c: Number.isFinite(c) ? c : 1.0 };
        }
      }
      return { x: x * fw, y: y * fh, c: Number.isFinite(c) ? c : 1.0 };
    }

    // Unknown: heuristic (avoid double-scaling).
    if (x >= -0.5 && x <= 1.5 && y >= -0.5 && y <= 1.5) {
      return { x: x * fw, y: y * fh, c: Number.isFinite(c) ? c : 1.0 };
    }
    return { x, y, c: Number.isFinite(c) ? c : 1.0 };
  }

  function _mapFramePxToCanvas(pointFramePx, fullW, fullH, canvasW, canvasH, objectFit) {
    if (!pointFramePx) return null;
    const x = Number(pointFramePx.x);
    const y = Number(pointFramePx.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;

    const fw = Math.max(1, Number(fullW) || 1);
    const fh = Math.max(1, Number(fullH) || 1);
    const cw = Math.max(1, Number(canvasW) || 1);
    const ch = Math.max(1, Number(canvasH) || 1);

    const fit = String(objectFit || 'contain').toLowerCase();
    let scaleX = cw / fw;
    let scaleY = ch / fh;
    let offX = 0;
    let offY = 0;

    if (fit === 'fill') {
      // Non-uniform stretch.
      // scaleX/scaleY already set.
    } else if (fit === 'cover') {
      const s = Math.max(scaleX, scaleY);
      scaleX = s;
      scaleY = s;
      offX = (cw - fw * s) / 2;
      offY = (ch - fh * s) / 2;
    } else if (fit === 'none') {
      scaleX = 1;
      scaleY = 1;
      offX = (cw - fw) / 2;
      offY = (ch - fh) / 2;
    } else if (fit === 'scale-down') {
      const s = Math.min(1, Math.min(scaleX, scaleY));
      scaleX = s;
      scaleY = s;
      offX = (cw - fw * s) / 2;
      offY = (ch - fh * s) / 2;
    } else {
      // Default: contain (uniform scale + letterbox).
      const s = Math.min(scaleX, scaleY);
      scaleX = s;
      scaleY = s;
      offX = (cw - fw * s) / 2;
      offY = (ch - fh * s) / 2;
    }

    return {
      x: offX + x * scaleX,
      y: offY + y * scaleY,
      c: Number.isFinite(pointFramePx.c) ? pointFramePx.c : 1.0,
    };
  }

  function _mapFramePxToVideoCss(pointFramePx, fullW, fullH, videoRect, objectFit) {
    if (!pointFramePx || !videoRect) return null;
    const cw = Math.max(1, Number(videoRect.width) || 1);
    const ch = Math.max(1, Number(videoRect.height) || 1);
    return _mapFramePxToCanvas(pointFramePx, fullW, fullH, cw, ch, objectFit);
  }

  function _mapFramePxToScreen(pointFramePx, fullW, fullH, videoRect, objectFit) {
    const local = _mapFramePxToVideoCss(pointFramePx, fullW, fullH, videoRect, objectFit);
    if (!local) return null;
    return {
      x: (Number(videoRect.left) || 0) + local.x,
      y: (Number(videoRect.top) || 0) + local.y,
      c: Number.isFinite(local.c) ? local.c : 1.0,
    };
  }

  function _clamp01(value) {
    const n = Number(value);
    if (!Number.isFinite(n)) return 0;
    return Math.max(0, Math.min(1, n));
  }

  function _sideForLandmarkName(name) {
    const n = String(name || '');
    if (n.startsWith('left_')) return 'left';
    if (n.startsWith('right_')) return 'right';
    return 'center';
  }

  function _debugColorFor(conf, side) {
    const c = _clamp01(conf);
    const alpha = Math.min(0.98, 0.12 + 0.88 * c);
    if (c < 0.2) return `rgba(239,68,68,${alpha})`; // red (low confidence)
    if (side === 'left') return `rgba(249,115,22,${alpha})`; // orange
    if (side === 'right') return `rgba(34,211,238,${alpha})`; // cyan
    return `rgba(148,163,184,${alpha})`; // slate
  }

  function _debugRgbFor(conf, side) {
    const c = _clamp01(conf);
    if (c < 0.2) return 'rgb(239,68,68)'; // red
    if (side === 'left') return 'rgb(249,115,22)'; // orange
    if (side === 'right') return 'rgb(34,211,238)'; // cyan
    return 'rgb(148,163,184)'; // slate
  }

  function _getJavelinDebugLabelTargets(nameToIndex) {
    const m = nameToIndex && typeof nameToIndex === 'object' ? nameToIndex : null;
    const defs = [
      ['left_shoulder', 'LS'],
      ['right_shoulder', 'RS'],
      ['left_elbow', 'LE'],
      ['right_elbow', 'RE'],
      ['left_wrist', 'LW'],
      ['right_wrist', 'RW'],
      ['left_hip', 'LH'],
      ['right_hip', 'RH'],
      ['left_knee', 'LK'],
      ['right_knee', 'RK'],
      ['left_ankle', 'LA'],
      ['right_ankle', 'RA'],
    ];
    if (!m) return [];
    const out = [];
    for (const [name, abbr] of defs) {
      const idx = Number(m[name]);
      if (!Number.isFinite(idx)) continue;
      out.push({ name, abbr, idx });
    }
    return out;
  }

  const DEFAULT_LANDMARK_INDICES = Object.freeze({
    left_shoulder: 11,
    right_shoulder: 12,
    left_elbow: 13,
    right_elbow: 14,
    left_wrist: 15,
    right_wrist: 16,
    left_hip: 23,
    right_hip: 24,
    left_knee: 25,
    right_knee: 26,
    left_ankle: 27,
    right_ankle: 28,
  });

  function _resolveLandmarkIndex(nameToIndex, name) {
    const mapping = nameToIndex && typeof nameToIndex === 'object' ? nameToIndex : null;
    const candidate = mapping && Object.prototype.hasOwnProperty.call(mapping, name) ? mapping[name] : DEFAULT_LANDMARK_INDICES[name];
    const idx = Number(candidate);
    return Number.isFinite(idx) ? idx : null;
  }

  function _drawCanvasLabel(ctx, x, y, text, dpr, options = {}) {
    if (!ctx || !text) return;
    const fontSize = (options.fontSizePx || 11) * (dpr || 1);
    const padX = (options.padX || 5) * (dpr || 1);
    const padY = (options.padY || 3) * (dpr || 1);
    const bg = options.bg || 'rgba(15,23,42,0.88)';
    const fg = options.fg || 'rgba(248,250,252,0.96)';
    const stroke = options.stroke || 'rgba(248,250,252,0.18)';

    ctx.save();
    ctx.font = `${fontSize}px Manrope, system-ui, sans-serif`;
    ctx.textBaseline = 'top';
    const w = Math.max(1, ctx.measureText(text).width + padX * 2);
    const h = Math.max(1, fontSize + padY * 2);

    let px = Number(x) || 0;
    let py = Number(y) || 0;
    const maxX = Math.max(0, ctx.canvas.width - w);
    const maxY = Math.max(0, ctx.canvas.height - h);
    px = Math.max(0, Math.min(maxX, px));
    py = Math.max(0, Math.min(maxY, py));

    ctx.fillStyle = bg;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = Math.max(1, 1 * (dpr || 1));
    ctx.beginPath();
    if (typeof ctx.roundRect === 'function') {
      ctx.roundRect(px, py, w, h, 6 * (dpr || 1));
    } else {
      ctx.rect(px, py, w, h);
    }
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = fg;
    ctx.fillText(text, px + padX, py + padY);
    ctx.restore();
  }

  function _estimateFrameTimeMs(frame, listIndex, fps) {
    const ts = frame && frame.timestamp_ms != null ? Number(frame.timestamp_ms) : NaN;
    if (Number.isFinite(ts)) return ts;
    const frameIdx = frame && frame.frame_idx != null ? Number(frame.frame_idx) : NaN;
    const f = Number(fps);
    const dt = f > 0 ? 1000.0 / f : 33.333;
    if (Number.isFinite(frameIdx)) return frameIdx * dt;
    return Number(listIndex || 0) * dt;
  }

  function _computeMissingPolicyCache({
    frames,
    pose,
    nameToIndex,
    fps,
    minDrawConf,
    minPresentConf,
    policy,
    analysisWindow,
  }) {
    if (!pose || !Array.isArray(frames) || !frames.length) return null;

    const metaW = Number(pose?.video_metadata?.width);
    const metaH = Number(pose?.video_metadata?.height);
    const fullW = Number.isFinite(metaW) && metaW > 0 ? metaW : 1;
    const fullH = Number.isFinite(metaH) && metaH > 0 ? metaH : 1;

    const fpsVal = Number(pose?.video_metadata?.fps) || Number(fps) || 30;
    const landmarkSpace =
      pose?.landmark_space ||
      pose?.coordinate_conventions?.pose_landmark_space ||
      pose?.coordinate_conventions?.landmark_space ||
      null;

    const timesMs = frames.map((f, i) => _estimateFrameTimeMs(f, i, fpsVal));

    // Raw coordinates in canonical full-frame pixel space.
    const rawByFrame = frames.map((frame) => {
      const geom = frame?.geometry && typeof frame.geometry === 'object' ? frame.geometry : null;
      const landmarks = Array.isArray(frame?.landmarks) ? frame.landmarks : [];
      const padded = landmarks.length === 33 ? landmarks : [...landmarks, ...new Array(Math.max(0, 33 - landmarks.length)).fill(null)].slice(0, 33);
      const pts = padded.map(_coerceLandmarkTuple);
      return pts.map((p) => _toFramePx(p, fullW, fullH, landmarkSpace, geom));
    });

    const tierByJoint = new Array(33).fill('other');
    const criticalNames = [
      'left_shoulder',
      'right_shoulder',
      'left_elbow',
      'right_elbow',
      'left_wrist',
      'right_wrist',
      'left_hip',
      'right_hip',
    ];
    const importantNames = ['left_knee', 'right_knee', 'left_ankle', 'right_ankle'];
    for (const name of importantNames) {
      const idx = _resolveLandmarkIndex(nameToIndex, name);
      if (idx != null && idx >= 0 && idx < 33) tierByJoint[idx] = 'important';
    }
    for (const name of criticalNames) {
      const idx = _resolveLandmarkIndex(nameToIndex, name);
      if (idx != null && idx >= 0 && idx < 33) tierByJoint[idx] = 'critical';
    }

    const confCrit = Number(policy?.conf_critical) || 0.35;
    const confImp = Number(policy?.conf_important) || 0.25;
    const holdMsCrit = Number(policy?.hold_ms_critical) || 260;
    const holdMsImp = Number(policy?.hold_ms_important) || 200;
    const interpMsCrit = Number(policy?.interp_gap_ms_critical) || 280;
    const interpMsImp = Number(policy?.interp_gap_ms_important) || 220;
    const interpScale = Number(policy?.interp_conf_scale) || 0.6;
    const minRenderConf = Number(policy?.min_render_conf) || 0.05;
    const degradeMs = Number(policy?.degrade_ms) || 250;
    const failMs = Number(policy?.fail_ms) || 900;

    const filledByFrame = new Array(rawByFrame.length);
    for (let i = 0; i < rawByFrame.length; i += 1) filledByFrame[i] = new Array(33).fill(null);

    // Compute next-valid indices per joint (only for joints we repair).
    const nextValidByJoint = Array.from({ length: 33 }, () => new Array(rawByFrame.length).fill(-1));
    for (let j = 0; j < 33; j += 1) {
      const tier = tierByJoint[j];
      if (tier === 'other') continue;
      const thr = tier === 'critical' ? confCrit : confImp;
      let next = -1;
      for (let i = rawByFrame.length - 1; i >= 0; i -= 1) {
        const p = rawByFrame[i]?.[j] || null;
        const c = Number(p?.c);
        const ok = p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(c) && c >= thr;
        if (ok) next = i;
        nextValidByJoint[j][i] = next;
      }
    }

    // Apply the hierarchy:
    // (1) skip missing, (2) hold last good for N ms, (3) interpolate short gaps,
    // (4) fade via decayed confidence, (5) declare degraded/fail if gaps are long.
    for (let j = 0; j < 33; j += 1) {
      const tier = tierByJoint[j];
      const thr = tier === 'critical' ? confCrit : tier === 'important' ? confImp : Number(minDrawConf) || 0.25;
      const holdMs = tier === 'critical' ? holdMsCrit : tier === 'important' ? holdMsImp : 0;
      const interpGapMs = tier === 'critical' ? interpMsCrit : tier === 'important' ? interpMsImp : 0;

      let prev = -1;
      for (let i = 0; i < rawByFrame.length; i += 1) {
        const p = rawByFrame[i]?.[j] || null;
        const c = Number(p?.c);
        const ok = p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(c) && c >= thr;
        if (ok) {
          prev = i;
          filledByFrame[i][j] = { x: p.x, y: p.y, c, src: 'm' };
          continue;
        }

        if (tier === 'other') {
          // Non-critical joints: do not invent data. Only draw when confidently detected.
          if (p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(c) && c >= (Number(minDrawConf) || 0.25)) {
            filledByFrame[i][j] = { x: p.x, y: p.y, c, src: 'm' };
          } else {
            filledByFrame[i][j] = null;
          }
          continue;
        }

        const t = timesMs[i];
        const prevT = prev >= 0 ? timesMs[prev] : NaN;
        const next = nextValidByJoint[j][i];
        const nextT = next >= 0 ? timesMs[next] : NaN;

        // (3) interpolate across short gaps when we have both sides.
        if (prev >= 0 && next >= 0 && next !== prev && Number.isFinite(prevT) && Number.isFinite(nextT)) {
          const span = nextT - prevT;
          if (span > 0 && span <= interpGapMs && Number.isFinite(t) && t >= prevT && t <= nextT) {
            const a = rawByFrame[prev]?.[j] || null;
            const b = rawByFrame[next]?.[j] || null;
            if (a && b) {
              const frac = (t - prevT) / span;
              const x = Number(a.x) + frac * (Number(b.x) - Number(a.x));
              const y = Number(a.y) + frac * (Number(b.y) - Number(a.y));
              const cc = Math.min(Number(a.c) || 0, Number(b.c) || 0) * interpScale;
              if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(cc) && cc >= minRenderConf) {
                filledByFrame[i][j] = { x, y, c: cc, src: 'i' };
                continue;
              }
            }
          }
        }

        // (2) hold last known value briefly, with fade-out.
        if (prev >= 0 && Number.isFinite(prevT) && Number.isFinite(t)) {
          const dt = t - prevT;
          if (dt >= 0 && dt <= holdMs) {
            const a = rawByFrame[prev]?.[j] || null;
            if (a) {
              const fade = 1.0 - dt / Math.max(1e-9, holdMs);
              const cc = (Number(a.c) || 0) * _clamp01(fade);
              if (Number.isFinite(a.x) && Number.isFinite(a.y) && Number.isFinite(cc) && cc >= minRenderConf) {
                filledByFrame[i][j] = { x: a.x, y: a.y, c: cc, src: 'h' };
                continue;
              }
            }
          }
        }

        // (1) skip drawing for missing joints (beyond hold/interp).
        filledByFrame[i][j] = null;
      }
    }

    // Tracking degradation summary (critical joints).
    const criticalIdx = criticalNames
      .map((n) => _resolveLandmarkIndex(nameToIndex, n))
      .filter((v) => v != null && v >= 0 && v < 33);
    const presentThr = Math.max(Number(minDrawConf) || 0.25, 0.20);
    const okThreshold = Math.min(3, Math.max(1, criticalIdx.length));
    const windowStartMsRaw = Number(analysisWindow?.start_timestamp_ms);
    const windowEndMsRaw = Number(analysisWindow?.end_timestamp_ms);
    let windowStartMs = Number.isFinite(windowStartMsRaw) ? windowStartMsRaw : null;
    let windowEndMs = Number.isFinite(windowEndMsRaw) ? windowEndMsRaw : null;
    if (windowStartMs == null || windowEndMs == null) {
      const startFrame = Number(analysisWindow?.start_frame);
      const endFrame = Number(analysisWindow?.end_frame);
      if (windowStartMs == null && Number.isFinite(startFrame) && fpsVal > 0) windowStartMs = (startFrame / fpsVal) * 1000.0;
      if (windowEndMs == null && Number.isFinite(endFrame) && fpsVal > 0) windowEndMs = (endFrame / fpsVal) * 1000.0;
    }
    if (windowStartMs == null) windowStartMs = timesMs[0];
    if (windowEndMs == null) windowEndMs = timesMs[timesMs.length - 1];
    if (!Number.isFinite(windowStartMs)) windowStartMs = 0;
    if (!Number.isFinite(windowEndMs)) windowEndMs = Number.POSITIVE_INFINITY;
    if (windowEndMs < windowStartMs) {
      const tmp = windowStartMs;
      windowStartMs = windowEndMs;
      windowEndMs = tmp;
    }

    let maxBadMs = 0;
    let rawMaxBadMs = 0;
    let currentStartMs = null;
    let currentStartMsRaw = null;
    let lastTInWindow = null;
    for (let i = 0; i < rawByFrame.length; i += 1) {
      const t = timesMs[i];
      if (!Number.isFinite(t) || t < windowStartMs || t > windowEndMs) {
        if (currentStartMs != null && lastTInWindow != null) maxBadMs = Math.max(maxBadMs, lastTInWindow - currentStartMs);
        if (currentStartMsRaw != null && lastTInWindow != null) rawMaxBadMs = Math.max(rawMaxBadMs, lastTInWindow - currentStartMsRaw);
        currentStartMs = null;
        currentStartMsRaw = null;
        continue;
      }
      lastTInWindow = t;

      // Raw detection health (debugging).
      let presentRaw = 0;
      for (const idx of criticalIdx) {
        const p = rawByFrame[i]?.[idx] || null;
        const c = Number(p?.c);
        if (Number.isFinite(c) && c >= presentThr) presentRaw += 1;
      }
      const okRaw = presentRaw >= okThreshold;
      if (!okRaw) {
        if (currentStartMsRaw == null) currentStartMsRaw = t;
      } else if (currentStartMsRaw != null) {
        rawMaxBadMs = Math.max(rawMaxBadMs, t - currentStartMsRaw);
        currentStartMsRaw = null;
      }

      // Effective overlay health (after hold/interp policy).
      let present = 0;
      for (const idx of criticalIdx) {
        const p = filledByFrame[i]?.[idx] || null;
        const c = Number(p?.c);
        if (p && Number.isFinite(Number(p.x)) && Number.isFinite(Number(p.y)) && Number.isFinite(c) && c >= minRenderConf) present += 1;
      }
      const ok = present >= okThreshold;
      if (!ok) {
        if (currentStartMs == null) currentStartMs = t;
      } else if (currentStartMs != null) {
        maxBadMs = Math.max(maxBadMs, t - currentStartMs);
        currentStartMs = null;
      }
    }
    if (currentStartMs != null && lastTInWindow != null) maxBadMs = Math.max(maxBadMs, lastTInWindow - currentStartMs);
    if (currentStartMsRaw != null && lastTInWindow != null) rawMaxBadMs = Math.max(rawMaxBadMs, lastTInWindow - currentStartMsRaw);

    const tracking = {
      degraded: maxBadMs >= degradeMs && maxBadMs < failMs,
      failed: maxBadMs >= failMs,
      max_bad_ms: maxBadMs,
      raw_max_bad_ms: rawMaxBadMs,
      window_start_ms: windowStartMs,
      window_end_ms: windowEndMs,
    };

    return { rawByFrame, filledByFrame, timesMs, tracking, settings: { confCrit, confImp, holdMsCrit, holdMsImp, interpMsCrit, interpMsImp } };
  }

  function _angleDeg(p1, p2, p3) {
    if (!p1 || !p2 || !p3) return NaN;
    const v1x = p1.x - p2.x;
    const v1y = p1.y - p2.y;
    const v2x = p3.x - p2.x;
    const v2y = p3.y - p2.y;
    const n1 = Math.hypot(v1x, v1y);
    const n2 = Math.hypot(v2x, v2y);
    if (!Number.isFinite(n1) || !Number.isFinite(n2) || n1 === 0 || n2 === 0) return NaN;
    const dot = v1x * v2x + v1y * v2y;
    const cos = Math.max(-1, Math.min(1, dot / (n1 * n2)));
    return (Math.acos(cos) * 180) / Math.PI;
  }

  // Hide very low-confidence joints/edges. This prevents the overlay from
  // "locking" onto random background pixels when a limb is occluded.
  const MIN_DRAW_CONF = 0.25;
  const MIN_PRESENT_CONF = 0.01;

  function VideoWithOverlay({ sessionId, onFps, seekFrameRef, analysisWindow, className }) {
    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const svgRef = useRef(null);
    const svgStateRef = useRef({ lastKey: null, jointEls: [], edgeEls: [], labelEls: [], debugEls: null, hudEls: null });
    const stageRef = useRef(null);
    const skeletonStageRef = useRef(null);
    const skeletonCanvasRef = useRef(null);
    const rafRef = useRef(null);
    const lastGoodFrameRef = useRef(null);
    const screenMapLogRef = useRef({ lastKey: null, lastUpdate: 0 });
    const renderOrderRef = useRef({ videoId: null, lastVideoTime: 0, lastFrameIdx: null, lastTsMs: null, lastWarn: 0 });
    const inspectRef = useRef({ pinned: null, hover: null });
    const latestPoseCssRef = useRef({ videoId: null, pointsCss: [], rectW: 0, rectH: 0 });
    const poseRequestRef = useRef(0);
    const poseAbortRef = useRef(null);
    const activePoseKeyRef = useRef({ sessionId: null, videoId: null, stride: null });
    const geomRef = useRef({ lastKey: null, lastUpdate: 0 });
    const [pose, setPose] = useState(null);
    const [poseError, setPoseError] = useState(null);
    const [poseLoading, setPoseLoading] = useState(false);
    const [landmarkSpec, setLandmarkSpec] = useState(null);
    const [stride, setStride] = useState(2);
    const [playbackRate, setPlaybackRate] = useState(0.25);
    const [autoSeekDone, setAutoSeekDone] = useState(false);
    const [isStageFullscreen, setIsStageFullscreen] = useState(false);
    const [videoError, setVideoError] = useState(false);
    const [geometryDebug, setGeometryDebug] = useState(null);
    const [debugSkeleton, setDebugSkeleton] = useState(() => {
      try {
        const params = new URLSearchParams(window.location.search || '');
        if (params.get('biomech_skeleton') === '1') return true;
      } catch (_err) {
        // ignore
      }
      try {
        return String(window.localStorage?.getItem('biomech_skeleton') || '') === '1';
      } catch (_err) {
        return false;
      }
    });

    const debugEnabled = useMemo(() => {
      try {
        const params = new URLSearchParams(window.location.search || '');
        if (params.get('biomech_debug') === '1') return true;
      } catch (_err) {
        // ignore
      }
      try {
        return String(window.localStorage?.getItem('biomech_debug') || '') === '1';
      } catch (_err) {
        return false;
      }
    }, []);

    const domOverlayEnabled = useMemo(() => {
      try {
        const params = new URLSearchParams(window.location.search || '');
        if (params.get('biomech_dom') === '1') return true;
      } catch (_err) {
        // ignore
      }
      try {
        return String(window.localStorage?.getItem('biomech_dom') || '') === '1';
      } catch (_err) {
        return false;
      }
    }, []);

    useEffect(() => {
      try {
        window.localStorage?.setItem('biomech_skeleton', debugSkeleton ? '1' : '0');
      } catch (_err) {
        // ignore
      }
    }, [debugSkeleton]);

    const ensureSvgElements = useCallback(
      (svg, edges, jointCount, debug, labelCount = 0) => {
        if (!svg) return null;
        const edgeCount = Array.isArray(edges) ? edges.length : 0;
        const lc = Math.max(0, Number(labelCount) || 0);
        const key = `${edgeCount}|${jointCount}|${debug ? 1 : 0}|${lc}`;
        if (svgStateRef.current.lastKey === key) return svgStateRef.current;

        while (svg.firstChild) svg.removeChild(svg.firstChild);
        svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
        svg.setAttribute('preserveAspectRatio', 'none');

        const mk = (tag) => document.createElementNS('http://www.w3.org/2000/svg', tag);

        const debugGroup = mk('g');
        const edgeGroup = mk('g');
        const jointGroup = mk('g');
        const labelGroup = mk('g');
        const hudGroup = mk('g');
        debugGroup.setAttribute('data-layer', 'debug');
        edgeGroup.setAttribute('data-layer', 'edges');
        jointGroup.setAttribute('data-layer', 'joints');
        labelGroup.setAttribute('data-layer', 'labels');
        hudGroup.setAttribute('data-layer', 'hud');
        svg.appendChild(debugGroup);
        svg.appendChild(edgeGroup);
        svg.appendChild(jointGroup);
        svg.appendChild(labelGroup);
        svg.appendChild(hudGroup);

        const edgeEls = [];
        for (let i = 0; i < edgeCount; i += 1) {
          const line = mk('line');
          line.setAttribute('stroke', 'rgb(59,130,246)');
          line.setAttribute('stroke-linecap', 'round');
          line.setAttribute('stroke-linejoin', 'round');
          line.setAttribute('stroke-width', '2');
          line.style.pointerEvents = 'none';
          edgeGroup.appendChild(line);
          edgeEls.push(line);
        }

        const jointEls = [];
        for (let i = 0; i < jointCount; i += 1) {
          const c = mk('circle');
          c.setAttribute('r', '3.2');
          c.setAttribute('fill', 'rgb(15,23,42)');
          c.style.pointerEvents = 'none';
          jointGroup.appendChild(c);
          jointEls.push(c);
        }

        const labelEls = [];
        if (lc > 0) {
          const mkLabel = () => {
            const g = mk('g');
            const bg = mk('rect');
            bg.setAttribute('fill', 'rgba(15,23,42,0.88)');
            bg.setAttribute('stroke', 'rgba(248,250,252,0.18)');
            bg.setAttribute('rx', '6');
            bg.setAttribute('ry', '6');
            const text = mk('text');
            text.setAttribute('fill', 'rgba(248,250,252,0.96)');
            text.setAttribute('font-size', '11');
            text.setAttribute('font-family', 'Manrope, system-ui, sans-serif');
            text.setAttribute('dominant-baseline', 'hanging');
            g.style.pointerEvents = 'none';
            g.appendChild(bg);
            g.appendChild(text);
            labelGroup.appendChild(g);
            return { g, bg, text };
          };
          for (let i = 0; i < lc; i += 1) {
            labelEls.push(mkLabel());
          }
        }

        let debugEls = null;
        if (debug) {
          const outline = mk('path');
          outline.setAttribute('fill', 'none');
          outline.setAttribute('stroke', 'rgba(248,250,252,0.85)');
          outline.setAttribute('stroke-width', '1.5');
          outline.setAttribute('stroke-dasharray', '6 4');
          debugGroup.appendChild(outline);

          const cornerMk = (label) => {
            const g = mk('g');
            const rect = mk('rect');
            rect.setAttribute('width', '10');
            rect.setAttribute('height', '10');
            rect.setAttribute('fill', 'rgba(15,23,42,0.85)');
            rect.setAttribute('stroke', 'rgba(248,250,252,0.9)');
            const text = mk('text');
            text.textContent = label;
            text.setAttribute('fill', 'rgba(248,250,252,0.95)');
            text.setAttribute('font-size', '11');
            text.setAttribute('font-family', 'Manrope, system-ui, sans-serif');
            text.setAttribute('dominant-baseline', 'hanging');
            g.appendChild(rect);
            g.appendChild(text);
            debugGroup.appendChild(g);
            return { g, rect, text };
          };

          debugEls = {
            outline,
            tl: cornerMk('TL'),
            tr: cornerMk('TR'),
            bl: cornerMk('BL'),
            br: cornerMk('BR'),
          };
        }

        const hudBg = mk('rect');
        hudBg.setAttribute('fill', 'rgba(15,23,42,0.8)');
        hudBg.setAttribute('rx', '8');
        hudBg.setAttribute('ry', '8');
        hudGroup.appendChild(hudBg);
        const hudText1 = mk('text');
        hudText1.setAttribute('fill', 'rgba(248,250,252,0.95)');
        hudText1.setAttribute('font-size', '12');
        hudText1.setAttribute('font-family', 'Manrope, system-ui, sans-serif');
        hudText1.setAttribute('dominant-baseline', 'hanging');
        hudGroup.appendChild(hudText1);
        const hudText2 = mk('text');
        hudText2.setAttribute('fill', 'rgba(248,250,252,0.95)');
        hudText2.setAttribute('font-size', '12');
        hudText2.setAttribute('font-family', 'Manrope, system-ui, sans-serif');
        hudText2.setAttribute('dominant-baseline', 'hanging');
        hudGroup.appendChild(hudText2);
        const hudText3 = mk('text');
        hudText3.setAttribute('fill', 'rgba(248,250,252,0.82)');
        hudText3.setAttribute('font-size', '12');
        hudText3.setAttribute('font-family', 'Manrope, system-ui, sans-serif');
        hudText3.setAttribute('dominant-baseline', 'hanging');
        hudGroup.appendChild(hudText3);

        const hudEls = { hudBg, hudText1, hudText2, hudText3 };

        svgStateRef.current = { lastKey: key, jointEls, edgeEls, labelEls, debugEls, hudEls };
        return svgStateRef.current;
      },
      [svgStateRef]
    );

    const fps = Number(pose?.video_metadata?.fps) || 30;
    const frames = Array.isArray(pose?.frames) ? pose.frames : [];

    useEffect(() => {
      let cancelled = false;
      (async () => {
        try {
          const { response, data } = await fetchJson('/api/biomechanics/pose-landmarks');
          if (cancelled) return;
          if (response.ok && data) {
            setLandmarkSpec(data);
          } else {
            setLandmarkSpec(null);
          }
        } catch (_err) {
          if (!cancelled) setLandmarkSpec(null);
        }
      })();
      return () => {
        cancelled = true;
      };
    }, []);

    const poseEdges = useMemo(() => {
      const edges = landmarkSpec?.skeleton_edges_idx;
      return Array.isArray(edges) ? edges : [];
    }, [landmarkSpec]);

    const nameToIndex = useMemo(() => {
      const mapping = landmarkSpec?.name_to_index;
      return mapping && typeof mapping === 'object' ? mapping : null;
    }, [landmarkSpec]);

    const namesByIndex = useMemo(() => {
      const arr = landmarkSpec?.names_by_index;
      return Array.isArray(arr) ? arr : [];
    }, [landmarkSpec]);

    const debugLabelTargets = useMemo(() => _getJavelinDebugLabelTargets(nameToIndex), [nameToIndex]);

    const missingDataPolicy = useMemo(
      () => ({
        conf_critical: 0.35,
        conf_important: 0.25,
        hold_ms_critical: 260,
        hold_ms_important: 200,
        interp_gap_ms_critical: 280,
        interp_gap_ms_important: 220,
        interp_conf_scale: 0.6,
        min_render_conf: 0.05,
        degrade_ms: 250,
        fail_ms: 900,
      }),
      []
    );

    const missingCache = useMemo(
      () =>
        _computeMissingPolicyCache({
          frames,
          pose,
          nameToIndex,
          fps,
          minDrawConf: MIN_DRAW_CONF,
          minPresentConf: MIN_PRESENT_CONF,
          policy: missingDataPolicy,
          analysisWindow,
        }),
      [analysisWindow, frames, fps, missingDataPolicy, nameToIndex, pose]
    );

    const timestampsMs = useMemo(() => frames.map((f) => Number(f.timestamp_ms)).filter((t) => Number.isFinite(t)), [frames]);

    const poseFrameStats = useMemo(() => {
      if (!frames.length) return { total: 0, missing: 0, invalid: 0 };
      let missing = 0;
      let invalid = 0;
      for (const f of frames) {
        if (!f || !Array.isArray(f.landmarks) || f.landmarks.length !== 33) {
          invalid += 1;
          missing += 1;
          continue;
        }
        if (typeof f.landmarks_sane === 'boolean' && !f.landmarks_sane) {
          invalid += 1;
        }
        if (typeof f.pose_present === 'boolean') {
          if (!f.pose_present) missing += 1;
          continue;
        }
        const pts = f.landmarks.map(_coerceLandmarkTuple);
        const present = pts.some((p) => p && Number.isFinite(p.c) && p.c > MIN_PRESENT_CONF);
        if (!present) missing += 1;
      }
      return { total: frames.length, missing, invalid };
    }, [frames]);

    const tracking = missingCache?.tracking || null;

    const seekToFrame = useCallback(
      (frameIdx) => {
        const v = videoRef.current;
        if (!v) return;
        const idx = Number(frameIdx);
        if (!Number.isFinite(idx) || fps <= 0) return;
        v.currentTime = idx / fps;
        v.pause();
      },
      [fps]
    );

    useEffect(() => {
      if (seekFrameRef && typeof seekFrameRef === 'object') {
        seekFrameRef.current = seekToFrame;
      }
    }, [seekFrameRef, seekToFrame]);

    useEffect(() => {
      onFps?.(fps);
    }, [fps, onFps]);

    useEffect(() => {
      const video = videoRef.current;
      if (!video) return;
      if (autoSeekDone) return;
      const startFrame = Number(analysisWindow?.start_frame);
      if (!Number.isFinite(startFrame) || fps <= 0) return;
      // Auto-focus the coach on the engaged delivery→release window.
      video.currentTime = Math.max(0, startFrame / fps);
      setAutoSeekDone(true);
    }, [analysisWindow?.start_frame, autoSeekDone, fps]);

    useEffect(() => {
      const video = videoRef.current;
      if (!video) return;
      const rate = Number(playbackRate);
      if (!Number.isFinite(rate) || rate <= 0) return;
      video.playbackRate = rate;
    }, [playbackRate]);

    const findNearestFrame = useCallback(
      (tMs) => {
        if (!frames.length) return null;
        if (timestampsMs.length === frames.length) {
          let lo = 0;
          let hi = timestampsMs.length - 1;
          while (lo < hi) {
            const mid = Math.floor((lo + hi) / 2);
            if (timestampsMs[mid] < tMs) lo = mid + 1;
            else hi = mid;
          }
          const idx = Math.max(0, Math.min(lo, frames.length - 1));
          const prev = Math.max(0, idx - 1);
          const a = timestampsMs[prev];
          const b = timestampsMs[idx];
          if (Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - tMs) < Math.abs(b - tMs)) {
            return { frame: frames[prev], index: prev };
          }
          return { frame: frames[idx], index: idx };
        }
        // Fallback: frame index ~ time * fps.
        const idx = Math.round((tMs / 1000.0) * fps);
        const clamped = Math.max(0, Math.min(idx, frames.length - 1));
        return { frame: frames[clamped], index: clamped };
      },
      [fps, frames, timestampsMs]
    );

    const draw = useCallback(() => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      const svg = svgRef.current;
      const skeletonCanvas = skeletonCanvasRef.current;
      const skeletonStage = skeletonStageRef.current;
      const stage = stageRef.current;
      if (!video) return;

      const rect = video.getBoundingClientRect();
      const stageRect = stage ? stage.getBoundingClientRect() : null;
      const dpr = window.devicePixelRatio || 1;

      if (!frames.length) return;

      let ctx = null;
      if (canvas) {
        ctx = canvas.getContext('2d');
        if (ctx) {
          _syncCanvasToVideoRect(canvas, rect, stageRect, dpr);
          if (!domOverlayEnabled) ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
      }

      let svgInfo = null;
      if (svg && domOverlayEnabled) {
        svgInfo = _syncOverlayToVideoRect(svg, rect, stageRect);
        if (svgInfo?.cssW && svgInfo?.cssH) {
          svg.setAttribute('viewBox', `0 0 ${svgInfo.cssW} ${svgInfo.cssH}`);
        }
      }

      const currentMs = (video.currentTime || 0) * 1000.0;
      const candidate = findNearestFrame(currentMs);
      if (!candidate || !candidate.frame) return;

      let frame = candidate.frame;
      const frameListIndex = Number(candidate.index);

      const naturalW = Number(pose?.video_metadata?.width) || video.videoWidth || canvas.width;
      const naturalH = Number(pose?.video_metadata?.height) || video.videoHeight || canvas.height;
      let fit = 'contain';
      try {
        fit = window.getComputedStyle(video)?.objectFit || 'contain';
      } catch (_err) {
        fit = 'contain';
      }

      if (debugEnabled) {
        try {
          const canvasCss = canvas.getBoundingClientRect();
          const key = [
            Math.round(rect.width),
            Math.round(rect.height),
            Math.round(stageRect?.width || 0),
            Math.round(stageRect?.height || 0),
            canvas.width,
            canvas.height,
            Math.round(canvasCss.width),
            Math.round(canvasCss.height),
            Math.round(naturalW),
            Math.round(naturalH),
            Math.round((dpr || 1) * 100) / 100,
          ].join('|');
          const now = Date.now();
          if (geomRef.current.lastKey !== key && now - geomRef.current.lastUpdate > 250) {
            geomRef.current.lastKey = key;
            geomRef.current.lastUpdate = now;
            setGeometryDebug({
              dpr,
              natural: { width: Number(naturalW) || null, height: Number(naturalH) || null },
              video_css: { width: rect.width, height: rect.height },
              stage_css: stageRect ? { width: stageRect.width, height: stageRect.height } : null,
              letterbox_offset_css: stageRect ? { x: rect.left - stageRect.left, y: rect.top - stageRect.top } : null,
              canvas_backing: { width: canvas.width, height: canvas.height },
              canvas_css: { width: canvasCss.width, height: canvasCss.height },
              object_fit: fit,
            });
          }
        } catch (_err) {
          // ignore
        }
      }

      if (debugEnabled) {
        // Stale/out-of-order rendering probe.
        // If we ever render an older frame while playback time is increasing,
        // it usually indicates stale state or a race between async updates.
        try {
          const state = renderOrderRef.current;
          const vid = String(pose?.video_id || activePoseKeyRef.current.videoId || '') || null;
          const t = Number(video.currentTime || 0);
          const isSeeking = Boolean(video.seeking);
          const goingBack = t + 0.02 < Number(state.lastVideoTime || 0);
          if (vid && state.videoId !== vid) {
            state.videoId = vid;
            state.lastVideoTime = t;
            state.lastFrameIdx = null;
            state.lastTsMs = null;
          }
          if (isSeeking || goingBack) {
            state.lastVideoTime = t;
            state.lastFrameIdx = null;
            state.lastTsMs = null;
          } else {
            const idx = Number(frame?.frame_idx);
            const ts = Number(frame?.timestamp_ms);
            const playing = !video.paused;
            const timeAdvancing = t > Number(state.lastVideoTime || 0) + 0.05;
            const idxBack =
              playing && timeAdvancing && Number.isFinite(idx) && Number.isFinite(state.lastFrameIdx) && idx + 0.5 < state.lastFrameIdx;
            const tsBack =
              playing && timeAdvancing && Number.isFinite(ts) && Number.isFinite(state.lastTsMs) && ts + 10 < state.lastTsMs;
            const now = Date.now();
            if ((idxBack || tsBack) && now - Number(state.lastWarn || 0) > 1500) {
              state.lastWarn = now;
              console.warn('[biomech] out-of-order frame render', {
                video_id: vid,
                playback_time_s: Number(t.toFixed(3)),
                rendered_frame_idx: Number.isFinite(idx) ? idx : null,
                rendered_timestamp_ms: Number.isFinite(ts) ? Number(ts.toFixed(1)) : null,
                last_frame_idx: Number.isFinite(state.lastFrameIdx) ? state.lastFrameIdx : null,
                last_timestamp_ms: Number.isFinite(state.lastTsMs) ? Number(state.lastTsMs.toFixed(1)) : null,
                note: 'If this happens without seeking, check async request gating + cancellation.',
              });
            }
            state.lastVideoTime = t;
            state.lastFrameIdx = Number.isFinite(idx) ? idx : state.lastFrameIdx;
            state.lastTsMs = Number.isFinite(ts) ? ts : state.lastTsMs;
          }
        } catch (_err) {
          // ignore
        }
      }

      const landmarkSpace =
        pose?.landmark_space ||
        pose?.coordinate_conventions?.pose_landmark_space ||
        pose?.coordinate_conventions?.landmark_space ||
        null;
      const frameGeom = frame?.geometry && typeof frame.geometry === 'object' ? frame.geometry : null;
      const rawLandmarks = Array.isArray(frame?.landmarks) ? frame.landmarks : [];
      const paddedRaw =
        rawLandmarks.length === 33
          ? rawLandmarks
          : [...rawLandmarks, ...new Array(Math.max(0, 33 - rawLandmarks.length)).fill(null)].slice(0, 33);
      const ptsFinal = paddedRaw.map(_coerceLandmarkTuple);
      const fallbackFramePx = ptsFinal.map((p) => _toFramePx(p, naturalW, naturalH, landmarkSpace, frameGeom));

      const idx = Number.isFinite(frameListIndex) ? Math.max(0, Math.min(frameListIndex, frames.length - 1)) : null;
      const cacheRaw = idx != null ? missingCache?.rawByFrame?.[idx] : null;
      const cacheFilled = idx != null ? missingCache?.filledByFrame?.[idx] : null;

      const framePx = debugSkeleton ? (cacheRaw || fallbackFramePx) : (cacheFilled || fallbackFramePx);

      const policyCounts = (() => {
        if (!Array.isArray(cacheFilled)) return { held: 0, interpolated: 0 };
        let held = 0;
        let interpolated = 0;
        for (const p of cacheFilled) {
          const src = p && typeof p === 'object' ? p.src : null;
          if (src === 'h') held += 1;
          else if (src === 'i') interpolated += 1;
        }
        return { held, interpolated };
      })();

      const trackingText = (() => {
        const maxBadMs = Number(missingCache?.tracking?.max_bad_ms);
        const maxBad = Number.isFinite(maxBadMs) ? maxBadMs : 0;
        if (missingCache?.tracking?.failed) return `Tracking failed (${Math.round(maxBad)}ms gap)`;
        if (missingCache?.tracking?.degraded || policyCounts.held || policyCounts.interpolated) {
          const parts = [];
          if (policyCounts.held) parts.push(`${policyCounts.held} held`);
          if (policyCounts.interpolated) parts.push(`${policyCounts.interpolated} interpolated`);
          return parts.length ? `Tracking degraded (${parts.join(', ')})` : 'Tracking degraded';
        }
        return '';
      })();
      const pxVideoCss = framePx.map((p) => _mapFramePxToVideoCss(p, naturalW, naturalH, rect, fit));
      latestPoseCssRef.current = {
        videoId: String(pose?.video_id || activePoseKeyRef.current.videoId || '') || null,
        pointsCss: Array.isArray(pxVideoCss) ? pxVideoCss : [],
        rectW: Number(rect.width) || 0,
        rectH: Number(rect.height) || 0,
      };
      const px =
        ctx && canvas && !domOverlayEnabled
          ? framePx.map((p) => _mapFramePxToCanvas(p, naturalW, naturalH, canvas.width, canvas.height, fit))
          : null;
      const pxCss =
        svg && domOverlayEnabled && svgInfo
          ? framePx.map((p) => _mapFramePxToCanvas(p, naturalW, naturalH, svgInfo.cssW, svgInfo.cssH, fit))
          : null;

      // Angles: compute in canonical full-frame pixel space (avoid any display scaling distortions).
      const idxRS = nameToIndex ? Number(nameToIndex.right_shoulder) : NaN;
      const idxRE = nameToIndex ? Number(nameToIndex.right_elbow) : NaN;
      const idxRW = nameToIndex ? Number(nameToIndex.right_wrist) : NaN;
      const idxRH = nameToIndex ? Number(nameToIndex.right_hip) : NaN;
      const rightShoulderFrame = Number.isFinite(idxRS) ? framePx[idxRS] : null;
      const rightElbowFrame = Number.isFinite(idxRE) ? framePx[idxRE] : null;
      const rightWristFrame = Number.isFinite(idxRW) ? framePx[idxRW] : null;
      const rightHipFrame = Number.isFinite(idxRH) ? framePx[idxRH] : null;
      const elbowDeg = _angleDeg(rightShoulderFrame, rightElbowFrame, rightWristFrame);
      const shoulderDeg = _angleDeg(rightElbowFrame, rightShoulderFrame, rightHipFrame);

      if (debugEnabled) {
        // Bounding-rect mapping diagnostics (throttled).
        // Logs the exact scale factors and a few mapped points so drift is explainable.
        try {
          const now = Date.now();
          const key = [
            Math.round(naturalW),
            Math.round(naturalH),
            Math.round(rect.left),
            Math.round(rect.top),
            Math.round(rect.width),
            Math.round(rect.height),
            String(fit || 'contain'),
          ].join('|');
          const shouldLog = (screenMapLogRef.current.lastKey !== key && now - screenMapLogRef.current.lastUpdate > 250) ||
            now - screenMapLogRef.current.lastUpdate > 2000;
          if (shouldLog) {
            screenMapLogRef.current.lastKey = key;
            screenMapLogRef.current.lastUpdate = now;

            const scaleX = rect.width / Math.max(1, naturalW);
            const scaleY = rect.height / Math.max(1, naturalH);
            const mapPoint = (label, pFrame) => {
              const videoCss = _mapFramePxToVideoCss(pFrame, naturalW, naturalH, rect, fit);
              const screen = _mapFramePxToScreen(pFrame, naturalW, naturalH, rect, fit);
              return {
                label,
                frame_px: pFrame ? { x: Math.round(pFrame.x), y: Math.round(pFrame.y), c: formatNumber(pFrame.c, 2) } : null,
                video_css: videoCss ? { x: Math.round(videoCss.x), y: Math.round(videoCss.y) } : null,
                screen_px: screen ? { x: Math.round(screen.x), y: Math.round(screen.y) } : null,
              };
            };

            const sample = [];
            sample.push(mapPoint('TL', { x: 0, y: 0, c: 1 }));
            sample.push(mapPoint('CC', { x: naturalW * 0.5, y: naturalH * 0.5, c: 1 }));
            sample.push(mapPoint('BR', { x: naturalW, y: naturalH, c: 1 }));
            if (rightShoulderFrame) sample.push(mapPoint('right_shoulder', rightShoulderFrame));
            if (rightElbowFrame) sample.push(mapPoint('right_elbow', rightElbowFrame));
            if (rightWristFrame) sample.push(mapPoint('right_wrist', rightWristFrame));

            console.debug('[biomech] rect-map', {
              frame_wh: { w: Math.round(naturalW), h: Math.round(naturalH) },
              video_rect: {
                left: Math.round(rect.left),
                top: Math.round(rect.top),
                width: Math.round(rect.width),
                height: Math.round(rect.height),
              },
              scale_fill: { scaleX: Number(scaleX.toFixed(5)), scaleY: Number(scaleY.toFixed(5)) },
              object_fit: fit,
              note:
                'screen_px uses video.getBoundingClientRect(); if a container rect is used instead, add letterbox offsets (videoRect.left-top minus containerRect.left-top).',
              sample_points: sample,
            });
          }
        } catch (_err) {
          // ignore
        }

        // Corner/center alignment proof:
        // If these markers drift during resize/fullscreen, canvas CSS vs bitmap sizing is wrong.
        const mk = (x, y) =>
          _mapFramePxToCanvas(
            { x, y, c: 1.0 },
            naturalW,
            naturalH,
            domOverlayEnabled && svgInfo ? svgInfo.cssW : canvas.width,
            domOverlayEnabled && svgInfo ? svgInfo.cssH : canvas.height,
            fit
          );
        const tl = mk(0, 0);
        const tr = mk(naturalW, 0);
        const bl = mk(0, naturalH);
        const br = mk(naturalW, naturalH);
        const cc = mk(naturalW * 0.5, naturalH * 0.5);
        const pts = [tl, tr, br, bl].filter(Boolean);
        if (pts.length === 4 && ctx && !domOverlayEnabled) {
          ctx.save();
          ctx.lineWidth = Math.max(1, 1.5 * dpr);
          ctx.strokeStyle = 'rgba(248,250,252,0.85)';
          ctx.setLineDash([6 * dpr, 4 * dpr]);
          ctx.beginPath();
          ctx.moveTo(tl.x, tl.y);
          ctx.lineTo(tr.x, tr.y);
          ctx.lineTo(br.x, br.y);
          ctx.lineTo(bl.x, bl.y);
          ctx.closePath();
          ctx.stroke();
          ctx.setLineDash([]);
          const drawCorner = (p, label) => {
            if (!p) return;
            ctx.fillStyle = 'rgba(15,23,42,0.85)';
            ctx.strokeStyle = 'rgba(248,250,252,0.9)';
            const s = 10 * dpr;
            ctx.fillRect(p.x - s / 2, p.y - s / 2, s, s);
            ctx.strokeRect(p.x - s / 2, p.y - s / 2, s, s);
            ctx.fillStyle = 'rgba(248,250,252,0.95)';
            ctx.font = `${11 * dpr}px Manrope, system-ui, sans-serif`;
            ctx.fillText(label, p.x + 6 * dpr, p.y - 6 * dpr);
          };
          drawCorner(tl, 'TL');
          drawCorner(tr, 'TR');
          drawCorner(bl, 'BL');
          drawCorner(br, 'BR');
          if (cc) {
            ctx.strokeStyle = 'rgba(34,211,238,0.95)';
            ctx.lineWidth = Math.max(1, 2 * dpr);
            ctx.beginPath();
            ctx.moveTo(cc.x - 8 * dpr, cc.y);
            ctx.lineTo(cc.x + 8 * dpr, cc.y);
            ctx.moveTo(cc.x, cc.y - 8 * dpr);
            ctx.lineTo(cc.x, cc.y + 8 * dpr);
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      if (ctx && px && !domOverlayEnabled) {
        // Canvas overlay (fast path).
        const debugSkel = Boolean(debugSkeleton);
        const edgeMin = debugSkel ? MIN_PRESENT_CONF : MIN_DRAW_CONF;
        const jointMin = debugSkel ? MIN_PRESENT_CONF : MIN_DRAW_CONF;

        // Draw edges.
        ctx.lineWidth = Math.max(1, (debugSkel ? 2.5 : 2) * dpr);
        for (const [a, b] of poseEdges) {
          const p1 = px[a];
          const p2 = px[b];
          if (!p1 || !p2) continue;
          const conf = Math.min(Number(p1.c), Number(p2.c));
          if (!Number.isFinite(conf) || conf < edgeMin) continue;
          const alpha = Math.min(0.95, 0.15 + 0.85 * _clamp01(conf));
          if (debugSkel) {
            const nameA = namesByIndex[a];
            const nameB = namesByIndex[b];
            const sideA = _sideForLandmarkName(nameA);
            const sideB = _sideForLandmarkName(nameB);
            const side = sideA === sideB ? sideA : 'center';
            ctx.strokeStyle = _debugColorFor(conf, side);
          } else {
            ctx.strokeStyle = `rgba(59,130,246,${alpha})`;
          }
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(p2.x, p2.y);
          ctx.stroke();
        }

        // Draw joints.
        for (let i = 0; i < px.length; i += 1) {
          const p = px[i];
          if (!p) continue;
          const conf = Number(p.c);
          if (!Number.isFinite(conf) || conf < jointMin) continue;
          const alpha = Math.min(0.95, 0.12 + 0.88 * _clamp01(conf));
          if (debugSkel) {
            const name = namesByIndex[i];
            const side = _sideForLandmarkName(name);
            ctx.fillStyle = _debugColorFor(conf, side);
          } else {
            ctx.fillStyle = `rgba(15,23,42,${alpha})`;
          }
          ctx.beginPath();
          ctx.arc(p.x, p.y, (debugSkel ? 4.2 : 3.2) * dpr, 0, Math.PI * 2);
          ctx.fill();
        }

        if (debugSkel) {
          // Labels: show a small, relevant subset (javelin joints), plus a hover/tap inspector.
          for (const t of debugLabelTargets) {
            const p = px[t.idx];
            if (!p) continue;
            const conf = Number(p.c);
            if (!Number.isFinite(conf) || conf < MIN_PRESENT_CONF) continue;
            const label = `${t.abbr} (${t.idx})`;
            _drawCanvasLabel(ctx, p.x + 7 * dpr, p.y - 18 * dpr, label, dpr);
          }

          const inspectIdx = inspectRef.current.pinned != null ? inspectRef.current.pinned : inspectRef.current.hover;
          if (inspectIdx != null) {
            const idx = Number(inspectIdx);
            const p = Number.isFinite(idx) ? px[idx] : null;
            if (p) {
              const nm = namesByIndex[idx] || `idx_${idx}`;
              const conf = Number(p.c);
              const label = `${nm} (${idx}) c=${formatNumber(conf, 2)}`;
              _drawCanvasLabel(ctx, p.x + 10 * dpr, p.y + 10 * dpr, label, dpr, {
                bg: 'rgba(2,6,23,0.92)',
                stroke: 'rgba(34,211,238,0.22)',
              });
            }
          }
        }
      }

      if (svg && pxCss && domOverlayEnabled) {
        const debugSkel = Boolean(debugSkeleton);
        const labelCount = debugSkel ? debugLabelTargets.length + 1 : 0;
        const state = ensureSvgElements(svg, poseEdges, pxCss.length, debugEnabled, labelCount);
        if (state) {
          // Edges.
          for (let i = 0; i < poseEdges.length; i += 1) {
            const edge = poseEdges[i];
            const el = state.edgeEls[i];
            if (!el || !edge || edge.length < 2) continue;
            const a = Number(edge[0]);
            const b = Number(edge[1]);
            const p1 = pxCss[a];
            const p2 = pxCss[b];
            if (!p1 || !p2) {
              el.style.display = 'none';
              continue;
            }
            const conf = Math.min(Number(p1.c), Number(p2.c));
            const edgeMin = debugSkel ? MIN_PRESENT_CONF : MIN_DRAW_CONF;
            if (!Number.isFinite(conf) || conf < edgeMin) {
              el.style.display = 'none';
              continue;
            }
            const alpha = Math.min(0.95, 0.15 + 0.85 * Math.max(0, Math.min(1, conf)));
            el.style.display = '';
            el.setAttribute('x1', String(p1.x));
            el.setAttribute('y1', String(p1.y));
            el.setAttribute('x2', String(p2.x));
            el.setAttribute('y2', String(p2.y));
            el.setAttribute('stroke-opacity', String(alpha));
            if (debugSkel) {
              const nameA = namesByIndex[a];
              const nameB = namesByIndex[b];
              const sideA = _sideForLandmarkName(nameA);
              const sideB = _sideForLandmarkName(nameB);
              const side = sideA === sideB ? sideA : 'center';
              el.setAttribute('stroke', _debugRgbFor(conf, side));
              el.setAttribute('stroke-width', '2.5');
            } else {
              el.setAttribute('stroke', 'rgb(59,130,246)');
              el.setAttribute('stroke-width', '2');
            }
          }

          // Joints.
          for (let i = 0; i < pxCss.length; i += 1) {
            const p = pxCss[i];
            const el = state.jointEls[i];
            if (!el) continue;
            if (!p) {
              el.style.display = 'none';
              continue;
            }
            const conf = Number(p.c);
            const jointMin = debugSkel ? MIN_PRESENT_CONF : MIN_DRAW_CONF;
            if (!Number.isFinite(conf) || conf < jointMin) {
              el.style.display = 'none';
              continue;
            }
            const alpha = Math.min(0.95, 0.12 + 0.88 * Math.max(0, Math.min(1, conf)));
            el.style.display = '';
            el.setAttribute('cx', String(p.x));
            el.setAttribute('cy', String(p.y));
            el.setAttribute('fill-opacity', String(alpha));
            if (debugSkel) {
              const nm = namesByIndex[i];
              const side = _sideForLandmarkName(nm);
              el.setAttribute('fill', _debugRgbFor(conf, side));
              el.setAttribute('r', '4.2');
            } else {
              el.setAttribute('fill', 'rgb(15,23,42)');
              el.setAttribute('r', '3.2');
            }
          }

          // Labels: show a small subset + hover/tap inspector.
          if (debugSkel && Array.isArray(state.labelEls) && state.labelEls.length) {
            const W = Number(svgInfo?.cssW) || 0;
            const H = Number(svgInfo?.cssH) || 0;
            const place = (slot, x, y, text) => {
              const el = state.labelEls[slot];
              if (!el) return;
              if (!text || !Number.isFinite(x) || !Number.isFinite(y)) {
                el.g.style.display = 'none';
                return;
              }
              const padX = 5;
              const padY = 3;
              const w = Math.max(24, Math.min(260, String(text).length * 7.2 + padX * 2));
              const h = 11 + padY * 2;
              const px = Math.max(0, Math.min(Math.max(0, W - w), x));
              const py = Math.max(0, Math.min(Math.max(0, H - h), y));
              el.g.style.display = '';
              el.g.setAttribute('transform', `translate(${px},${py})`);
              el.bg.setAttribute('x', '0');
              el.bg.setAttribute('y', '0');
              el.bg.setAttribute('width', String(w));
              el.bg.setAttribute('height', String(h));
              el.text.textContent = String(text);
              el.text.setAttribute('x', String(padX));
              el.text.setAttribute('y', String(padY));
            };

            const fixedCount = debugLabelTargets.length;
            for (let i = 0; i < state.labelEls.length; i += 1) {
              if (i < fixedCount) continue;
              // Inspector slot will be set below; others hidden.
              state.labelEls[i].g.style.display = 'none';
            }
            for (let i = 0; i < fixedCount; i += 1) {
              const t = debugLabelTargets[i];
              const p = pxCss[t.idx];
              if (!p) {
                place(i, NaN, NaN, null);
                continue;
              }
              const conf = Number(p.c);
              if (!Number.isFinite(conf) || conf < MIN_PRESENT_CONF) {
                place(i, NaN, NaN, null);
                continue;
              }
              place(i, p.x + 7, p.y - 18, `${t.abbr} (${t.idx})`);
            }

            const inspectIdx = inspectRef.current.pinned != null ? inspectRef.current.pinned : inspectRef.current.hover;
            const slot = fixedCount;
            if (slot < state.labelEls.length && inspectIdx != null) {
              const idx = Number(inspectIdx);
              const p = Number.isFinite(idx) ? pxCss[idx] : null;
              if (p) {
                const nm = namesByIndex[idx] || `idx_${idx}`;
                const conf = Number(p.c);
                place(slot, p.x + 10, p.y + 10, `${nm} (${idx}) c=${formatNumber(conf, 2)}`);
              } else {
                place(slot, NaN, NaN, null);
              }
            } else if (slot < state.labelEls.length) {
              place(slot, NaN, NaN, null);
            }
          }

          // Debug rectangle: true video content rect inside the displayed element (object-fit letterbox).
          if (debugEnabled && state.debugEls) {
            const mk2 = (x, y) => _mapFramePxToCanvas({ x, y, c: 1.0 }, naturalW, naturalH, svgInfo.cssW, svgInfo.cssH, fit);
            const tl = mk2(0, 0);
            const tr = mk2(naturalW, 0);
            const bl = mk2(0, naturalH);
            const br = mk2(naturalW, naturalH);
            if (tl && tr && br && bl) {
              state.debugEls.outline.setAttribute(
                'd',
                `M ${tl.x} ${tl.y} L ${tr.x} ${tr.y} L ${br.x} ${br.y} L ${bl.x} ${bl.y} Z`
              );

              const placeCorner = (corner, point, dx) => {
                if (!corner || !point) return;
                corner.rect.setAttribute('x', String(point.x - 5));
                corner.rect.setAttribute('y', String(point.y - 5));
                corner.text.setAttribute('x', String(point.x + dx));
                corner.text.setAttribute('y', String(point.y - 16));
              };
              placeCorner(state.debugEls.tl, tl, 6);
              placeCorner(state.debugEls.tr, tr, -22);
              placeCorner(state.debugEls.bl, bl, 6);
              placeCorner(state.debugEls.br, br, -22);
            }
          }

          // HUD: keep parity with canvas overlay labels.
          const hud = state.hudEls;
          if (hud) {
            const x = 12;
            const y = 12;
            const padX = 10;
            const padY = 8;
            const lineH = 18;
            const t1 = `Elbow: ${Number.isFinite(elbowDeg) ? elbowDeg.toFixed(0) + '°' : '—'}`;
            const t2 = `Shoulder: ${Number.isFinite(shoulderDeg) ? shoulderDeg.toFixed(0) + '°' : '—'}`;
            const t3 = trackingText;
            hud.hudText1.textContent = t1;
            hud.hudText2.textContent = t2;
            hud.hudText3.textContent = t3;
            hud.hudText1.setAttribute('x', String(x + padX));
            hud.hudText1.setAttribute('y', String(y + padY));
            hud.hudText2.setAttribute('x', String(x + padX));
            hud.hudText2.setAttribute('y', String(y + padY + lineH));
            hud.hudText3.setAttribute('x', String(x + padX));
            hud.hudText3.setAttribute('y', String(y + padY + lineH * 2));
            const maxChars = Math.max(t1.length, t2.length, t3.length);
            const bgW = Math.max(160, Math.min(360, maxChars * 7.2)) + padX * 2;
            const bgH = padY * 2 + lineH * (t3 ? 3 : 2);
            hud.hudBg.setAttribute('x', String(x));
            hud.hudBg.setAttribute('y', String(y));
            hud.hudBg.setAttribute('width', String(bgW));
            hud.hudBg.setAttribute('height', String(bgH));
            hud.hudText3.style.display = t3 ? '' : 'none';
          }
        }
      }

      // Angles: right elbow + right shoulder.
      if (ctx && !domOverlayEnabled) {
        ctx.fillStyle = 'rgba(15,23,42,0.8)';
        ctx.font = `${12 * dpr}px Manrope, system-ui, sans-serif`;
        ctx.fillText(`Elbow: ${Number.isFinite(elbowDeg) ? elbowDeg.toFixed(0) + '°' : '—'}`, 12 * dpr, 18 * dpr);
        ctx.fillText(
          `Shoulder: ${Number.isFinite(shoulderDeg) ? shoulderDeg.toFixed(0) + '°' : '—'}`,
          12 * dpr,
          36 * dpr
        );
        if (trackingText) ctx.fillText(trackingText, 12 * dpr, 54 * dpr);
      }

      // Skeleton-only side canvas (no background video).
      if (skeletonCanvas && skeletonStage) {
        _syncCanvasToStage(skeletonCanvas, skeletonStage, dpr);
        const sctx = skeletonCanvas.getContext('2d');
        if (sctx) {
          sctx.fillStyle = '#0b1220';
          sctx.fillRect(0, 0, skeletonCanvas.width, skeletonCanvas.height);

          const px2 = framePx.map((p) =>
            _mapFramePxToCanvas(p, naturalW, naturalH, skeletonCanvas.width, skeletonCanvas.height, 'contain')
          );

          const debugSkel = Boolean(debugSkeleton);
          const edgeMin = debugSkel ? MIN_PRESENT_CONF : MIN_DRAW_CONF;
          const jointMin = debugSkel ? MIN_PRESENT_CONF : MIN_DRAW_CONF;
          sctx.lineWidth = Math.max(1, (debugSkel ? 2.5 : 2) * dpr);
          for (const [a, b] of poseEdges) {
            const p1 = px2[a];
            const p2 = px2[b];
            if (!p1 || !p2) continue;
            const conf = Math.min(Number(p1.c), Number(p2.c));
            if (!Number.isFinite(conf) || conf < edgeMin) continue;
            const alpha = Math.min(0.98, 0.18 + 0.82 * _clamp01(conf));
            if (debugSkel) {
              const nameA = namesByIndex[a];
              const nameB = namesByIndex[b];
              const sideA = _sideForLandmarkName(nameA);
              const sideB = _sideForLandmarkName(nameB);
              const side = sideA === sideB ? sideA : 'center';
              sctx.strokeStyle = _debugColorFor(conf, side);
            } else {
              sctx.strokeStyle = `rgba(34,211,238,${alpha})`;
            }
            sctx.beginPath();
            sctx.moveTo(p1.x, p1.y);
            sctx.lineTo(p2.x, p2.y);
            sctx.stroke();
          }

          for (let i = 0; i < px2.length; i += 1) {
            const p = px2[i];
            if (!p) continue;
            const conf = Number(p.c);
            if (!Number.isFinite(conf) || conf < jointMin) continue;
            const alpha = Math.min(0.98, 0.18 + 0.82 * _clamp01(conf));
            if (debugSkel) {
              const name = namesByIndex[i];
              const side = _sideForLandmarkName(name);
              sctx.fillStyle = _debugColorFor(conf, side);
            } else {
              sctx.fillStyle = `rgba(248,250,252,${alpha})`;
            }
            sctx.beginPath();
            sctx.arc(p.x, p.y, (debugSkel ? 4.2 : 3.2) * dpr, 0, Math.PI * 2);
            sctx.fill();
          }

          if (debugSkel) {
            for (const t of debugLabelTargets) {
              const p = px2[t.idx];
              if (!p) continue;
              const conf = Number(p.c);
              if (!Number.isFinite(conf) || conf < MIN_PRESENT_CONF) continue;
              const label = `${t.abbr} (${t.idx})`;
              _drawCanvasLabel(sctx, p.x + 7 * dpr, p.y - 18 * dpr, label, dpr);
            }

            const inspectIdx = inspectRef.current.pinned != null ? inspectRef.current.pinned : inspectRef.current.hover;
            if (inspectIdx != null) {
              const idx = Number(inspectIdx);
              const p = Number.isFinite(idx) ? px2[idx] : null;
              if (p) {
                const nm = namesByIndex[idx] || `idx_${idx}`;
                const conf = Number(p.c);
                const label = `${nm} (${idx}) c=${formatNumber(conf, 2)}`;
                _drawCanvasLabel(sctx, p.x + 10 * dpr, p.y + 10 * dpr, label, dpr, {
                  bg: 'rgba(2,6,23,0.92)',
                  stroke: 'rgba(34,211,238,0.22)',
                });
              }
            }
          }
        }
      }
    }, [
      debugEnabled,
      domOverlayEnabled,
      debugSkeleton,
      debugLabelTargets,
      ensureSvgElements,
      findNearestFrame,
      frames,
      missingCache,
      nameToIndex,
      namesByIndex,
      pose,
      poseEdges,
      pose?.video_metadata?.height,
      pose?.video_metadata?.width,
    ]);

    const toggleFullscreen = useCallback(async () => {
      const target = stageRef.current;
      if (!target) return;

      try {
        const fsEl = document.fullscreenElement || document.webkitFullscreenElement || null;
        if (fsEl) {
          const exit = document.exitFullscreen || document.webkitExitFullscreen;
          if (exit) await exit.call(document);
          return;
        }
        const req = target.requestFullscreen || target.webkitRequestFullscreen;
        if (req) await req.call(target);
      } catch {
        showToast('Fullscreen is unavailable in this browser.', 'error');
      }
    }, []);

    const startLoop = useCallback(() => {
      const loop = () => {
        draw();
        rafRef.current = window.requestAnimationFrame(loop);
      };
      if (rafRef.current) window.cancelAnimationFrame(rafRef.current);
      rafRef.current = window.requestAnimationFrame(loop);
    }, [draw]);

    const stopLoop = useCallback(() => {
      if (rafRef.current) window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }, []);

    useEffect(() => {
      const video = videoRef.current;
      if (!video) return;
      const onPlay = () => startLoop();
      const onPause = () => {
        stopLoop();
        draw();
      };
      const onSeek = () => draw();
      const onTimeUpdate = () => draw();
      const onLoaded = () => draw();

      video.addEventListener('play', onPlay);
      video.addEventListener('pause', onPause);
      video.addEventListener('seeked', onSeek);
      video.addEventListener('timeupdate', onTimeUpdate);
      video.addEventListener('loadedmetadata', onLoaded);
      return () => {
        video.removeEventListener('play', onPlay);
        video.removeEventListener('pause', onPause);
        video.removeEventListener('seeked', onSeek);
        video.removeEventListener('timeupdate', onTimeUpdate);
        video.removeEventListener('loadedmetadata', onLoaded);
        stopLoop();
      };
    }, [draw, startLoop, stopLoop]);

    useEffect(() => {
      // Ensure overlay refreshes immediately when toggles change (especially while paused).
      if (!videoRef.current) return;
      draw();
    }, [debugSkeleton, domOverlayEnabled, draw]);

    useEffect(() => {
      // Debug skeleton inspector: hover (desktop) or tap/click (mobile) to show a joint label.
      const video = videoRef.current;
      if (!video) return;

      if (!debugSkeleton) {
        inspectRef.current = { pinned: null, hover: null };
        return;
      }

      const hitTest = (clientX, clientY) => {
        const rect = video.getBoundingClientRect();
        const localX = (Number(clientX) || 0) - (Number(rect.left) || 0);
        const localY = (Number(clientY) || 0) - (Number(rect.top) || 0);
        if (!Number.isFinite(localX) || !Number.isFinite(localY)) return null;

        const latest = latestPoseCssRef.current || {};
        const pts = Array.isArray(latest.pointsCss) ? latest.pointsCss : [];
        if (!pts.length) return null;

        const lastW = Number(latest.rectW) || Number(rect.width) || 1;
        const lastH = Number(latest.rectH) || Number(rect.height) || 1;
        const sx = (Number(rect.width) || 1) / Math.max(1, lastW);
        const sy = (Number(rect.height) || 1) / Math.max(1, lastH);

        let bestIdx = null;
        let bestDist = Infinity;
        const maxR = 26;
        for (let i = 0; i < pts.length; i += 1) {
          const p = pts[i];
          if (!p) continue;
          const conf = Number(p.c);
          if (!Number.isFinite(conf) || conf < MIN_PRESENT_CONF) continue;
          const px = Number(p.x) * sx;
          const py = Number(p.y) * sy;
          if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
          const d = Math.hypot(px - localX, py - localY);
          if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
          }
        }
        if (bestIdx == null || bestDist > maxR) return null;
        return bestIdx;
      };

      const onMove = (event) => {
        if (inspectRef.current.pinned != null) return;
        const idx = hitTest(event.clientX, event.clientY);
        inspectRef.current.hover = idx;
        if (video.paused) draw();
      };

      const onLeave = () => {
        if (inspectRef.current.pinned != null) return;
        inspectRef.current.hover = null;
        if (video.paused) draw();
      };

      const onDown = (event) => {
        const idx = hitTest(event.clientX, event.clientY);
        if (idx == null) {
          inspectRef.current.pinned = null;
          inspectRef.current.hover = null;
        } else if (inspectRef.current.pinned === idx) {
          inspectRef.current.pinned = null;
        } else {
          inspectRef.current.pinned = idx;
          inspectRef.current.hover = idx;
        }
        draw();
      };

      const supportsPointer = typeof window !== 'undefined' && 'PointerEvent' in window;
      if (supportsPointer) {
        video.addEventListener('pointermove', onMove, { passive: true });
        video.addEventListener('pointerleave', onLeave, { passive: true });
        video.addEventListener('pointerdown', onDown, { passive: true });
        return () => {
          video.removeEventListener('pointermove', onMove);
          video.removeEventListener('pointerleave', onLeave);
          video.removeEventListener('pointerdown', onDown);
        };
      }

      // Fallback for older browsers.
      const onTouchStart = (event) => {
        const t = event.touches && event.touches[0];
        if (!t) return;
        onDown({ clientX: t.clientX, clientY: t.clientY });
      };
      video.addEventListener('mousemove', onMove, { passive: true });
      video.addEventListener('mouseleave', onLeave, { passive: true });
      video.addEventListener('mousedown', onDown, { passive: true });
      video.addEventListener('touchstart', onTouchStart, { passive: true });
      return () => {
        video.removeEventListener('mousemove', onMove);
        video.removeEventListener('mouseleave', onLeave);
        video.removeEventListener('mousedown', onDown);
        video.removeEventListener('touchstart', onTouchStart);
      };
    }, [debugSkeleton, draw]);

    useEffect(() => {
      const onFs = () => {
        const fsEl = document.fullscreenElement || document.webkitFullscreenElement || null;
        setIsStageFullscreen(Boolean(fsEl && stageRef.current && fsEl === stageRef.current));
        draw();
      };
      document.addEventListener('fullscreenchange', onFs);
      document.addEventListener('webkitfullscreenchange', onFs);
      window.addEventListener('resize', onFs);
      window.addEventListener('orientationchange', onFs);
      return () => {
        document.removeEventListener('fullscreenchange', onFs);
        document.removeEventListener('webkitfullscreenchange', onFs);
        window.removeEventListener('resize', onFs);
        window.removeEventListener('orientationchange', onFs);
      };
    }, [draw]);

    useEffect(() => {
      const video = videoRef.current;
      const stage = stageRef.current;
      const skeletonStage = skeletonStageRef.current;
      if (!video || !stage) return;
      if (typeof window.ResizeObserver === 'undefined') return;

      let raf = null;
      const ro = new window.ResizeObserver(() => {
        if (raf) window.cancelAnimationFrame(raf);
        raf = window.requestAnimationFrame(() => draw());
      });
      try {
        ro.observe(video);
        ro.observe(stage);
        if (skeletonStage) ro.observe(skeletonStage);
      } catch (_err) {
        // ignore
      }
      return () => {
        if (raf) window.cancelAnimationFrame(raf);
        ro.disconnect();
      };
    }, [draw]);

    useEffect(() => {
      // Prevent mixed anchors when switching sessions (new video/job).
      // Clear caches and invalidate any in-flight pose load for the prior session.
      try {
        if (poseAbortRef.current) poseAbortRef.current.abort();
      } catch (_err) {
        // ignore
      }
      poseAbortRef.current = null;
      poseRequestRef.current += 1;
      activePoseKeyRef.current = { sessionId, videoId: null, stride: null };
      lastGoodFrameRef.current = null;
      renderOrderRef.current = { videoId: null, lastVideoTime: 0, lastFrameIdx: null, lastTsMs: null, lastWarn: 0 };
      inspectRef.current = { pinned: null, hover: null };
      latestPoseCssRef.current = { videoId: null, pointsCss: [], rectW: 0, rectH: 0 };
      svgStateRef.current = { lastKey: null, jointEls: [], edgeEls: [], labelEls: [], debugEls: null, hudEls: null };
      screenMapLogRef.current = { lastKey: null, lastUpdate: 0 };
      geomRef.current = { lastKey: null, lastUpdate: 0 };
      setPose(null);
      setPoseError(null);
      setPoseLoading(false);
      setGeometryDebug(null);
      setAutoSeekDone(false);
    }, [sessionId]);

    useEffect(() => {
      let cancelled = false;
      const reqId = (poseRequestRef.current += 1);
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
      try {
        if (poseAbortRef.current) poseAbortRef.current.abort();
      } catch (_err) {
        // ignore
      }
      poseAbortRef.current = controller;
      async function loadPose() {
        setPoseLoading(true);
        setPoseError(null);
        try {
          const { response, data } = await fetchJson(`/api/sessions/${sessionId}/biomechanics/pose?stride=${stride}`, {
            signal: controller?.signal,
          });
          if (!response.ok) throw new Error(data?.error || 'Unable to load pose data.');
          if (cancelled) return;
          if (reqId !== poseRequestRef.current) return;
          // Tag the currently-active pose set so stale responses never attach to a new video/session.
          activePoseKeyRef.current = { sessionId, videoId: data?.video_id || null, stride };
          setPose(data);
        } catch (err) {
          const aborted = String(err?.name || '').toLowerCase() === 'aborterror';
          if (!cancelled && !aborted && reqId === poseRequestRef.current) {
            setPoseError(err?.message || 'Unable to load pose data.');
          }
        } finally {
          if (!cancelled && reqId === poseRequestRef.current) setPoseLoading(false);
        }
      }
      loadPose();
      return () => {
        cancelled = true;
        if (controller) {
          try {
            controller.abort();
          } catch (_err) {
            // ignore
          }
        }
      };
    }, [sessionId, stride]);

    return (
      <div className={`biomech-card${className ? ` ${className}` : ''}`}>
        <div className="biomech-card__header">
          <div>
            <h4>Video</h4>
            <p className="muted small">Review the video overlay and the skeleton view.</p>
          </div>
          <div className="biomech-actions no-print">
            {(document.fullscreenEnabled || document.webkitFullscreenEnabled) && <button type="button" className="btn btn-ghost" onClick={toggleFullscreen}>
              {isStageFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
            </button>}
            <button
              type="button"
              className={`btn ${debugSkeleton ? 'btn-soft' : 'btn-ghost'}`}
              onClick={() => setDebugSkeleton((v) => !v)}
              title="Debug skeleton: color-coded joints/edges + labels. Hover/tap joints to inspect."
            >
              {debugSkeleton ? 'Debug skeleton: on' : 'Debug skeleton'}
            </button>
            <label className="input-label small">
              Speed
              <select className="input" value={playbackRate} onChange={(e) => setPlaybackRate(Number(e.target.value) || 1)}>
                <option value={0.25}>0.25×</option>
                <option value={0.5}>0.5×</option>
                <option value={0.75}>0.75×</option>
                <option value={1}>1×</option>
                <option value={1.25}>1.25×</option>
              </select>
            </label>
            <label className="input-label small">
              Stride
              <select className="input" value={stride} onChange={(e) => setStride(Number(e.target.value) || 1)}>
                <option value={1}>1 (full)</option>
                <option value={2}>2</option>
                <option value={3}>3</option>
                <option value={4}>4</option>
              </select>
            </label>
          </div>
        </div>

        <div className="biomech-video-split">
          <div className="video-stage biomech-video-stage" ref={stageRef}>
            <video
              ref={videoRef}
              className="biomech-video"
              controls
              controlsList="nofullscreen noremoteplayback nodownload"
              disablePictureInPicture
              playsInline
              preload="metadata"
              onError={() => setVideoError(true)}
              onLoadedMetadata={() => setVideoError(false)}
              src={`/api/sessions/${sessionId}/biomechanics/video`}
            />
            <canvas
              ref={canvasRef}
              className="biomech-overlay"
              style={domOverlayEnabled ? { display: 'none' } : undefined}
              aria-hidden={domOverlayEnabled ? 'true' : 'false'}
            />
            <svg
              ref={svgRef}
              className="biomech-svg-overlay"
              style={domOverlayEnabled ? undefined : { display: 'none' }}
              aria-hidden={domOverlayEnabled ? 'false' : 'true'}
            />
          </div>
          <div
            ref={skeletonStageRef}
            className="video-stage biomech-skeleton-stage"
            style={{
              aspectRatio:
                pose?.video_metadata?.width && pose?.video_metadata?.height
                  ? `${pose.video_metadata.width} / ${pose.video_metadata.height}`
                  : undefined,
            }}
          >
            <div className="biomech-skeleton-label">Skeleton</div>
            <canvas ref={skeletonCanvasRef} className="biomech-skeleton-canvas" />
          </div>
        </div>

        {videoError && <p className="alert" role="status">This browser could not play the video. H.264 MP4 works across more browsers.</p>}
        {poseLoading ? (
          <p className="muted small">Loading pose frames…</p>
        ) : poseError ? (
          <p className="muted small">Pose overlay unavailable: {poseError}</p>
        ) : (
          <>
            {tracking?.failed ? (
              <div className="mini-banner mini-banner--error">
                <div className="mini-banner__text">
                  <strong>Tracking failed.</strong> Critical joints were missing for up to {Math.round(Number(tracking.max_bad_ms) || 0)}
                  ms in the analysis window.
                </div>
              </div>
            ) : tracking?.degraded ? (
              <div className="mini-banner mini-banner--warning">
                <div className="mini-banner__text">
                  <strong>Tracking degraded.</strong> Dropouts up to {Math.round(Number(tracking.max_bad_ms) || 0)}ms; the overlay holds or
                  interpolates critical joints briefly and fades out when confidence is low.
                </div>
              </div>
            ) : null}
            <p className="muted small">
              Frames: {frames.length ? frames.length : '—'} · fps: {fps ? formatNumber(fps, 1) : '—'}
              {poseFrameStats.missing ? ` · missing: ${poseFrameStats.missing}` : ''}
            </p>
            {debugSkeleton ? (
              <p className="muted small">
                Debug skeleton is enabled. Hover (desktop) or tap (mobile) a joint to inspect its name/index and confidence.
              </p>
            ) : null}
            {poseFrameStats.invalid ? (
              <p className="muted small">
                Some frames contain invalid landmarks; the overlay will skip low-confidence joints, hold/interpolate critical joints briefly,
                and fade out when tracking drops.
              </p>
            ) : poseFrameStats.missing ? (
              <p className="muted small">
                Some frames have missing pose detections; the overlay uses a per-joint missing-data policy (skip/hold/interpolate/fade) for a
                stable skeleton.
              </p>
            ) : null}
            {debugEnabled && geometryDebug ? (
              <details className="no-print">
                <summary className="muted small">Geometry debug</summary>
                <pre className="muted small" style={{ whiteSpace: 'pre-wrap', marginTop: 8 }}>
                  {JSON.stringify(geometryDebug, null, 2)}
                </pre>
              </details>
            ) : null}
          </>
        )}
      </div>
    );
  }

  function FeedbackPanel({ feedback, onSeekToFrame }) {
    const cues = Array.isArray(feedback) ? feedback : [];
    const top = cues.slice(0, 5);
    return (
      <div className="biomech-card">
        <div className="biomech-card__header">
          <div>
            <h4>Feedback</h4>
            <p className="muted small">Ranked coaching cues + suggested drills.</p>
          </div>
        </div>
        {!top.length ? (
          <p className="muted small">No coaching cues available.</p>
        ) : (
          <ul className="biomech-feedback-list">
            {top.map((cue, idx) => (
              <li key={idx} className="biomech-feedback">
                <div className="biomech-feedback__head">
                  <div className="biomech-feedback__metric">
                    {cue.metric_name || cue.metric || 'metric'}
                    {cue.severity ? <span className={`severity-tag ${cue.severity}`}>{cue.severity}</span> : null}
                  </div>
                  {cue.z_score != null ? <span className="muted small">z={formatNumber(cue.z_score, 2)}</span> : null}
                </div>
                <div className="biomech-feedback__text">{cue.feedback_text || cue.actionable_cue || ''}</div>
                {cue.drill_suggestion ? (
                  <div className="muted small">
                    <strong>Drill:</strong> {cue.drill_suggestion}
                  </div>
                ) : null}
                {cue.why_it_matters ? <div className="muted small">{cue.why_it_matters}</div> : null}
                {Array.isArray(cue.frame_ranges) && cue.frame_ranges.length ? (
                  <div className="muted small">
                    <strong>Review:</strong>{' '}
                    {cue.frame_ranges.slice(0, 2).map((r, i) => (
                      <button
                        key={i}
                        type="button"
                        className="link-button no-print"
                        onClick={() => onSeekToFrame?.(r.start_frame)}
                      >
                        {r.label || r.phase || 'range'} ({r.start_frame}–{r.end_frame})
                      </button>
                    ))}
                  </div>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </div>
    );
  }

  function TrendView({ athleteName, currentSessionId }) {
    const plotRef = useRef(null);
    const [status, setStatus] = useState('idle');
    const [rows, setRows] = useState([]);

    useEffect(() => {
      let cancelled = false;
      async function loadTrend() {
        if (!athleteName) return;
        setStatus('loading');
        try {
          const { response, data } = await fetchJson('/api/sessions');
          if (!response.ok) throw new Error(data?.error || 'Unable to load sessions.');
          const sessions = Array.isArray(data?.sessions) ? data.sessions : [];
          const mine = sessions
            .filter((s) => String(s?.athlete || '') === String(athleteName))
            .filter((s) => String(s?.biomechanics_status || '').toLowerCase() === 'complete')
            .sort((a, b) => String(a?.date || '').localeCompare(String(b?.date || '')));
          const recent = mine.slice(-8);
          const enriched = [];
          for (const s of recent) {
            const sid = String(s.id);
            const { response: r2, data: d2 } = await fetchJson(`/api/sessions/${sid}/biomechanics`);
            if (!r2.ok) continue;
            const metrics = d2?.metrics || {};
            const throwMetrics = metrics?.throw_metrics || {};
            enriched.push({
              session_id: sid,
              date: s.date,
              overall_score: d2?.comparison?.overall_score ?? null,
              wrist_speed: throwMetrics?.release_metrics?.wrist_speed ?? null,
              hip_rotation: throwMetrics?.release_metrics?.hip_rotation_deg ?? null,
              power_chain_lag: throwMetrics?.power_chain?.hip_to_wrist_ms ?? throwMetrics?.power_chain_lag_ms ?? null,
              symmetry: throwMetrics?.symmetry?.knee_angle_score ?? null,
            });
          }
          if (!cancelled) {
            setRows(enriched);
            setStatus('ready');
          }
        } catch (err) {
          if (!cancelled) setStatus('error');
        }
      }
      loadTrend();
      return () => {
        cancelled = true;
      };
    }, [athleteName, currentSessionId]);

    useEffect(() => {
      if (typeof Plotly === 'undefined') return;
      const node = plotRef.current;
      if (!node) return;
      if (!rows.length) return;

      const x = rows.map((r) => r.date || r.session_id);
      const monoShades = [
        { stroke: 'rgba(255,255,255,0.85)', fill: 'rgba(255,255,255,0.07)' },
        { stroke: 'rgba(255,255,255,0.55)', fill: 'rgba(255,255,255,0.04)' },
        { stroke: 'rgba(255,255,255,0.38)', fill: 'rgba(255,255,255,0.025)' },
        { stroke: 'rgba(255,255,255,0.25)', fill: 'rgba(255,255,255,0.015)' },
        { stroke: 'rgba(255,255,255,0.16)', fill: 'rgba(255,255,255,0.01)' },
      ];
      const metrics = [
        { key: 'overall_score', label: 'Overall score', invert: false },
        { key: 'wrist_speed', label: 'Wrist speed', invert: false },
        { key: 'hip_rotation', label: 'Hip rotation', invert: false },
        { key: 'power_chain_lag', label: 'Power chain (lower lag better)', invert: true },
        { key: 'symmetry', label: 'Symmetry', invert: false },
      ];

      const traces = [];
      let shadeIdx = 0;
      for (const metric of metrics) {
        const raw = rows.map((r) => {
          const v = Number(r[metric.key]);
          return Number.isFinite(v) ? v : null;
        });
        const finite = raw.filter((v) => v != null);
        if (finite.length < 2) continue;
        const lo = Math.min(...finite);
        const hi = Math.max(...finite);
        const denom = hi - lo || 1;
        const y = raw.map((v) => {
          if (v == null) return null;
          const norm = ((v - lo) / denom) * 100.0;
          return metric.invert ? 100.0 - norm : norm;
        });
        const shade = monoShades[shadeIdx % monoShades.length];
        // Main line trace with area fill
        traces.push({
          x,
          y,
          type: 'scatter',
          mode: 'lines',
          name: metric.label,
          line: { color: shade.stroke, width: 2.5, shape: 'spline', smoothing: 1.3 },
          fill: shadeIdx === 0 ? 'tozeroy' : 'none',
          fillcolor: shadeIdx === 0 ? shade.fill : undefined,
        });
        // Endpoint markers with value labels
        const lastValidIdx = y.reduceRight((found, v, i) => (found === -1 && v != null ? i : found), -1);
        if (lastValidIdx > 0) {
          traces.push({
            x: [x[lastValidIdx]],
            y: [y[lastValidIdx]],
            type: 'scatter',
            mode: 'markers+text',
            marker: { color: shade.stroke, size: 7, line: { color: 'rgba(255,255,255,0.2)', width: 2 } },
            text: [y[lastValidIdx]?.toFixed(0)],
            textposition: 'top right',
            textfont: { color: shade.stroke, size: 10 },
            showlegend: false,
            hoverinfo: 'skip',
          });
        }
        shadeIdx++;
      }

      if (!traces.length) return;
      const layout = {
        margin: { l: 38, r: 16, t: 10, b: 40 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        xaxis: {
          title: { text: 'session', font: { size: 11, color: 'rgba(255,255,255,0.35)' } },
          tickfont: { size: 10, color: 'rgba(255,255,255,0.3)' },
          gridcolor: 'rgba(255,255,255,0.04)',
          zeroline: false,
          showline: false,
        },
        yaxis: {
          title: { text: 'normalized (0–100)', font: { size: 11, color: 'rgba(255,255,255,0.35)' } },
          tickfont: { size: 10, color: 'rgba(255,255,255,0.3)' },
          gridcolor: 'rgba(255,255,255,0.06)',
          zeroline: false,
          showline: false,
        },
        legend: {
          orientation: 'h',
          font: { size: 11, color: 'rgba(255,255,255,0.5)' },
          y: -0.2,
          bgcolor: 'rgba(0,0,0,0)',
        },
      };
      return renderResponsivePlot(node, traces, layout);
    }, [rows]);

    return (
      <div className="biomech-card">
        <div className="biomech-card__header">
          <div>
            <h4>Trend</h4>
            <p className="muted small">Recent sessions for this athlete (if available).</p>
          </div>
        </div>
        {status === 'loading' ? (
          <>
            <SkeletonLine />
            <SkeletonLine style={{ width: '75%' }} />
          </>
        ) : rows.length < 2 ? (
          <p className="muted small">Not enough analyzed sessions to show trends.</p>
        ) : (
          <div ref={plotRef} className="plotly-chart" />
        )}
      </div>
    );
  }

  function BiomechanicsViewer({ sessionId, athleteName, readOnly }) {
    const [status, setStatus] = useState('loading');
    const [percent, setPercent] = useState(0);
    const [error, setError] = useState(null);
    const [bundle, setBundle] = useState(null);
    const [reference, setReference] = useState(null);
    const [confidenceReport, setConfidenceReport] = useState(null);
    const [isPrinting, setIsPrinting] = useState(false);
    const [analysisRunNonce, setAnalysisRunNonce] = useState(0);
    const bundleRequestRef = useRef(0);
    const bundleAbortRef = useRef(null);
    const pollRequestRef = useRef(0);
    const activeJobIdRef = useRef(null);
    const seekFrameRef = useRef(null);
    const fpsRef = useRef(30);

    const onFps = useCallback((fps) => {
      if (Number.isFinite(Number(fps))) fpsRef.current = Number(fps);
    }, []);

    const seekToFrame = useCallback((frameIdx) => {
      if (typeof seekFrameRef.current === 'function') {
        seekFrameRef.current(frameIdx);
        return;
      }
      const fallbackFps = fpsRef.current || 30;
      const video = document.querySelector('#biomechanicsViewerRoot video');
      if (!video) return;
      const idx = Number(frameIdx);
      if (!Number.isFinite(idx) || fallbackFps <= 0) return;
      video.currentTime = idx / fallbackFps;
      video.pause();
    }, []);

    useEffect(() => {
      // Session switch: clear all derived UI state and invalidate in-flight requests.
      setStatus('loading');
      setPercent(0);
      setError(null);
      setBundle(null);
      setConfidenceReport(null);
      activeJobIdRef.current = null;
      pollRequestRef.current += 1;
      bundleRequestRef.current += 1;
      try {
        if (bundleAbortRef.current) bundleAbortRef.current.abort();
      } catch (_err) {
        // ignore
      }
      bundleAbortRef.current = null;
    }, [sessionId]);

    const loadBundle = useCallback(async () => {
      const reqId = (bundleRequestRef.current += 1);
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
      try {
        if (bundleAbortRef.current) bundleAbortRef.current.abort();
      } catch (_err) {
        // ignore
      }
      bundleAbortRef.current = controller;

      setError(null);
      try {
        const { response, data } = await fetchJson(`/api/sessions/${sessionId}/biomechanics`, { signal: controller?.signal });
        if (reqId !== bundleRequestRef.current) return { kind: 'stale' };
        if (response.status === 202) {
          activeJobIdRef.current = data?.job_id || data?.jobId || null;
          setStatus('processing');
          setPercent(Number(data?.percent_complete) || 0);
          return { kind: 'processing', job: data };
        }
        if (!response.ok) {
          setStatus('error');
          setError(data?.error || 'Biomechanics not available.');
          return { kind: 'error', error: data };
        }
        setBundle(data);
        setStatus('ready');
        return { kind: 'ready', bundle: data };
      } catch (err) {
        const aborted = String(err?.name || '').toLowerCase() === 'aborterror';
        if (!aborted && reqId === bundleRequestRef.current) {
          setStatus('error');
          setError(err?.message || 'Biomechanics not available.');
        }
        return { kind: aborted ? 'aborted' : 'error', error: err };
      } finally {
        if (reqId === bundleRequestRef.current && controller === bundleAbortRef.current) {
          bundleAbortRef.current = null;
        }
      }
    }, [analysisRunNonce, sessionId]);

    useEffect(() => {
      let cancelled = false;
      const pollId = (pollRequestRef.current += 1);
      let timer = null;
      async function boot() {
        const first = await loadBundle();
        if (cancelled || pollId !== pollRequestRef.current) return;
        if (first.kind === 'processing') {
          const jobId = activeJobIdRef.current;
          const qs = jobId ? `?job_id=${encodeURIComponent(String(jobId))}` : '';

          const tick = async () => {
            if (cancelled || pollId !== pollRequestRef.current) return;
            const { response, data } = await fetchJson(`/api/sessions/${sessionId}/biomechanics/progress${qs}`);
            if (cancelled || pollId !== pollRequestRef.current) return;
            if (response.ok) {
              const p = Number(data?.percent_complete) || 0;
              setPercent(p);
              const st = String(data?.status || '').toLowerCase();
              if (st === 'complete') {
                showToast('Biomechanics analysis complete.', 'success');
                await loadBundle();
                return;
              }
              if (st === 'error') {
                setStatus('error');
                setError(data?.error_message || 'Biomechanics processing failed.');
                showToast('Biomechanics analysis failed.', 'error');
                return;
              }
            }
            timer = window.setTimeout(tick, 1500);
          };

          // Start polling (no overlap; each tick schedules the next).
          timer = window.setTimeout(tick, 0);
        }
      }
      boot();
      return () => {
        cancelled = true;
        if (timer) window.clearTimeout(timer);
      };
    }, [analysisRunNonce, loadBundle, sessionId]);

    useEffect(() => {
      let cancelled = false;
      async function loadReference() {
        try {
          const { response, data } = await fetchJson('/api/elite-db/reference/overall');
          if (!response.ok) return;
          if (!cancelled) setReference(data);
        } catch (_err) {
          // Ignore; reference is optional.
        }
      }
      loadReference();
      return () => {
        cancelled = true;
      };
    }, []);

    useEffect(() => {
      let cancelled = false;
      async function loadConfidence() {
        if (status !== 'ready') {
          setConfidenceReport(null);
          return;
        }
        try {
          const { response, data } = await fetchJson(`/api/sessions/${sessionId}/biomechanics/confidence-report`);
          if (!response.ok) {
            if (!cancelled) setConfidenceReport(null);
            return;
          }
          if (!cancelled) setConfidenceReport(data);
        } catch (_err) {
          if (!cancelled) setConfidenceReport(null);
        }
      }
      loadConfidence();
      return () => {
        cancelled = true;
      };
    }, [sessionId, status]);

    const rerun = useCallback(async () => {
      try {
        const { response, data } = await fetchJson(`/api/sessions/${sessionId}/biomechanics/rerun`, { method: 'POST' });
        if (!response.ok) throw new Error(data?.error || 'Unable to rerun analysis.');
        showToast('Re-running biomechanics analysis…');
        setStatus('processing');
        setPercent(0);
        setBundle(null);
        setConfidenceReport(null);
        activeJobIdRef.current = data?.video_id || data?.job_id || null;
        setAnalysisRunNonce((v) => v + 1);
      } catch (err) {
        showToast(err?.message || 'Unable to rerun analysis.', 'error');
      }
    }, [sessionId]);

    const exportPdf = useCallback(() => {
      setIsPrinting(true);
      showToast('Preparing print view…');
      setTimeout(() => {
        window.print();
        setIsPrinting(false);
      }, 250);
    }, []);

    if (status === 'loading') {
      return (
        <div className="biomech-grid">
          <div className="biomech-card">
            <h4>Loading biomechanics…</h4>
            <SkeletonLine />
            <SkeletonLine style={{ width: '85%' }} />
            <SkeletonLine style={{ width: '70%' }} />
          </div>
        </div>
      );
    }

    if (status === 'processing') {
      return (
        <div className="biomech-card">
          <div className="biomech-card__header">
            <div>
              <h4>Biomechanics processing</h4>
              <p className="muted small">This can take ~30–90 seconds depending on video length.</p>
            </div>
            {!readOnly && <div className="biomech-actions no-print">
              <button type="button" className="btn btn-ghost" onClick={rerun}>
                Rerun
              </button>
            </div>}
          </div>
          <div className="progress-bar" role="progressbar" aria-valuenow={percent} aria-valuemin="0" aria-valuemax="100">
            <div className="progress-bar__fill" style={{ width: `${Math.max(0, Math.min(100, percent))}%` }} />
          </div>
          <p className="muted small">{formatNumber(percent, 0)}%</p>
        </div>
      );
    }

    if (status === 'error') {
      return (
        <div className="biomech-card">
          <div className="biomech-card__header">
            <div>
              <h4>Biomechanics unavailable</h4>
              <p className="muted small">{error || 'No biomechanics found for this session.'}</p>
            </div>
            {!readOnly && <div className="biomech-actions no-print">
              <button type="button" className="btn btn-primary" onClick={rerun}>
                Rerun analysis
              </button>
            </div>}
          </div>
        </div>
      );
    }

    const metrics = bundle?.metrics || {};
    const comparison = bundle?.comparison || null;
    const feedback = bundle?.feedback || [];

    const printCls = isPrinting ? 'is-printing' : '';

    return (
      <div className={`biomechanics-viewer ${printCls}`}>
        <div className="biomech-toolbar no-print">
          <button type="button" className="btn btn-soft" onClick={exportPdf}>
            Export PDF
          </button>
          {!readOnly && <button type="button" className="btn btn-ghost" onClick={rerun}>
            Rerun
          </button>}
        </div>

        <div className="biomech-grid">
          <VideoWithOverlay
            sessionId={sessionId}
            onFps={onFps}
            seekFrameRef={seekFrameRef}
            analysisWindow={metrics?.analysis_window}
            className="biomech-video-card"
          />
          <IssuesCard comparison={comparison} />
          <TrackingQcCard report={confidenceReport} sessionId={sessionId} onSeekToFrame={seekToFrame} />
          <AngleChart
            title="Elbow angle"
            angleName="right_elbow"
            metrics={metrics}
            reference={reference}
            referenceMetricName="throwing_elbow_flexion_deg_mean"
          />
          <AngleChart
            title="Shoulder angle"
            angleName="right_shoulder"
            metrics={metrics}
            reference={reference}
            referenceMetricName="throwing_shoulder_angle_deg_mean"
          />
          <AngleChart
            title="Hip–shoulder separation"
            angleName="thorax_rotation"
            metrics={metrics}
            reference={reference}
            referenceMetricName="shoulder_hip_separation_deg_mean"
          />
          <FeedbackPanel feedback={feedback} onSeekToFrame={seekToFrame} />
          <TrendView athleteName={athleteName} currentSessionId={sessionId} />
        </div>
      </div>
    );
  }

  function initBiomechTabs() {
    const tabButtons = Array.from(document.querySelectorAll('[data-biomech-tab]'));
    const tabViews = Array.from(document.querySelectorAll('[data-biomech-view]'));
    if (!tabButtons.length || !tabViews.length) return;

    const activate = (name) => {
      tabButtons.forEach((btn) => {
        const active = btn.dataset.biomechTab === name;
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-selected', active ? 'true' : 'false');
        btn.tabIndex = active ? 0 : -1;
      });
      tabViews.forEach((view) => {
        const active = view.dataset.biomechView === name;
        view.classList.toggle('is-active', active);
      });
      if (name === 'viewer') mountInto('biomechanicsViewerRoot');
    };

    tabButtons.forEach((btn, index) => {
      btn.addEventListener('click', () => activate(btn.dataset.biomechTab));
      btn.addEventListener('keydown', (event) => {
        const offset = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
        if (!offset && event.key !== 'Home' && event.key !== 'End') return;
        event.preventDefault();
        const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabButtons.length - 1 :
          (index + offset + tabButtons.length) % tabButtons.length;
        tabButtons[next].click();
        tabButtons[next].focus();
      });
    });
  }

  function mountInto(root, opts = {}) {
    const element = typeof root === 'string' ? document.getElementById(root) : root;
    if (!element) return;

    const sessionId = opts.sessionId || element.dataset.sessionId;
    if (!sessionId) return;
    const athleteName =
      opts.athleteName != null ? String(opts.athleteName) : String(element.dataset.athleteName || '');
    const viewer = (
      <BiomechanicsViewer sessionId={sessionId} athleteName={athleteName} readOnly={element.dataset.readOnly === 'true'} />
    );

    if (ReactDOM.createRoot) {
      let reactRoot = element.__biomechReactRoot;
      if (!reactRoot) {
        reactRoot = ReactDOM.createRoot(element);
        element.__biomechReactRoot = reactRoot;
      }
      reactRoot.render(viewer);
      return;
    }
    // React 17 fallback.
    ReactDOM.render(viewer, element);
  }

  function unmountInto(root) {
    const element = typeof root === 'string' ? document.getElementById(root) : root;
    if (!element) return;
    if (ReactDOM.createRoot && element.__biomechReactRoot) {
      element.__biomechReactRoot.unmount();
      element.__biomechReactRoot = null;
      return;
    }
    if (ReactDOM.unmountComponentAtNode) {
      ReactDOM.unmountComponentAtNode(element);
      return;
    }
    element.innerHTML = '';
  }

  window.BiomechanicsViewer = window.BiomechanicsViewer || {};
  window.BiomechanicsViewer.mount = mountInto;
  window.BiomechanicsViewer.unmount = unmountInto;

  function boot() {
    initBiomechTabs();
    const root = document.getElementById('biomechanicsViewerRoot');
    if (root && !root.closest('[data-biomech-view]:not(.is-active)')) mountInto(root);
  }

  if (document.readyState === 'loading') {
    window.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
