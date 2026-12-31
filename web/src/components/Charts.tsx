"use client";

import React, { useEffect, useRef } from "react";

export function thresholdColor(pct: number): string {
  if (pct >= 90) return "#f2495c";
  if (pct >= 70) return "#fade2a";
  return "#73bf69";
}

export function RadialGauge({
  value,
  unit = "%",
  subtitle,
}: {
  value: number;
  unit?: string;
  subtitle?: string;
}) {
  const clamped = Math.max(0, Math.min(100, Number.isFinite(value) ? value : 0));
  const color = thresholdColor(clamped);
  const cx = 80;
  const cy = 82;
  const r = 60;
  const endAngle = Math.PI + (clamped / 100) * Math.PI;
  const x0 = cx - r;
  const y0 = cy;
  const x1 = cx + r * Math.cos(endAngle);
  const y1 = cy + r * Math.sin(endAngle);
  const bgPath = `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`;
  const fgPath = clamped > 0.2 ? `M ${x0} ${y0} A ${r} ${r} 0 0 1 ${x1.toFixed(2)} ${y1.toFixed(2)}` : "";

  return (
    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
      <svg style={{ width: 146, height: 92 }} viewBox="0 0 160 100">
        <path d={bgPath} fill="none" stroke="#262b32" strokeWidth={11} strokeLinecap="round" />
        {fgPath ? (
          <path d={fgPath} fill="none" stroke={color} strokeWidth={11} strokeLinecap="round" />
        ) : null}
        <text
          x={cx}
          y={cy - 10}
          textAnchor="middle"
          fill={color}
          fontSize="23"
          fontWeight="700"
        >
          {clamped.toFixed(1)}
          {unit}
        </text>
      </svg>
      {subtitle ? (
        <div style={{ fontSize: 11, color: "var(--text-muted)", textAlign: "center" }}>{subtitle}</div>
      ) : null}
    </div>
  );
}

export interface ChartSeries {
  label: string;
  color: string;
  fill?: string;
  data: number[];
}

function calcStats(arr: number[]) {
  if (arr.length === 0) return { min: 0, mean: 0, max: 0, last: 0 };
  let min = arr[0];
  let max = arr[0];
  let sum = 0;
  for (const v of arr) {
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  return { min, mean: sum / arr.length, max, last: arr[arr.length - 1] };
}

export function TimeSeriesChart({
  timestamps,
  series,
  yFixedMax = null,
  unit = "",
  height = 195,
}: {
  timestamps: number[];
  series: ChartSeries[];
  yFixedMax?: number | null;
  unit?: string;
  height?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, rect.width);
    const h = Math.max(120, rect.height);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const padL = 46;
    const padR = 10;
    const padT = 10;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    let yMax = yFixedMax ?? 1;
    if (yFixedMax === null) {
      let peak = 1;
      for (const s of series) {
        for (const v of s.data) {
          if (v > peak) peak = v;
        }
      }
      yMax = peak * 1.18;
    }

    ctx.strokeStyle = "#23282e";
    ctx.fillStyle = "#8e949c";
    ctx.font = "10px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const gridN = 4;
    for (let i = 0; i <= gridN; i++) {
      const frac = i / gridN;
      const y = padT + plotH * (1 - frac);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      const val = yMax * frac;
      ctx.fillText(`${val >= 100 ? val.toFixed(0) : val.toFixed(1)}${unit}`, padL - 6, y);
    }

    const n = timestamps.length;
    if (n >= 2) {
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const ticks = Math.min(5, n);
      for (let i = 0; i < ticks; i++) {
        const idx = Math.round((i / (ticks - 1)) * (n - 1));
        const x = padL + (idx / (n - 1)) * plotW;
        const d = new Date(timestamps[idx] * 1000);
        ctx.fillText(d.toTimeString().slice(0, 8), x, padT + plotH + 6);
      }

      for (const s of series) {
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const x = padL + (i / (n - 1)) * plotW;
          const y = padT + plotH * (1 - Math.max(0, Math.min(1, (s.data[i] || 0) / yMax)));
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1.8;
        ctx.stroke();

        if (s.fill) {
          ctx.lineTo(padL + plotW, padT + plotH);
          ctx.lineTo(padL, padT + plotH);
          ctx.closePath();
          ctx.fillStyle = s.fill;
          ctx.fill();
        }
      }
    }
  }, [timestamps, series, yFixedMax, unit]);

  return (
    <div>
      <div style={{ width: "100%", height }}>
        <canvas ref={canvasRef} style={{ width: "100%", height: "100%", display: "block" }} />
      </div>
      <table className="table" style={{ marginTop: 6, fontSize: 11 }}>
        <thead>
          <tr>
            <th>Series</th>
            <th className="num">Min</th>
            <th className="num">Mean</th>
            <th className="num">Max</th>
            <th className="num">Last</th>
          </tr>
        </thead>
        <tbody>
          {series.map((s) => {
            const st = calcStats(s.data);
            return (
              <tr key={s.label}>
                <td>
                  <span
                    style={{
                      display: "inline-block",
                      width: 10,
                      height: 3,
                      borderRadius: 2,
                      background: s.color,
                      marginRight: 6,
                      verticalAlign: "middle",
                    }}
                  />
                  {s.label}
                </td>
                <td className="num">
                  {st.min.toFixed(1)}
                  {unit}
                </td>
                <td className="num">
                  {st.mean.toFixed(1)}
                  {unit}
                </td>
                <td className="num">
                  {st.max.toFixed(1)}
                  {unit}
                </td>
                <td className="num" style={{ fontWeight: 700, color: s.color }}>
                  {st.last.toFixed(1)}
                  {unit}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
