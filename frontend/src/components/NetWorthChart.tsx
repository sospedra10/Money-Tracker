import { useId, useState } from "react";
import { IconAdjustmentsHorizontal, IconTrendingDown, IconTrendingUp } from "@tabler/icons-react";
import {
  Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";

import type { SnapshotRow } from "../api/client";
import { formatCurrency, formatDateTime } from "../lib/format";
import { CATEGORY_COLORS, categoryLabels } from "./colors";

const ranges = [
  { key: "1M", label: "1 mes", months: 1 },
  { key: "3M", label: "3 meses", months: 3 },
  { key: "YTD", label: "Este año" },
  { key: "1Y", label: "1 año", months: 12 },
  { key: "Todo", label: "Todo" },
] as const;

const axisCurrency = new Intl.NumberFormat("es-ES", {
  notation: "compact", maximumFractionDigits: 1, style: "currency", currency: "EUR",
});
const axisDate = new Intl.DateTimeFormat("es-ES", { day: "numeric", month: "short", timeZone: "UTC" });
const fullDate = new Intl.DateTimeFormat("es-ES", { dateStyle: "medium", timeZone: "UTC" });
const percent = new Intl.NumberFormat("es-ES", {
  style: "percent", maximumFractionDigits: 1, signDisplay: "exceptZero",
});

function periodStart(end: number, range: (typeof ranges)[number]) {
  const date = new Date(end);
  if (range.key === "YTD") return Date.UTC(date.getUTCFullYear(), 0, 1);
  if (!("months" in range)) return -Infinity;
  const day = date.getUTCDate();
  date.setUTCDate(1);
  date.setUTCMonth(date.getUTCMonth() - range.months);
  const lastDay = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + 1, 0)).getUTCDate();
  date.setUTCDate(Math.min(day, lastDay));
  return date.getTime();
}

export function NetWorthChart({
  data, total, asOf, gross, debt,
}: { data: SnapshotRow[]; total: number; asOf: string; gross?: number; debt?: number }) {
  const [range, setRange] = useState<(typeof ranges)[number]>(ranges[3]);
  const [categoriesOpen, setCategoriesOpen] = useState(false);
  const [selected, setSelected] = useState<string[]>([]);
  const gradientId = useId();
  const categoryId = useId();
  const points = data.map((row) => ({ ...row, time: Date.parse(String(row.date)) }));
  const last = points.at(-1);
  if (!last) return null;

  const cutoff = periodStart(last.time, range);
  const firstInside = points.findIndex((point) => point.time >= cutoff);
  const start = firstInside > 0 && points[firstInside].time > cutoff ? firstInside - 1 : Math.max(0, firstInside);
  const visible = points.slice(start);
  const first = visible[0];
  const base = Number(data[start].Total);
  const change = total - base;
  const hasComparison = visible.length > 1;
  const Indicator = change < 0 ? IconTrendingDown : IconTrendingUp;
  const tone = change < 0 ? "negative" : change > 0 ? "positive" : "neutral";
  const categories = Object.keys(data[0]).filter((key) =>
    key !== "date" && key !== "Total" && data.some((row) => Number(row[key]) !== 0)
  );

  return (
    <section className="net-worth" aria-labelledby="net-worth-title">
      <div className="net-worth-heading">
        <div>
          <h1 id="net-worth-title">Patrimonio neto</h1>
          <p className="net-worth-total">{formatCurrency(total)}</p>
          <div className="net-worth-comparison" aria-live="polite">
            {hasComparison ? (
              <>
                <span className={tone}><Indicator size={17} aria-hidden />{change > 0 ? "+" : ""}{formatCurrency(change)}{base !== 0 ? ` (${percent.format(change / base)})` : ""}</span>
                <span>desde el {fullDate.format(first.time)}</span>
              </>
            ) : <span>Un solo registro en este periodo</span>}
          </div>
        </div>
        <div className="net-worth-aside">
          <time dateTime={asOf} className="net-worth-updated">Último registro · {formatDateTime(asOf)}</time>
          {debt !== undefined && gross !== undefined && <div className="worth-bridge">
            <span>Patrimonio bruto <strong>{formatCurrency(gross)}</strong></span>
            <span>Deuda hipotecaria <strong>−{formatCurrency(debt)}</strong></span>
          </div>}
        </div>
      </div>
      <div className="net-worth-controls">
        <div className="period-control" role="group" aria-label="Periodo del gráfico">
          {ranges.map((item) => (
            <button key={item.key} type="button" aria-label={item.label} aria-pressed={item.key === range.key} onClick={() => setRange(item)}>{item.key}</button>
          ))}
        </div>
        {!!categories.length && (
          <button type="button" className="series-trigger" aria-expanded={categoriesOpen} aria-controls={categoryId} onClick={() => setCategoriesOpen(!categoriesOpen)}>
            <IconAdjustmentsHorizontal size={18} aria-hidden /> Categorías{selected.length ? ` (${selected.length})` : ""}
          </button>
        )}
      </div>
      <div id={categoryId} className="series-options" hidden={!categoriesOpen} role="group" aria-label="Series del gráfico">
        {categories.map((key) => (
          <button
            key={key}
            type="button"
            aria-pressed={selected.includes(key)}
            onClick={() => setSelected((current) => current.includes(key) ? current.filter((item) => item !== key) : [...current, key])}
          >
            <span className="category-dot" style={{ background: CATEGORY_COLORS[key] }} />
            {categoryLabels[key] ?? key}
          </button>
        ))}
      </div>
      <div className="net-worth-plot" aria-label="Evolución del patrimonio neto">
        <ResponsiveContainer width="100%" height="100%" minWidth={0}>
          <ComposedChart data={visible} margin={{ top: 10, right: 22, bottom: 2, left: 0 }} accessibilityLayer>
            <defs>
              <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#6ee7d0" stopOpacity={0.22} />
                <stop offset="100%" stopColor="#6ee7d0" stopOpacity={0.015} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="#263543" strokeDasharray="3 6" vertical={false} />
            <XAxis
              dataKey="time" type="number" scale="time" domain={["dataMin", "dataMax"]}
              ticks={visible.length === 1 ? [last.time] : undefined}
              axisLine={false} tickLine={false} minTickGap={30} tickMargin={10}
              tick={{ fontSize: 12, fill: "#a8bbc9" }}
              tickFormatter={(value) => axisDate.format(new Date(value))}
            />
            <YAxis axisLine={false} tickLine={false} tickMargin={8} width={60} tickCount={5}
              domain={[(min: number) => Math.min(0, min), "auto"]} tick={{ fontSize: 12, fill: "#a8bbc9" }}
              tickFormatter={(value) => axisCurrency.format(Number(value))}
            />
            <Tooltip
              labelFormatter={(value) => fullDate.format(new Date(Number(value)))}
              formatter={(value, name) => [formatCurrency(Number(value)), categoryLabels[String(name)] ?? name]}
              contentStyle={{ background: "#15232d", border: "1px solid #334754", borderRadius: 10, fontSize: 13 }}
              labelStyle={{ color: "#eef5f7" }}
              itemStyle={{ color: "#d4f5ec" }}
              isAnimationActive={false}
            />
            <Area type="linear" dataKey="Total" stroke="#77edcf" fill={`url(#${gradientId})`}
              strokeWidth={2.6} dot={visible.length === 1} activeDot={{ r: 5 }} isAnimationActive={false}
            />
            {selected.map((key) => (
              <Line key={key} type="linear" dataKey={key} stroke={CATEGORY_COLORS[key] ?? "#a8bbc9"} strokeWidth={1.6}
                dot={visible.length === 1} isAnimationActive={false}
              />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
