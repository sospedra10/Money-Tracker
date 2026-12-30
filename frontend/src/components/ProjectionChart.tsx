import { useId } from "react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { formatCurrency, formatMonth } from "../lib/format";

const axisCurrency = new Intl.NumberFormat("es-ES", {
  notation: "compact", maximumFractionDigits: 1, style: "currency", currency: "EUR",
});

export function ProjectionChart({ data }: { data: { date: string; value: number }[] }) {
  const gradientId = useId();
  if (!data.length) return null;
  // Long projections label each year once; short ones need the month.
  const byYear = data.length > 37;
  const ticks = byYear ? data.filter((row) => row.date.slice(5, 7) === "01").map((row) => row.date) : undefined;

  return (
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <AreaChart data={data} margin={{ top: 10, right: 22, bottom: 2, left: 0 }} accessibilityLayer>
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#6ee7d0" stopOpacity={0.22} />
            <stop offset="100%" stopColor="#6ee7d0" stopOpacity={0.015} />
          </linearGradient>
        </defs>
        <CartesianGrid stroke="#263543" strokeDasharray="3 6" vertical={false} />
        <XAxis dataKey="date" ticks={ticks} axisLine={false} tickLine={false} minTickGap={30} tickMargin={10}
          tick={{ fontSize: 12, fill: "#a8bbc9" }}
          tickFormatter={(date) => byYear ? String(date).slice(0, 4) : formatMonth(String(date).slice(0, 7))} />
        <YAxis axisLine={false} tickLine={false} tickMargin={8} width={66} tickCount={5}
          tick={{ fontSize: 12, fill: "#a8bbc9" }} tickFormatter={(value) => axisCurrency.format(Number(value))} />
        <Tooltip
          labelFormatter={(date) => formatMonth(String(date).slice(0, 7), true)}
          formatter={(value) => [formatCurrency(Number(value)), "Patrimonio previsto"]}
          contentStyle={{ background: "#15232d", border: "1px solid #334754", borderRadius: 10, fontSize: 13 }}
          labelStyle={{ color: "#eef5f7" }}
          itemStyle={{ color: "#d4f5ec" }}
          isAnimationActive={false}
        />
        <Area type="linear" dataKey="value" stroke="#77edcf" fill={`url(#${gradientId})`} strokeWidth={2.6}
          dot={false} activeDot={{ r: 5 }} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}
