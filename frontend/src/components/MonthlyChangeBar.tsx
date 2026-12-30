import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatCurrency, formatMonth } from "../lib/format";

export function MonthlyChangeBar({
  changes,
}: {
  changes: Array<{ month: string; category: string; change: number }>;
}) {
  const rows = changes
    .filter((r) => r.category === "Total")
    .slice(-18)
    .map((r) => ({ month: r.month, change: r.change }));

  if (!rows.length) return null;

  return (
    <ResponsiveContainer width="100%" height={320}>
      <BarChart data={rows}>
        <CartesianGrid strokeDasharray="3 6" vertical={false} stroke="#30414d" />
        <XAxis dataKey="month" tickFormatter={(month) => formatMonth(String(month))} tickLine={false} axisLine={false} tick={{ fontSize: 12, fill: "#a8bbc8" }} />
        <YAxis
          tickLine={false} axisLine={false} tick={{ fontSize: 12, fill: "#a8bbc8" }}
          tickFormatter={(v) => formatCurrency(Number(v))}
          width={90}
        />
        <Tooltip
          contentStyle={{ background: "#15232d", border: "1px solid #334754", borderRadius: 10 }}
          itemStyle={{ color: "#edf5f6" }}
          cursor={{ fill: "#ffffff08" }}
          isAnimationActive={false}
          formatter={(v) => formatCurrency(Number(v))}
          labelFormatter={(month) => formatMonth(String(month), true)}
        />
        <ReferenceLine y={0} stroke="#666" opacity={0.6} />
        <Bar name="Variación" dataKey="change" maxBarSize={32} radius={3} isAnimationActive={false}>
          {rows.map(row => <Cell key={row.month} fill={row.change < 0 ? "#ffadab" : "#71d9bf"} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

