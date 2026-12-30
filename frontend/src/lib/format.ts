// "always" also separates four-digit amounts (1.817 €), so columns line up.
const grouping = { useGrouping: "always" } as unknown as Intl.NumberFormatOptions;
const euro = new Intl.NumberFormat("es-ES", {
  style: "currency", currency: "EUR", maximumFractionDigits: 0, ...grouping,
});
const euroWithCents = new Intl.NumberFormat("es-ES", { style: "currency", currency: "EUR", ...grouping });
const percent = new Intl.NumberFormat("es-ES", { style: "percent", maximumFractionDigits: 1 });
const shortMonth = new Intl.DateTimeFormat("es-ES", { month: "short", year: "2-digit" });
const longMonth = new Intl.DateTimeFormat("es-ES", { month: "long", year: "numeric" });
const longDay = new Intl.DateTimeFormat("es-ES", { dateStyle: "long" });

/** Rounds first, so tiny negatives never show as "-0 €". */
function round(value: number, precision: 0 | 2) {
  const factor = precision === 2 ? 100 : 1;
  return Math.round(value * factor) / factor || 0;
}

export function formatCurrency(value: number, precision: 0 | 2 = 0): string {
  return (precision === 2 ? euroWithCents : euro).format(round(value, precision));
}

/** Like formatCurrency, with a plus sign on increases. */
export function formatChange(value: number, precision: 0 | 2 = 0): string {
  return (round(value, precision) > 0 ? "+" : "") + formatCurrency(value, precision);
}

export function formatPct(value: number): string {
  return percent.format(value || 0);
}

/** "2026-12" as "dic 26", or "diciembre de 2026". */
export function formatMonth(month: string, long = false): string {
  return (long ? longMonth : shortMonth).format(new Date(`${month}-01T00:00`));
}

/** "2026-12-19" as "19 de diciembre de 2026". */
export function formatDay(day: string): string {
  return longDay.format(new Date(`${day}T00:00`));
}

export function formatYears(years: number): string {
  return years === 1 ? "1 año" : `${years} años`;
}

export function formatDateTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return new Intl.DateTimeFormat("es-ES", {
    dateStyle: "short",
    timeStyle: "short",
  }).format(date);
}

export function toDateTimeLocalValue(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  const pad = (part: number) => String(part).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}
