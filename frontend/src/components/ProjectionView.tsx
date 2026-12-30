import { useEffect, useRef, useState } from "react";
import { ActionIcon, Loader, NumberInput } from "@mantine/core";
import { IconInfoCircle, IconX } from "@tabler/icons-react";

import type { DashboardResponse, ProjectionSettings, PropertyReport } from "../api/client";
import { formatChange, formatCurrency, formatYears } from "../lib/format";
import { categoryLabels, CATEGORY_COLORS } from "./colors";
import { ProjectionChart } from "./ProjectionChart";

/** Keeps what is being typed locally, and reports only complete values within range. */
function SettingInput({ value, onCommit, min, max, decimals = 0, label, placeholder, suffix, controls = false, clearable = false }: {
  value: number | null; onCommit: (value: number | null) => void; min: number; max: number; decimals?: number;
  label: string; placeholder?: string; suffix?: string; controls?: boolean; clearable?: boolean;
}) {
  const [draft, setDraft] = useState<number | string>(value ?? "");
  const committed = useRef(value);
  useEffect(() => {
    if (value === committed.current) return;
    committed.current = value;
    setDraft(value ?? "");
  }, [value]);
  function commit(next: number | null) {
    if (next === committed.current) return;
    committed.current = next;
    onCommit(next);
  }
  return <NumberInput
    aria-label={label} value={draft} min={min} max={max} decimalScale={decimals} allowDecimal={decimals > 0}
    allowNegative={min < 0} decimalSeparator="," thousandSeparator="." hideControls={!controls} placeholder={placeholder}
    rightSection={controls ? undefined : clearable && draft !== ""
      ? <ActionIcon size="sm" variant="subtle" color="gray" aria-label={`Volver al valor automático en ${label}`} onClick={() => { setDraft(""); commit(null); }}><IconX size={14} /></ActionIcon>
      : suffix}
    onChange={(next) => {
      setDraft(next);
      if (next === "") { if (clearable) commit(null); return; }
      const number = Number(next);
      if (next !== "-" && Number.isFinite(number) && number >= min && number <= max) commit(number);
    }}
    onBlur={() => { if (draft === "" && !clearable) setDraft(committed.current ?? ""); }}
  />;
}

export function ProjectionView({ projection, settings, onChange, properties, busy, onOpenProperties }: {
  projection: NonNullable<DashboardResponse["projection"]>;
  settings: ProjectionSettings;
  onChange: (settings: ProjectionSettings) => void;
  properties: PropertyReport[];
  busy: boolean;
  onOpenProperties: () => void;
}) {
  const rows = projection.category_breakdown;
  const today = rows.reduce((sum, row) => sum + row.current_balance, 0);
  const final = projection.deterministic.at(-1)?.value ?? today;
  const contribution = rows.reduce((sum, row) => sum + (row.manual_contribution ?? row.inferred_monthly_contribution), 0);
  const milestones = projection.summary.filter((item) => item.years < projection.years);
  const { unapplied_outflows: outflows, unseen_mortgage: mortgage } = projection.warnings;
  const name = (category: string) => categoryLabels[category] ?? category;
  const horizon = formatYears(projection.years);

  const setContribution = (category: string, amount: number | null) => {
    const contributions = { ...settings.contributions };
    if (amount === null) delete contributions[category];
    else contributions[category] = amount;
    onChange({ ...settings, contributions });
  };

  return <div className="projection" aria-busy={busy}>
    <div className="projection-column">
    <section className="net-worth">
      <div className="net-worth-heading">
        <div>
          <h1>Patrimonio neto en {horizon}</h1>
          <p className="net-worth-total">{formatCurrency(final)}</p>
          <div className="net-worth-comparison">
            <span className={final < today ? "negative" : "positive"}>{formatChange(final - today)}</span>
            <span>sobre los {formatCurrency(today)} de hoy</span>
            {busy && <Loader size={14} color="teal" aria-label="Recalculando" />}
          </div>
        </div>
        <div className="projection-years">
          <span aria-hidden>Años</span>
          <SettingInput label="Años de proyección" value={settings.years} min={1} max={40} controls
            onCommit={(years) => years && onChange({ ...settings, years })} />
        </div>
      </div>
      <div className="net-worth-plot"><ProjectionChart data={projection.deterministic} /></div>
    </section>

    {milestones.length > 0 && <dl className="money-highlights projection-milestones">
      {milestones.map((item) => <div key={item.years}><dt>En {formatYears(item.years)}</dt><dd>{formatCurrency(item.total)}</dd></div>)}
    </dl>}
    </div>

    <div className="projection-column">

    {(outflows.length > 0 || mortgage > 0) && <div className="projection-notes" role="note">
      <IconInfoCircle size={19} aria-hidden />
      <div>
        {outflows.map((item) => <p key={item.category}>
          La media incluye salidas de {formatCurrency(item.monthly)} al mes en {name(item.category)}, pero esa categoría se queda sin saldo.
          Si pasaste ese dinero a otra cuenta, allí puede estar contando como ahorro nuevo y la proyección saldría alta.
        </p>)}
        {mortgage > 0 && <p>La media solo usa meses anteriores a la firma, así que aún no refleja la hipoteca ({formatCurrency(mortgage)} al mes). Se ajustará al registrar nuevos meses.</p>}
        <p>Si quieres corregirlo, escribe tu propia aportación en la tabla.</p>
      </div>
    </div>}

    <section className="home-panel">
      <div className="projection-table-heading">
        <div>
          <h2>Supuestos por categoría</h2>
          <p>La aportación se calcula con tus registros. Escribe un importe para usar el tuyo o déjalo vacío para volver al automático.</p>
        </div>
        <div className="projection-years">
          <span aria-hidden>Meses para la media</span>
          <SettingInput label="Meses para calcular la aportación media" value={settings.lookback_months} min={1} max={24} controls
            onCommit={(months) => months && onChange({ ...settings, lookback_months: months })} />
        </div>
      </div>
      <table className="projection-table">
        <thead><tr><th>Categoría</th><th>Hoy</th><th>Aportación al mes</th><th>Rentabilidad anual</th><th>En {horizon}</th></tr></thead>
        <tbody>
          {rows.map((row) => {
            const label = name(row.category);
            const estate = row.category === "Home Equity";
            const manual = settings.contributions[row.category] ?? null;
            return <tr key={row.category}>
              <th scope="row"><span className="category-dot" style={{ background: CATEGORY_COLORS[row.category] }} />{label}</th>
              <td data-label="Hoy">{formatCurrency(row.current_balance)}</td>
              {estate ? <td colSpan={2} className="projection-estate">
                {properties.length ? <button type="button" onClick={onOpenProperties}>
                  {properties.length === 1 ? `Según su hipoteca y un ${properties[0].home.growth.toLocaleString("es-ES")} % anual` : "Según la hipoteca y variación de cada inmueble"}
                </button> : "Se mantiene el valor actual"}
              </td> : <>
                <td data-label="Aportación al mes">
                  <SettingInput label={`Aportación mensual de ${label}`} value={manual} min={-1e6} max={1e6} decimals={2} clearable
                    placeholder={`Auto ${formatChange(row.inferred_monthly_contribution)}`} onCommit={(amount) => setContribution(row.category, amount)} />
                  {manual !== null && <small>Automática: {formatChange(row.inferred_monthly_contribution)}</small>}
                </td>
                <td data-label="Rentabilidad anual">
                  <SettingInput label={`Rentabilidad anual de ${label}`} value={Math.round((settings.rates[row.category] ?? 0) * 1e6) / 1e4} min={-100} max={1000} decimals={2} suffix="%"
                    onCommit={(rate) => rate !== null && onChange({ ...settings, rates: { ...settings.rates, [row.category]: rate / 100 } })} />
                </td>
              </>}
              <td data-label={`En ${horizon}`}><strong>{formatCurrency(row.projected_balance)}</strong></td>
            </tr>;
          })}
        </tbody>
        <tfoot><tr>
          <th scope="row">Total</th>
          <td data-label="Hoy">{formatCurrency(today)}</td>
          <td data-label="Aportación al mes">{formatChange(contribution)}</td>
          <td className="projection-blank" />
          <td data-label={`En ${horizon}`}><strong>{formatCurrency(final)}</strong></td>
        </tr></tfoot>
      </table>
      <p>Proyección con rentabilidades constantes, sin impuestos ni inflación. Los cambios se guardan solos.</p>
    </section>
    </div>
  </div>;
}
