import { useState } from "react";
import { Button } from "@mantine/core";
import { IconChevronRight, IconHomePlus, IconPlus } from "@tabler/icons-react";

import type { PropertyReport } from "../api/client";
import { formatChange, formatCurrency, formatPct } from "../lib/format";
import { monthlyFlow, nextPayment, owned } from "../lib/property";
import { PropertyEditor } from "./PropertyEditor";
import { PropertyView } from "./PropertyView";

const day = (value: string) => value.split("-").reverse().join("/");

export function PropertiesView({ reports, selected, onSelect, onSaved, onRemove }: {
  reports: PropertyReport[];
  selected: string | null;
  onSelect: (id: string | null) => void;
  onSaved: (text?: string) => Promise<void>;
  onRemove: (report: PropertyReport) => void;
}) {
  const [adding, setAdding] = useState(false);
  const several = reports.length > 1;
  const current = several ? reports.find((report) => report.id === selected) : reports[0];
  const sum = (amount: (report: PropertyReport) => number) =>
    reports.reduce((total, report) => total + owned(report.home, amount(report)), 0);
  const value = sum((report) => report.value);
  const debt = sum((report) => report.debt);
  const partial = reports.some((report) => report.home.ownership < 100);

  return <>
    {current ? (
      <PropertyView key={current.id} report={current} onSaved={() => void onSaved()} onRemove={() => onRemove(current)}
        onAdd={several ? undefined : () => setAdding(true)} onBack={several ? () => onSelect(null) : undefined} />
    ) : (
      <div className="property">
        <div className="home-title">
          <div><h1>Real Estate</h1><p>{several ? `${reports.length} inmuebles${partial ? " · Importes según tu parte de cada uno" : ""}` : "Todavía no tienes inmuebles"}</p></div>
          <Button className="money-primary" leftSection={<IconPlus size={17} />} onClick={() => setAdding(true)}>Añadir inmueble</Button>
        </div>
        {several ? <>
          <dl className="money-highlights estate-totals">
            <div><dt>Patrimonio en inmuebles</dt><dd>{formatCurrency(value - debt)}</dd></div>
            <div><dt>Valor total</dt><dd>{formatCurrency(value)}</dd></div>
            <div><dt>Deuda hipotecaria</dt><dd>{formatCurrency(debt)}</dd></div>
            <div><dt>Flujo estimado</dt><dd>{formatChange(sum(monthlyFlow))} <span>/ mes</span></dd></div>
          </dl>
          <div className="estate-cards">
            {reports.map((report) => {
              const { home } = report;
              const next = nextPayment(report);
              const equity = report.value - report.debt;
              return <button key={report.id} type="button" className="home-panel estate-card" onClick={() => onSelect(report.id)}>
                <span className="home-flex"><b>{home.name}</b><IconChevronRight size={18} aria-hidden /></span>
                <span className="home-amount">{formatCurrency(owned(home, equity))}</span>
                <span className="estate-note">{home.ownership < 100 ? `Tu ${formatPct(home.ownership / 100)} del patrimonio` : "Patrimonio en el inmueble"}</span>
                <span className="ownership" aria-hidden><span style={{ width: `${Math.max(0, equity / report.value * 100)}%` }} /></span>
                <span className="estate-line"><span>Valor</span><b>{formatCurrency(owned(home, report.value))}</b></span>
                <span className="estate-line"><span>Hipoteca</span><b>{report.debt ? formatCurrency(owned(home, report.debt)) : "Sin deuda"}</b></span>
                <span className="estate-line"><span>Flujo mensual</span><b>{formatChange(owned(home, monthlyFlow(report)))}</b></span>
                {next && <span className="estate-line"><span>Próximo recibo · {day(next.date)}</span><b>{formatCurrency(owned(home, next.total), 2)}</b></span>}
              </button>;
            })}
          </div>
        </> : (
          <section className="home-panel estate-empty">
            <IconHomePlus size={30} aria-hidden />
            <p>Añade una casa, un local o cualquier otro inmueble, con o sin hipoteca. Su valor menos la deuda contará en tu patrimonio.</p>
          </section>
        )}
      </div>
    )}
    {adding && <PropertyEditor mode="create" close={() => setAdding(false)} saved={(report) => {
      setAdding(false);
      onSelect(report.id);
      void onSaved("Inmueble añadido");
    }} />}
  </>;
}
