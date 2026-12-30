import { useState } from "react";
import { Button, Group, Select } from "@mantine/core";
import { IconAdjustments, IconArrowLeft, IconArrowUpRight, IconPlus } from "@tabler/icons-react";
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { PropertyReport } from "../api/client";
import { formatCurrency, formatPct } from "../lib/format";
import { monthlyCosts, monthlyFlow, nextPayment, owned } from "../lib/property";
import { PropertyEditor, changeLabels, type EditorMode } from "./PropertyEditor";
import "./property.css";

const eur = (v: number) => formatCurrency(v, 2);
const day = (s: string) => s.split("-").reverse().join("/");
const mint = "#82efd2";
const peach = "#ffab91";

function Ledger({rows}: {rows: [string, string][]}) {
  return <dl className="home-ledger">{rows.map(([name, value]) =>
    <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>;
}

export function PropertyView({report, onSaved, onRemove, onAdd, onBack}: {
  report: PropertyReport; onSaved: () => void; onRemove: () => void; onAdd?: () => void; onBack?: () => void;
}) {
  const {home:h, value, debt, payments, today, confirmed} = report;
  const [editor,setEditor] = useState<EditorMode | null>(null);
  const next = nextPayment(report);
  const mortgaged = h.principal > 0;
  const shared = h.ownership < 100;
  const pct = `${h.ownership.toLocaleString("es-ES")} %`;
  const bank = h.bank || "tu banco";
  // Only worth suggesting once some time has passed since the last valuation.
  const revalue = h.growth !== 0 && Date.parse(today) - Date.parse(report.valued) >= 90 * 86400000;
  const firstRegular = payments.find(row => row.date > today && row.principal > 0);
  const years = [...new Set(payments.map(row => row.date.slice(0,4)))];
  const [selected,setSelected] = useState("");
  const year = years.includes(selected) ? selected : (next ?? payments.at(-1))?.date.slice(0,4) ?? "";
  const visible = payments.filter(row => row.date.startsWith(year));
  const equity = value - debt;
  const costs = h.itp + h.closing + h.renovations;
  const invested = h.purchase + costs;
  const recurring = monthlyCosts(h);
  const regular = h.payment + h.postage;
  const points = report.points.map(p => ({...p, time:Date.parse(p.date), equity:p.value-p.debt}));
  const last = points[points.length-1];
  const [cursor,setCursor] = useState<number>();
  const point = points[cursor ?? points.length-1] ?? last;
  const total = payments.reduce((sum,p) => sum + p.total,0);
  const hasChanges = h.changes.some(c => c.kind !== "valuation");
  const open = (mode:EditorMode) => setEditor(mode);
  const purchase = <section className="home-panel">
        <h2>Compra e inversión</h2>
        <Ledger rows={[["Precio de compra",eur(h.purchase)],["Valor inicial",eur(h.appraisal)],["Entrada",eur(h.purchase-h.principal)],["ITP o IVA",eur(h.itp)],["Notaría, registro y otros",eur(h.closing)],["Reformas",eur(h.renovations)],["Entrada y gastos",eur(invested-h.principal)]]}/>
        <p>Diferencia entre valor inicial y compra de {eur(h.appraisal-h.purchase)} antes de gastos. Es una estimación.</p>
      </section>;
  return <div className="property">
    <div className="home-title">
      <div>
        {onBack && <button type="button" className="home-back" onClick={onBack}><IconArrowLeft size={16} aria-hidden/> Todos los inmuebles</button>}
        <h1>{h.name}</h1><p>{pct} de propiedad · Firma el {day(h.signed)}{mortgaged && h.bank ? ` · ${h.bank}` : ""}</p>
      </div>
      <Group gap="xs">
        {onAdd && <Button variant="default" leftSection={<IconPlus size={17}/>} onClick={onAdd}>Añadir inmueble</Button>}
        <Button variant="default" leftSection={<IconAdjustments size={17}/>} onClick={() => open("settings")}>Editar datos</Button>
        <Button className="money-primary" onClick={() => open("new")}>Actualizar</Button>
      </Group>
    </div>
    <div className="overview-grid">
      <section className="home-panel home-hero">
        <div className="home-flex"><h2>{shared ? "Tu patrimonio en el inmueble" : "Patrimonio en el inmueble"}</h2><span className="home-tag">{confirmed === today ? "Saldo verificado" : "Estimado"}</span></div>
        <div className="home-total">{eur(owned(h, equity))}</div>
        <p>Valor actual de referencia · {eur(value)} desde el {day(report.valued)}</p>
        {revalue && <p className="revalue">Según tu {h.growth.toLocaleString("es-ES")} % anual, hoy valdría unos {formatCurrency(report.estimate)}.
          <button type="button" onClick={() => open("revalue")}>Revisar valor</button></p>}
        {shared && <p>Tienes el {pct}. El resto de importes de esta página son del inmueble completo.</p>}
        <div className="ownership" aria-hidden><span style={{width:Math.max(0, equity/value*100)+"%"}} /></div>
        <div className="home-flex">
          <div><b style={{color:mint}}>Capital propio · {formatPct(equity/value)}</b><strong>{eur(equity)}</strong></div>
          {mortgaged && <div className="align-end"><b style={{color:peach}}>Hipoteca · {formatPct(debt/value)}</b><strong>{eur(debt)}</strong></div>}
        </div>
        {mortgaged && <div className="home-progress">
          <div className="home-flex"><span>Capital amortizado</span><b>{eur(h.principal-debt)} · {formatPct(1-debt/h.principal)}</b></div>
          <progress aria-label="Capital amortizado" max={h.principal} value={Math.max(0,h.principal-debt)}/>
          <p>{confirmed ? "Último saldo confirmado el "+day(confirmed) : "Calculado desde el capital inicial"}. Las cuotas previstas no modifican tus cuentas bancarias.</p>
        </div>}
      </section>
      {!mortgaged ? purchase : <section className="home-panel">
        <div className="home-flex"><h2>{next ? "Próximo recibo" : "Sin cuotas previstas"}</h2><span>{next && day(next.date)}</span></div>
        {next && <>
          <div className="home-amount">{eur(next.total)}</div>
          <p>{next.principal === 0 ? "Ajuste inicial · Solo intereses y correo" : h.postage ? "Cuota prevista con gastos de correo" : "Cuota prevista"}</p>
          <Ledger rows={[["Capital amortizado",eur(next.principal)],["Intereses",eur(next.interest)],["Correo",eur(h.postage)],["Deuda tras el recibo",eur(next.debt)]]}/>
          <p>Cuota ordinaria de {eur(regular)}{h.postage > 0 && " con correo"} · TIN fijo del {h.rate.toLocaleString("es-ES")} %</p>
          {firstRegular && next !== firstRegular && <p>El {day(firstRegular.date)} se prevén {eur(firstRegular.principal)} de capital y {eur(firstRegular.interest)} de intereses.</p>}
        </>}
      </section>}
    </div>
    <div className={mortgaged ? "overview-grid" : undefined}>
      <section className="home-panel">
        <div className="home-flex"><h2>Evolución del patrimonio</h2><span>{h.growth.toLocaleString("es-ES")} % anual</span></div>
        <div className="curve-labels">
          <b>{day(point.date)}</b>
          <span style={{color:mint}}>Capital propio {formatCurrency(point.equity)}</span>
          {mortgaged && <span style={{color:peach}}>Deuda {formatCurrency(point.debt)}</span>}
        </div>
        <div className="home-chart">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={points} margin={{top:8,right:18,left:0,bottom:0}}
              onMouseMove={state => { if (typeof state.activeTooltipIndex === "number") setCursor(state.activeTooltipIndex); }}>
              <defs><linearGradient id="capitalFill" x1="0" x2="0" y1="0" y2="1">
                <stop offset="0%" stopColor={mint} stopOpacity=".22"/><stop offset="100%" stopColor={mint} stopOpacity=".01"/>
              </linearGradient></defs>
              <CartesianGrid vertical={false} stroke="#30414d" strokeDasharray="3 6"/>
              <XAxis dataKey="time" type="number" domain={["dataMin","dataMax"]} minTickGap={32} tickFormatter={v => String(new Date(v).getUTCFullYear())} tickLine={false} axisLine={false}/>
              <YAxis width={60} tickLine={false} axisLine={false} domain={[(v:number)=>Math.min(0,v),"auto"]} tickFormatter={v => formatCurrency(v/1000).replace("€","mil")}/>
              <Tooltip content={() => null} cursor={false} isAnimationActive={false}/>
              <ReferenceLine x={point.time} stroke="#b6cbd6" strokeDasharray="3 4"/>
              <Area dataKey="equity" stroke={mint} fill="url(#capitalFill)" dot={false} strokeWidth={2.5} isAnimationActive={false}/>
              {mortgaged && <Line dataKey="debt" stroke={peach} dot={false} strokeWidth={2} isAnimationActive={false}/>}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <input aria-label="Fecha de la evolución" aria-valuetext={day(point.date)} type="range" min="0" max={points.length-1}
          value={points.indexOf(point)} onChange={e => setCursor(Number(e.target.value))}/>
        <p>{mortgaged ? "Desde la firma hasta el último vencimiento." : "Desde la firma y con una previsión a 15 años."} La variación anual solo afecta a la proyección futura.</p>
      </section>
      {mortgaged && purchase}
    </div>
    {mortgaged && <section className="home-panel">
      <div className="home-flex"><h2>Calendario hipotecario</h2>
        <Select aria-label="Año de las cuotas" w={105} data={years} value={year} allowDeselect={false} onChange={v => setSelected(v ?? "")}/>
      </div>
      <p>{h.months} mensualidades{h.adjustment > 0 && " más el ajuste inicial"} · {eur(h.payment)} sin correo · Último recibo estimado el {payments.length ? day(payments[payments.length-1].date) : "—"}</p>
      {visible.length > 1 && <div className="curve-labels">
        <b>Total de {year} · {eur(visible.reduce((sum,r) => sum+r.total, 0))}</b>
        <span style={{color:mint}}>Capital {eur(visible.reduce((sum,r) => sum+r.principal, 0))}</span>
        <span style={{color:peach}}>Intereses {eur(visible.reduce((sum,r) => sum+r.interest, 0))}</span>
      </div>}
      <div className="payment-scroll" role="region" aria-label="Cuotas estimadas">
        <table><thead><tr>{["Fecha","Capital","Intereses","Correo","Recibo","Deuda restante"].map(t=><th key={t}>{t}</th>)}</tr></thead>
          <tbody>{visible.map(row=><tr key={row.date} className={row===next ? "next-payment" : ""}>
            <td data-label="Fecha">{day(row.date)}</td>
            <td data-label="Capital">{eur(row.principal)}</td>
            <td data-label="Intereses">{eur(row.interest)}</td>
            <td data-label="Correo">{eur(h.postage)}</td>
            <td data-label="Recibo">{eur(row.total)}</td>
            <td data-label="Deuda restante">{eur(row.debt)}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p>Estimación con cuota constante y último recibo ajustado. {hasChanges ? "Incluye los cambios de deuda registrados. Confirma los importes con " + bank + "." : !h.fein_total ? `Recibos y correo estimados por ${eur(total)}.` :
        `Recibos y correo estimados por ${eur(total)}. La FEIN indica ${eur(h.fein_total)} en total. Diferencia sin desglosar de ${eur(h.fein_total-total)}.`}</p>
    </section>}
    <div className="overview-grid">
      <section className="home-panel">
        <div className="home-flex"><h2>Gastos y alquiler</h2><button onClick={()=>open("settings")}>Editar <IconArrowUpRight size={16}/></button></div>
        <Ledger rows={[["Gastos mensuales prorrateados",eur(recurring)],["Alquiler mensual",eur(h.rent)],
          [next ? "Flujo mensual con cuota ordinaria" : "Flujo mensual",eur(monthlyFlow(report))],
          ["Rentabilidad bruta anual",h.rent ? formatPct(h.rent*12/invested) : "—"],
          ["Rentabilidad neta antes de financiación",h.rent ? formatPct((h.rent-recurring)*12/invested) : "—"]]}/>
        <p>Escenario mensual según los importes introducidos. Incluye IBI, comunidad, seguros y mantenimiento. Rentabilidades sobre compra y gastos, antes de impuestos.</p>
      </section>
      <section className="home-panel">
        <h2>Actualizaciones</h2>
        <p>{mortgaged ? `Confirma el saldo de ${bank}, registra una amortización anticipada o añade una nueva valoración.` : "Añade una nueva valoración cuando cambie el valor."}</p>
        {h.changes.map((c,i)=> <button key={i} className="home-event" onClick={()=>open(i)}>
          <span>{changeLabels[c.kind]}<small>{day(c.date)}</small></span>{eur(c.amount)}</button>)}
        <Button mt="md" variant="light" onClick={()=>open("new")}>Registrar actualización</Button>
      </section>
    </div>
    {editor !== null && <PropertyEditor report={report} mode={editor} close={()=>setEditor(null)}
      saved={()=>{ setEditor(null); onSaved(); }} remove={() => {
        if (window.confirm(`¿Eliminar ${h.name}? Dejará de contar en tu patrimonio, también en los meses anteriores.`)) { setEditor(null); onRemove(); }
      }} />}
  </div>;
}
