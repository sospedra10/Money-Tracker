import { useState } from "react";
import { Alert, Button, Group, Modal, NumberInput, Select, SimpleGrid, Stack, Switch, TextInput } from "@mantine/core";
import { createProperty, saveProperty, type Home, type HomeChange, type PropertyReport } from "../api/client";
import { formatCurrency, toDateTimeLocalValue } from "../lib/format";
import { instalment } from "../lib/property";

export const changeLabels = {
  valuation: "Valoración del inmueble",
  balance: "Capital pendiente confirmado",
  extra: "Amortización anticipada",
};
type Field = Exclude<keyof Home, "changes" | "signed" | "name" | "bank">;
type Labels = Partial<Record<Field, string>>;
const value: Labels = { purchase: "Precio de compra", appraisal: "Valor inicial o tasación", ownership: "Tu parte de la propiedad (%)", growth: "Variación anual prevista (%)" };
const loan: Labels = { principal: "Capital inicial", rate: "TIN fijo (%)", months: "Plazo en cuotas mensuales", payment: "Cuota sin correo", postage: "Correo por recibo", adjustment: "Intereses del primer mes parcial", fein_total: "Total a reembolsar (FEIN)" };
const costs: Labels = { itp: "ITP o IVA", closing: "Notaría, registro y otros", renovations: "Reformas acumuladas" };
const running: Labels = { ibi: "IBI anual", community: "Comunidad mensual", insurance: "Seguros anuales", maintenance: "Mantenimiento anual", rent: "Alquiler mensual" };
const required: Field[] = ["purchase", "appraisal", "ownership", "principal", "rate", "months"];
const percentages: Field[] = ["growth", "rate", "ownership"];
const noLoan = { principal: 0, rate: 0, months: 1, payment: 0, postage: 0, adjustment: 0, fein_total: 0 };

/** "create" adds a property, "settings" edits its data, "new" or an index edits a dated update. */
export type EditorMode = "create" | "settings" | "new" | "revalue" | number;

function blankHome(): Home {
  return {
    name: "", bank: "", ownership: 100, signed: "", purchase: NaN, appraisal: NaN, growth: NaN,
    itp: NaN, closing: NaN, renovations: NaN, ibi: NaN, community: NaN, insurance: NaN, maintenance: NaN, rent: NaN,
    ...noLoan, changes: [],
  };
}

export function PropertyEditor({ report, mode, close, saved, remove }: {
  report?: PropertyReport; mode: EditorMode; close: () => void; saved: (report: PropertyReport) => void;
  remove?: () => void;
}) {
  const [revision] = useState(report?.revision ?? 0);
  const [home, setHome] = useState<Home>(() => report?.home ?? blankHome());
  const [mortgage, setMortgage] = useState(home.principal > 0);
  const today = report?.today ?? toDateTimeLocalValue(new Date().toISOString()).slice(0, 10);
  const [change, setChange] = useState<HomeChange>(() => {
    if (typeof mode === "number") return home.changes[mode];
    const debt = report?.debt ?? 0;
    if (mode === "revalue") return { date: today, kind: "valuation", amount: Math.round(report?.estimate ?? NaN) };
    return debt ? { date: today, kind: "balance", amount: debt } : { date: today, kind: "valuation", amount: NaN };
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [dirty, setDirty] = useState(false);
  const settings = mode === "settings" || mode === "create";
  const estimated = instalment(home.principal, home.rate, home.months);

  function cancel() {
    if (!busy && (!dirty || window.confirm("¿Descartar los cambios pendientes?"))) close();
  }
  async function submit(changes: HomeChange[]) {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const body: Home = { ...home, ...(mortgage ? {} : { ...noLoan, bank: "" }), changes };
      if (mortgage && !body.payment) body.payment = estimated;
      for (const key of [value, loan, costs, running].flatMap((group) => Object.keys(group)) as Field[]) {
        if (Number.isNaN(body[key])) body[key] = 0;
      }
      saved(report ? await saveProperty(report.id, body, revision) : await createProperty(body));
    } catch (e) {
      setError(e instanceof Error ? e.message : "No se pudo guardar.");
    } finally { setBusy(false); }
  }
  function save() {
    if (settings) return submit(home.changes);
    if (typeof mode === "number") return submit(home.changes.map((item, index) => index === mode ? change : item));
    return submit([...home.changes, change]);
  }

  const money = { decimalSeparator: ",", thousandSeparator: ".", hideControls: true,
    decimalScale: 2, min: 0, rightSection: "€", disabled: busy, clampBehavior: "none" as const };
  const fields = (labels: Labels) => <SimpleGrid cols={{ base: 1, xs: 2 }} mt="xs" spacing="sm">
    {(Object.keys(labels) as Field[]).map((key) => <NumberInput key={key} {...money}
      label={labels[key]} required={required.includes(key)} value={Number.isNaN(home[key]) ? "" : home[key]}
      min={key === "growth" ? -20 : key === "months" ? 1 : key === "ownership" ? 0.01 : 0}
      max={key === "growth" ? 20 : key === "ownership" ? 100 : undefined}
      decimalScale={key === "months" ? 0 : key === "rate" ? 4 : 2}
      placeholder={key === "payment" && estimated ? `Calculada: ${formatCurrency(estimated, 2)}` : required.includes(key) ? undefined : "0"}
      rightSection={key === "months" ? null : percentages.includes(key) ? "%" : "€"}
      onChange={(v) => { setDirty(true); setHome((current) => ({ ...current, [key]: v === "" ? NaN : Number(v) })); }} />)}
  </SimpleGrid>;

  const title = mode === "create" ? "Añadir inmueble" : settings ? "Datos del inmueble" : typeof mode === "number" ? "Editar actualización" : "Registrar actualización";
  const kinds = Object.entries(changeLabels).filter(([kind]) => home.principal > 0 || kind === "valuation");
  return <Modal opened title={title} closeButtonProps={{ "aria-label": "Cerrar" }}
    onClose={cancel} closeOnClickOutside={false} size={settings ? 620 : 460} classNames={{content:"balance-dialog",header:"balance-header",title:"balance-title"}}>
    <form onChange={() => setDirty(true)} onSubmit={e => { e.preventDefault(); void save(); }}>
      <Stack gap="md">
        {settings ? <>
          <p>{mode === "create" ? "Solo son obligatorios los campos con asterisco. Podrás completar el resto más tarde."
            : "Estos datos definen la compra y el calendario original. Para actualizar el valor actual o la deuda, registra una actualización con fecha."}</p>
          <SimpleGrid cols={{ base: 1, xs: 2 }} spacing="sm">
            <TextInput required label="Nombre" placeholder="Piso del centro" maxLength={60} value={home.name} disabled={busy} data-autofocus
              onChange={e => setHome({...home, name: e.currentTarget.value})} />
            <TextInput required type="date" label="Fecha de firma" max={today} value={home.signed} disabled={busy}
              onChange={e => setHome({...home, signed: e.currentTarget.value})} />
          </SimpleGrid>
          <section><strong>Compra y valor</strong>{fields(value)}</section>
          <section>
            <Switch label="Tiene hipoteca" checked={mortgage} disabled={busy} color="teal" onChange={(e) => {
              const on = e.currentTarget.checked;
              setMortgage(on);
              if (on && !home.principal) setHome((current) => ({ ...current, principal: NaN, rate: NaN, months: 360, payment: NaN, postage: NaN, adjustment: NaN, fein_total: NaN }));
            }} />
            {mortgage && <>
              <TextInput mt="sm" label="Banco" maxLength={40} value={home.bank} disabled={busy}
                onChange={e => setHome({...home, bank: e.currentTarget.value})} />
              {fields(loan)}
              <p>Si dejas la cuota vacía, se calcula con el capital, el TIN y el plazo.</p>
            </>}
          </section>
          <section><strong>Gastos de compra</strong>{fields(costs)}</section>
          <section><strong>Gastos y alquiler</strong>{fields(running)}</section>
        </> : <>
          <Select label="Tipo de registro" allowDeselect={false} disabled={busy} value={change.kind}
            data={kinds.map(([kind,label]) => ({value: kind, label}))}
            onChange={v => { if (v) { setDirty(true); setChange({...change, kind:v as HomeChange["kind"], amount:NaN}); } }} />
          <TextInput label="Fecha" type="date" required min={home.signed} max={today} value={change.date} disabled={busy}
            onChange={e => setChange({...change, date:e.currentTarget.value})} />
          <NumberInput {...money} required label={changeLabels[change.kind]} value={Number.isNaN(change.amount) ? "" : change.amount}
            onChange={v => { setDirty(true); setChange({...change, amount:v === "" ? NaN : Number(v)}); }} />
          <p>{change.kind === "balance" ? "Introduce el capital pendiente al cierre del día, después de las cuotas y amortizaciones. Este saldo sustituye la estimación de esa fecha."
            : change.kind === "extra" ? "Se aplica después de la cuota del día. Se estima una reducción de plazo manteniendo la cuota. Confirma el saldo del banco si cambia."
            : "Se usará esta valoración desde la fecha indicada. Se conserva el valor inicial."}{home.ownership < 100 && " Introduce el importe del inmueble completo."}</p>
          {change.kind !== "valuation" && <p>Los saldos bancarios se actualizan por separado.</p>}
        </>}
        {error && <Alert color="red" role="alert">{error}</Alert>}
        <Group justify="end">
          {mode === "settings" && remove && <Button mr="auto" variant="subtle" color="red" disabled={busy} onClick={remove}>Eliminar inmueble</Button>}
          {typeof mode === "number" && <Button mr="auto" variant="subtle" color="red" disabled={busy}
            onClick={() => { if (window.confirm("¿Eliminar esta actualización?")) void submit(home.changes.filter((_, index) => index !== mode)); }}>Eliminar</Button>}
          <Button variant="subtle" disabled={busy} onClick={cancel}>Cancelar</Button>
          <Button className="money-primary" loading={busy} type="submit">{mode === "create" ? "Añadir inmueble" : "Guardar cambios"}</Button>
        </Group>
      </Stack>
    </form>
  </Modal>;
}
