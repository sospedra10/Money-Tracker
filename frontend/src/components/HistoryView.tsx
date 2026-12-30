import { useMemo, useState, type FormEvent } from "react";
import { ActionIcon, Alert, Button, Group, Modal, NumberInput, Select, Stack, TextInput } from "@mantine/core";
import { IconEdit, IconFilterOff, IconTrash } from "@tabler/icons-react";

import { updateHistoryEntry, type HistoryEntry } from "../api/client";
import { formatChange, formatCurrency, formatDay, toDateTimeLocalValue } from "../lib/format";
import { categoryLabels, CATEGORY_COLORS } from "./colors";

type Option = { value: string; label: string };
const PAGE = 12;

function EntryEditor({ entry, options, onClose, onSaved }: {
  entry: HistoryEntry; options: Option[]; onClose: () => void; onSaved: () => void;
}) {
  const [category, setCategory] = useState(entry.category);
  const [amount, setAmount] = useState<number | string>(entry.amount);
  const [date, setDate] = useState(() => toDateTimeLocalValue(entry.date));
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const dirty = category !== entry.category || Number(amount) !== entry.amount || amount === "" || date !== toDateTimeLocalValue(entry.date);

  function close() {
    if (!saving && (!dirty || window.confirm("¿Descartar los cambios?"))) onClose();
  }
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (saving) return;
    if (amount === "" || !Number.isFinite(Number(amount))) { setError("Introduce el saldo."); return; }
    setSaving(true);
    setError("");
    try {
      // The field has no seconds: keep the stored ones unless the date changed.
      const unchanged = date === toDateTimeLocalValue(entry.date);
      await updateHistoryEntry(entry.id, { category, amount: Number(amount), date: unchanged ? entry.date : date });
      onSaved();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "No se pudo guardar el registro.");
      setSaving(false);
    }
  }
  return <Modal opened onClose={close} closeOnClickOutside={false} title="Editar registro" size={440} centered
    closeButtonProps={{ "aria-label": "Cerrar" }} classNames={{ content: "balance-dialog", header: "balance-header", title: "balance-title" }}>
    <form onSubmit={submit}>
      <Stack gap="md">
        <Select label="Categoría" data={options} value={category} allowDeselect={false} disabled={saving} onChange={(value) => value && setCategory(value)} />
        <NumberInput label="Saldo" data-autofocus required min={0} allowNegative={false} decimalScale={2} decimalSeparator="," thousandSeparator="." hideControls
          rightSection="€" value={amount} disabled={saving} onChange={setAmount} />
        <TextInput label="Fecha y hora" type="datetime-local" required max="9999-12-31T23:59" value={date} disabled={saving} onChange={(event) => setDate(event.currentTarget.value)} />
        {error && <Alert color="red" role="alert">{error}</Alert>}
        <Group justify="end">
          <Button variant="subtle" disabled={saving} onClick={close}>Cancelar</Button>
          <Button className="money-primary" type="submit" loading={saving} disabled={!dirty}>Guardar cambios</Button>
        </Group>
      </Stack>
    </form>
  </Modal>;
}

/** `history` is sorted from newest to oldest. */
export function HistoryView({ history, options, deleting, onDelete, onSaved }: {
  history: HistoryEntry[]; options: Option[]; deleting: boolean;
  onDelete: (entry: HistoryEntry) => void; onSaved: () => void;
}) {
  const [editing, setEditing] = useState<HistoryEntry | null>(null);
  const [category, setCategory] = useState<string | null>(null);
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [shown, setShown] = useState(PAGE);

  const changes = useMemo(() => {
    const previous = new Map<string, number>();
    const result = new Map<string, number>();
    for (const entry of [...history].reverse()) {
      const before = previous.get(entry.category);
      if (before !== undefined) result.set(entry.id, entry.amount - before);
      previous.set(entry.category, entry.amount);
    }
    return result;
  }, [history]);

  const filtered = history.filter((entry) => {
    const day = entry.date.slice(0, 10);
    return (!category || entry.category === category) && (!from || day >= from) && (!to || day <= to);
  });
  const days = new Map<string, HistoryEntry[]>();
  for (const entry of filtered) {
    const day = entry.date.slice(0, 10);
    days.set(day, [...(days.get(day) ?? []), entry]);
  }
  const filtering = !!(category || from || to);
  const filter = (apply: () => void) => { apply(); setShown(PAGE); };

  return <section className="home-panel history">
    <div className="history-heading">
      <h1>Historial de saldos</h1>
      <span aria-live="polite">{filtering ? `${filtered.length} de ${history.length} registros` : `${history.length} registros`}</span>
    </div>
    <div className="history-filters">
      <Select aria-label="Categoría" placeholder="Todas las categorías" clearable data={options} value={category} onChange={(value) => filter(() => setCategory(value))} />
      <label>Desde<TextInput type="date" value={from} max={to || undefined} onChange={(event) => { const { value } = event.currentTarget; filter(() => setFrom(value)); }} /></label>
      <label>Hasta<TextInput type="date" value={to} min={from || undefined} onChange={(event) => { const { value } = event.currentTarget; filter(() => setTo(value)); }} /></label>
      {filtering && <Button variant="subtle" color="gray" leftSection={<IconFilterOff size={16} />} onClick={() => filter(() => { setCategory(null); setFrom(""); setTo(""); })}>Limpiar</Button>}
    </div>
    <div className="history-days">{[...days].slice(0, shown).map(([day, entries]) => <section key={day} className="history-day" aria-label={formatDay(day)}>
      <h2>{formatDay(day)}</h2>
      <ul>
        {entries.map((entry) => {
          const label = categoryLabels[entry.category] ?? entry.category;
          const change = changes.get(entry.id);
          return <li key={entry.id}>
            <span className="history-name"><span className="category-dot" style={{ background: CATEGORY_COLORS[entry.category] }} />{label}<time dateTime={entry.date}>{entry.date.slice(11, 16)}</time></span>
            <span className="history-amount">
              <strong>{formatCurrency(entry.amount, 2)}</strong>
              <small className={change ? change < 0 ? "outflow" : "inflow" : ""}>{change === undefined ? "Primer registro" : change ? formatChange(change, 2) : "Sin cambios"}</small>
            </span>
            <span className="history-actions">
              <ActionIcon size={38} variant="subtle" color="gray" aria-label={`Editar ${label}`} title="Editar" onClick={() => setEditing(entry)}><IconEdit size={18} /></ActionIcon>
              <ActionIcon size={38} variant="subtle" color="gray" aria-label={`Eliminar ${label}`} title="Eliminar" disabled={deleting} onClick={() => onDelete(entry)}><IconTrash size={18} /></ActionIcon>
            </span>
          </li>;
        })}
      </ul>
    </section>)}</div>
    {!filtered.length && <p>{filtering ? "Ningún registro coincide con los filtros." : "Todavía no hay registros. Añade el primero con Registrar saldos."}</p>}
    {days.size > shown && <Button fullWidth mt="md" variant="default" onClick={() => setShown(shown + PAGE)}>Mostrar fechas anteriores ({days.size - shown})</Button>}
    {editing && <EntryEditor entry={editing} options={options} onClose={() => setEditing(null)} onSaved={() => { setEditing(null); onSaved(); }} />}
  </section>;
}
