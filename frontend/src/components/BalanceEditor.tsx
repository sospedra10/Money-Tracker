import { useRef, useState, type FormEvent } from "react";
import { Alert, Button, Modal, NumberInput, TextInput } from "@mantine/core";
import { IconArrowRight, IconCalendar } from "@tabler/icons-react";

import { saveBalanceBatch, type HistoryEntry } from "../api/client";
import { formatChange, formatCurrency, formatDateTime, toDateTimeLocalValue } from "../lib/format";
import { CATEGORY_COLORS, categoryLabels, equityHint } from "./colors";

export function BalanceEditor({
  categories,
  initialCategory,
  history,
  onClose,
  onSaved,
}: {
  categories: string[];
  initialCategory?: string;
  history: HistoryEntry[];
  onClose: () => void;
  onSaved: (entries: HistoryEntry[]) => void;
}) {
  const [date, setDate] = useState(() => toDateTimeLocalValue(new Date().toISOString()));
  const [values, setValues] = useState<Record<string, number | string>>({});
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const request = useRef<{ body: string; id: string }>();
  const latest = new Map<string, HistoryEntry>();
  // Compare with what was known at the chosen date, so past records also make sense.
  for (const entry of history) {
    if (date && entry.date.slice(0, 16) >= date) continue;
    if (!latest.has(entry.category)) latest.set(entry.category, entry);
  }
  const balances = categories.flatMap((category) => {
    const amount = values[category];
    if (amount === undefined || amount === "") return [];
    const numeric = Number(amount);
    return Number.isFinite(numeric) ? [{ category, amount: numeric }] : [];
  });
  const incomplete = Object.values(values).some((value) => value !== "" && !Number.isFinite(Number(value)));
  const count = balances.length;

  function close() {
    const dirty = count > 0 || incomplete;
    if (dirty && !window.confirm("¿Descartar los saldos pendientes de guardar?")) return;
    onClose();
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (saving || !date || !count || incomplete) return;
    setSaving(true);
    setError(null);
    try {
      const body = JSON.stringify({ date, balances });
      if (request.current?.body !== body) request.current = { body, id: crypto.randomUUID() };
      const entries = await saveBalanceBatch(date, balances, request.current.id);
      onSaved(entries);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "No se pudieron guardar los saldos.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <Modal
      opened
      onClose={close}
      closeOnClickOutside={false}
      closeOnEscape={!saving}
      returnFocus={false}
      withCloseButton={!saving}
      closeButtonProps={{ "aria-label": "Cerrar" }}
      title="Registrar saldos"
      size={620}
      centered
      classNames={{ content: "balance-dialog", header: "balance-header", body: "balance-body", title: "balance-title" }}
    >
      <form className="balance-form" onSubmit={submit}>
        <div className="balance-scroll">
          <p className="balance-intro">Introduce los saldos que quieras actualizar. Los campos vacíos conservan su último valor.</p>
          <TextInput
            label="Fecha y hora del registro"
            type="datetime-local"
            leftSection={<IconCalendar size={17} />}
            value={date}
            max="9999-12-31T23:59"
            disabled={saving}
            required
            onChange={(event) => setDate(event.currentTarget.value)}
          />
          <div className="balance-columns" aria-hidden="true"><span>Categoría / último saldo</span><span>Nuevo saldo</span></div>
          {categories.map((category, index) => {
            const last = latest.get(category);
            const label = categoryLabels[category] ?? category;
            const typed = balances.find((item) => item.category === category);
            const change = typed && last ? typed.amount - last.amount : null;
            return (
              <div className="balance-row" key={category}>
                <div className="balance-category">
                  <span className="category-dot" style={{ background: CATEGORY_COLORS[category] }} />
                  <div>
                    <div className="balance-name">{label}</div>
                    <div className="balance-previous">{last ? <><strong>{formatCurrency(last.amount, 2)}</strong><span>{formatDateTime(last.date)}</span></> : "Sin saldo previo"}</div>
                    {change !== null && <div className={`balance-change ${change < 0 ? "outflow" : change > 0 ? "inflow" : ""}`} aria-live="polite">
                      {change ? formatChange(change, 2) : "Sin cambios"}
                    </div>}
                  </div>
                </div>
                <NumberInput
                  aria-label={`Nuevo saldo de ${label}`}
                  aria-describedby={category === "Home Equity" ? "home-hint" : undefined}
                  data-autofocus={(initialCategory ? category === initialCategory : index === 0) || undefined}
                  min={0}
                  allowNegative={false}
                  decimalSeparator=","
                  thousandSeparator="."
                  decimalScale={2}
                  hideControls
                  rightSection="€"
                  rightSectionWidth={27}
                  placeholder="0,00"
                  value={values[category] ?? ""}
                  onChange={(amount) => setValues((current) => ({ ...current, [category]: amount }))}
                  disabled={saving}
                />
                {category === "Home Equity" && <div id="home-hint">{equityHint}</div>}
              </div>
            );
          })}
        </div>
        <div className="balance-footer">
          {error && <Alert className="balance-error" color="red" role="alert">{error}</Alert>}
          <span aria-live="polite">{count === 1 ? "1 saldo por guardar" : `${count} saldos por guardar`}</span>
          <Button className="money-primary" type="submit" loading={saving} disabled={!date || !count || incomplete} rightSection={<IconArrowRight size={17} />}>
            Guardar saldos
          </Button>
        </div>
      </form>
    </Modal>
  );
}
