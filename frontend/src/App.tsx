import { ActionIcon, Alert, AppShell, Button, Card, Group, Stack, Tabs, Text } from "@mantine/core";
import { IconHome, IconActivity, IconChevronDown, IconChevronRight, IconChartLine, IconCheck, IconCoins, IconPlus, IconRefresh, IconTrendingUp, IconWallet, IconX } from "@tabler/icons-react";
import { useEffect, useRef, useState, type MouseEvent } from "react";

import {
  createHistoryEntry,
  deleteHistoryEntry,
  deleteProperty,
  fetchDashboard,
  fetchHistory,
  fetchMeta,
  fetchProjectionSettings,
  restoreProperty,
  saveProjectionSettings,
  type DashboardResponse,
  type HistoryEntry,
  type Meta,
  type ProjectionSettings,
  type PropertyReport,
} from "./api/client";
import { BalanceEditor } from "./components/BalanceEditor";
import { categoryLabels, CATEGORY_COLORS } from "./components/colors";
import { HistoryView } from "./components/HistoryView";
import { MonthlyChangeBar } from "./components/MonthlyChangeBar";
import { NetWorthChart } from "./components/NetWorthChart";
import { ProjectionView } from "./components/ProjectionView";
import { PropertiesView } from "./components/PropertiesView";
import { PropertyEditor } from "./components/PropertyEditor";
import { formatChange, formatCurrency, formatPct, toDateTimeLocalValue } from "./lib/format";
import { owned } from "./lib/property";

const DEFAULT_SETTINGS: ProjectionSettings = {
  years: 5,
  lookback_months: 6,
  rates: {
    Bank: 0,
    BBVA: 0,
    "Remuneration Account": 0.02,
    "ETFs and Stocks": 0.065,
    "Real Estate": 0.12,
    Crypto: 0.01,
    Reenlever: 0.1,
    Staking: 0.03,
    Others: 0,
  },
  contributions: {},
};

type Notice = { text: string; undo?: () => Promise<unknown> };

function nowLocalInputValue(): string {
  return toDateTimeLocalValue(new Date().toISOString());
}

export function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [dashboard, setDashboard] = useState<DashboardResponse | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  const [loading, setLoading] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [recalculating, setRecalculating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [balanceEditorOpen, setBalanceEditorOpen] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const headerBalanceButton = useRef<HTMLButtonElement>(null);
  const balanceLauncher = useRef<HTMLButtonElement | null>(null);

  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const latestSettings = useRef(settings);
  const settingsTimer = useRef<number>();
  const dashboardRequest = useRef(0);

  const refreshDashboard = async () => {
    const request = ++dashboardRequest.current;
    const { years, lookback_months, rates, contributions } = latestSettings.current;
    const data = await fetchDashboard({
      interest_rates: rates,
      lookback_months,
      projection_years: years,
      contributions,
    });
    // A slower, older answer must not replace a newer one.
    if (request === dashboardRequest.current) setDashboard(data);
  };

  const refreshHistory = async () => {
    const entries = await fetchHistory();
    setHistory(entries.sort((a, b) => +new Date(b.date) - +new Date(a.date)));
  };

  const refreshAll = async () => {
    setLoading(true);
    setError(null);
    try {
      if (!meta) {
        const [data, saved] = await Promise.all([fetchMeta(), fetchProjectionSettings()]);
        if (saved) {
          latestSettings.current = { ...saved, rates: { ...DEFAULT_SETTINGS.rates, ...saved.rates } };
          setSettings(latestSettings.current);
        }
        setMeta(data);
      }
      await Promise.all([refreshDashboard(), refreshHistory()]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Error cargando datos");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { void refreshAll(); }, []);

  const changeSettings = (next: ProjectionSettings) => {
    latestSettings.current = next;
    setSettings(next);
    setRecalculating(true);
    window.clearTimeout(settingsTimer.current);
    settingsTimer.current = window.setTimeout(async () => {
      try {
        await Promise.all([saveProjectionSettings(next), refreshDashboard()]);
        setError(null);
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : "No se pudo recalcular la proyección.");
      } finally {
        if (latestSettings.current === next) setRecalculating(false);
      }
    }, 400);
  };

  /** Runs a change that can be undone from the confirmation. */
  const removeWithUndo = async (remove: () => Promise<unknown>, text: string, undo: () => Promise<unknown>) => {
    setDeleting(true);
    setError(null);
    try {
      await remove();
      setNotice({ text, undo });
      await refreshAll();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "No se pudo eliminar.");
    } finally {
      setDeleting(false);
    }
  };

  const undoNotice = async (undo: () => Promise<unknown>) => {
    setNotice(null);
    try {
      await undo();
      await refreshAll();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "No se pudo deshacer.");
    }
  };

  const onDeleteHistory = (entry: HistoryEntry) => removeWithUndo(
    () => deleteHistoryEntry(entry.id),
    `Registro de ${categoryLabels[entry.category] ?? entry.category} eliminado`,
    () => createHistoryEntry({ category: entry.category, amount: entry.amount, date: entry.date }),
  );

  const onRemoveProperty = (report: PropertyReport) => {
    setSelectedProperty(null);
    return removeWithUndo(() => deleteProperty(report.id), `${report.home.name} eliminado`, () => restoreProperty(report.id));
  };

  const onPropertySaved = async (text = "Cambios guardados") => {
    setNotice({ text });
    await refreshAll();
  };

  const [initialCategory, setInitialCategory] = useState<string>();
  const openBalanceEditor = (event: MouseEvent<HTMLButtonElement>, category?: string) => {
    setInitialCategory(category);
    balanceLauncher.current = event.currentTarget;
    setBalanceEditorOpen(true);
  };

  const closeBalanceEditor = (preferHeader = false) => {
    setBalanceEditorOpen(false);
    requestAnimationFrame(() => {
      const trigger = balanceLauncher.current;
      (!preferHeader && trigger?.isConnected ? trigger : headerBalanceButton.current)?.focus();
    });
  };

  const onBalancesSaved = (entries: HistoryEntry[]) => {
    closeBalanceEditor(!dashboard?.has_data);
    setNotice({ text: entries.length === 1 ? "Saldo guardado" : `${entries.length} saldos guardados` });
    setHistory((current) => [
      ...entries,
      ...current.filter((entry) => !entries.some((saved) => saved.id === entry.id)),
    ].sort((a, b) => +new Date(b.date) - +new Date(a.date)));
    void refreshAll();
  };

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), notice.undo ? 10000 : 5000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const [section, setSection] = useState<string | null>("dashboard");
  const [selectedProperty, setSelectedProperty] = useState<string | null>(null);
  const [addingProperty, setAddingProperty] = useState(false);
  const [estateOpen, setEstateOpen] = useState(false);
  const properties = dashboard?.properties ?? [];
  const hasProperty = properties.length > 0;
  const portfolioDay = properties[0]?.today;
  const lastSigned = properties.map((report) => report.home.signed).sort().at(-1);
  const openProperties = (id: string | null = null) => { setSelectedProperty(id); setSection("property"); };
  const latest = dashboard?.latest;
  const manualCategories = (meta?.categories ?? []).filter(key => !hasProperty || key !== "Home Equity");
  const staleCash = lastSigned && ["Bank", "BBVA", "Remuneration Account"].filter(key => {
    const row = history.find(entry => entry.category === key);
    return row && row.amount > 0 && row.date.slice(0, 10) < lastSigned;
  }).map(key => categoryLabels[key]).join(", ");
  useEffect(() => {
    if (!portfolioDay) return;
    const timer = window.setInterval(() => {
      if (!document.hidden && nowLocalInputValue().slice(0, 10) > portfolioDay) void refreshAll();
    }, 60000);
    return () => clearInterval(timer);
  }, [portfolioDay, meta]);
  const accounts = Object.entries(latest?.balances ?? {}).sort((a, b) => b[1] - a[1]);
  const recorded = new Set(history.map((entry) => entry.category));
  const options = manualCategories.map(value => ({ value, label: categoryLabels[value] ?? value }));
  const kpis = dashboard?.kpis;
  const inferred = dashboard?.monthly?.inferred_contributions;

  return (
    <AppShell className="money-app" header={{ height: 72 }} padding="md">
      <AppShell.Header className="money-header">
        <div className="money-header-inner">
          <div className="money-wordmark"><span className="money-mark"><IconActivity size={21} aria-hidden /></span>Money Tracker</div>
          <Group gap="xs" wrap="nowrap">
            <ActionIcon aria-label="Recargar datos" title="Recargar datos" className="money-refresh" size={42} variant="default" loading={loading} onClick={refreshAll}>
              <IconRefresh size={19} />
            </ActionIcon>
            <Button ref={headerBalanceButton} className="money-primary" size="sm" disabled={!meta} leftSection={<IconPlus size={19} />} onClick={openBalanceEditor}>
              Registrar saldos
            </Button>
          </Group>
        </div>
      </AppShell.Header>

      <AppShell.Main className="money-main">
        <Stack gap="md">
          {error && <Alert color="red" title="Error al actualizar los datos" role="alert">{error}</Alert>}
          {notice && (
            <div className="money-toast" role="status">
              <IconCheck size={20} aria-hidden />
              {notice.text}
              {notice.undo && <Button size="compact-sm" variant="subtle" color="teal" onClick={() => void undoNotice(notice.undo!)}>Deshacer</Button>}
              <ActionIcon aria-label="Cerrar confirmación" variant="subtle" onClick={() => setNotice(null)}><IconX size={16} /></ActionIcon>
            </div>
          )}
          {!dashboard?.has_data || !latest ? (
            <section className="money-empty" aria-labelledby="empty-title">
              <span className="money-empty-icon"><IconChartLine size={29} aria-hidden /></span>
              <h1 id="empty-title">{loading && !dashboard ? "Cargando patrimonio" : dashboard ? "Registra tus primeros saldos" : "Patrimonio neto"}</h1>
              {dashboard && <>
                <p>Añade el saldo de una o varias categorías para empezar a seguir tu patrimonio. También puedes empezar por un inmueble.</p>
                <Group gap="xs">
                <Button className="money-primary" leftSection={<IconPlus size={19} />} disabled={!meta} onClick={openBalanceEditor}>
                  Registrar saldos
                </Button>
                <Button variant="default" size="sm" h={42} leftSection={<IconHome size={18} />} disabled={!meta} onClick={() => setAddingProperty(true)}>Añadir inmueble</Button>
                </Group>
              </>}
            </section>
          ) : (
            <Tabs className="money-tabs" value={section} onChange={setSection} keepMounted={false}>
              <Tabs.List aria-label="Secciones de Money Tracker">
                <Tabs.Tab value="dashboard" leftSection={<IconChartLine size={17} />}>Resumen</Tabs.Tab>
                <Tabs.Tab value="property" leftSection={<IconHome size={17} />}>Inmuebles</Tabs.Tab>
                <Tabs.Tab value="history" leftSection={<IconWallet size={17} />}>Historial</Tabs.Tab>
                <Tabs.Tab value="projection" leftSection={<IconTrendingUp size={17} />}>Proyección</Tabs.Tab>
              </Tabs.List>

              <Tabs.Panel value="property" pt="md">
                <PropertiesView reports={properties} selected={selectedProperty} onSelect={setSelectedProperty} onSaved={onPropertySaved} onRemove={onRemoveProperty} />
              </Tabs.Panel>
              <Tabs.Panel value="dashboard" pt="md">
                <Stack gap="md">
                  {staleCash && <div className="cash-warning">Saldos anteriores a la firma ({staleCash}). Revisa las cuentas usadas en la compra para evitar contar dos veces la entrada.
                    <button onClick={openBalanceEditor}>Actualizar saldos</button>
                  </div>}
                  <div className="overview-grid">
                  <div className="wealth-column">
                    <NetWorthChart data={dashboard.snapshots?.series ?? []} total={latest.total} asOf={latest.as_of} gross={latest.gross} debt={latest.debt || undefined} />
                    <dl className="money-highlights">
                      <div><dt><IconWallet size={17} aria-hidden /> Liquidez disponible</dt><dd>{formatCurrency(kpis?.liquidity_total ?? 0)}</dd></div>
                      <div><dt><IconCoins size={17} aria-hidden /> Ingreso pasivo estimado</dt><dd>{formatCurrency((kpis?.annual_passive_income ?? 0) / 12)} <span>/ mes</span></dd></div>
                      <div><dt><IconActivity size={17} aria-hidden /> Aportación estimada</dt><dd>{formatCurrency(kpis?.inferred_monthly_contribution_total ?? 0)} <span>/ mes</span></dd></div>
                    </dl>

                  </div>
                  <section className="holdings">
                    <h2>Saldos por categoría</h2>
                    <div className="allocation-strip" aria-hidden>
                      {accounts.map(([key, amount]) => amount > 0 && (
                        <span key={key} style={{ flex: amount, background: CATEGORY_COLORS[key] }} />
                      ))}
                    </div>
                    <div className="holding-line holding-head"><span>Categoría</span><span>Peso</span><span>Saldo</span></div>
                    {accounts.map(([key, amount]) => {
                      const estate = hasProperty && key === "Home Equity";
                      const several = estate && properties.length > 1;
                      const label = categoryLabels[key] ?? key;
                      return <div key={key} className="holding-group">
                        <button className="holding-line" type="button" aria-expanded={several ? estateOpen : undefined}
                          onClick={(event) => several ? setEstateOpen(!estateOpen) : estate ? openProperties() : openBalanceEditor(event, key)}
                          title={several ? "Ver cada inmueble" : estate ? "Ver inmueble e hipoteca" : `Registrar saldo de ${label}`}>
                          <span><i className="category-dot" style={{ background: CATEGORY_COLORS[key] }} />{label}</span>
                          <span>{latest.total > 0 ? formatPct(amount / latest.total) : "—"}</span>
                          <strong>{recorded.has(key) || amount || estate ? formatCurrency(amount, 2) : "Añadir"}</strong>
                          {several && estateOpen ? <IconChevronDown size={15} aria-hidden /> : <IconChevronRight size={15} aria-hidden />}
                        </button>
                        {several && estateOpen && properties.map((report) => {
                          const equity = owned(report.home, report.value - report.debt);
                          return <button key={report.id} className="holding-line holding-sub" type="button" onClick={() => openProperties(report.id)}>
                            <span>{report.home.name}</span>
                            <span>{latest.total > 0 ? formatPct(equity / latest.total) : "—"}</span>
                            <strong>{formatCurrency(equity, 2)}</strong>
                            <IconChevronRight size={15} aria-hidden />
                          </button>;
                        })}
                      </div>;
                    })}
                  </section>
                  </div>
                  <div className="overview-grid">
                    <Card withBorder>
                      <h2>Variación mensual del patrimonio</h2>
                      <MonthlyChangeBar changes={dashboard.monthly?.changes_long ?? []} />
                    </Card>
                    <Card withBorder>
                      <h2>Aportación mensual estimada</h2>
                      <Text size="sm" c="dimmed" mb="xs">Media de hasta {inferred?.lookback_months} meses{hasProperty && " con registros, sin los meses de compra"}</Text>
                      {accounts.filter(([key]) => key !== "Home Equity").map(([key]) => {
                        const amount = inferred?.by_category[key] ?? 0;
                        return <div key={key} className="flow-line">
                          <span>{categoryLabels[key] ?? key}</span>
                          <strong className={amount < 0 ? "outflow" : amount > 0 ? "inflow" : ""}>{formatChange(amount, 2)}</strong>
                        </div>;
                      })}
                    </Card>
                  </div>
                </Stack>
              </Tabs.Panel>

              <Tabs.Panel value="history" pt="md">
                <HistoryView history={history} options={options} deleting={deleting} onDelete={onDeleteHistory}
                  onSaved={() => { setNotice({ text: "Registro actualizado" }); void refreshAll(); }} />
              </Tabs.Panel>

              <Tabs.Panel value="projection" pt="md">
                {dashboard.projection && <ProjectionView projection={dashboard.projection} settings={settings} onChange={changeSettings}
                  properties={properties} busy={recalculating} onOpenProperties={() => openProperties()} />}
              </Tabs.Panel>
            </Tabs>
          )}
        </Stack>
      </AppShell.Main>
      {addingProperty && <PropertyEditor mode="create" close={() => setAddingProperty(false)}
        saved={() => { setAddingProperty(false); void onPropertySaved("Inmueble añadido"); }} />}
      {balanceEditorOpen && meta && (
        <BalanceEditor
          initialCategory={initialCategory}
          categories={manualCategories}
          history={history}
          onClose={closeBalanceEditor}
          onSaved={onBalancesSaved}
        />
      )}
    </AppShell>
  );
}
